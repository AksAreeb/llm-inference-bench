"""Custom fused Triton GPU kernels for LLM inference.

Kernels:
  1. fused_rmsnorm_residual(x, residual, weight, eps):
       Computes out_res = x + residual and out_norm = RMSNorm(out_res) * weight
       in ONE HBM pass instead of 3 separate PyTorch eager kernel launches.
  2. fused_binary_rerank_prob(logits, no_id, yes_id):
       Computes exact P(yes | yes, no) = sigmoid(logits[:, yes_id] - logits[:, no_id])
       for LLM rerankers (e.g. Qwen3-Reranker-4B) by reading only 2 elements per row
       from HBM instead of running a full 151,936-vocab softmax.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rmsnorm_residual_kernel(
    X_ptr,
    RES_ptr,
    W_ptr,
    Y_NORM_ptr,
    Y_RES_ptr,
    stride_row,
    N_COLS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """One Triton program (thread block) handles one token row of length N_COLS in SRAM."""
    row_idx = tl.program_id(0)
    row_offset = row_idx * stride_row
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N_COLS

    # 1. Load x and residual ONCE from slow HBM into fast on-chip SRAM (cast to fp32 for accuracy)
    x = tl.load(X_ptr + row_offset + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(RES_ptr + row_offset + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # 2. Residual add + RMSNorm entirely inside SRAM registers (zero HBM round-trips)
    y_res = x + res
    mean_sq = tl.sum(y_res * y_res, axis=0) / N_COLS
    rstd = tl.rsqrt(mean_sq + EPS)
    y_norm = y_res * rstd * w

    # 3. Store fused residual and normalized output ONCE back to HBM
    tl.store(Y_RES_ptr + row_offset + cols, y_res.to(X_ptr.dtype.element_ty), mask=mask)
    tl.store(Y_NORM_ptr + row_offset + cols, y_norm.to(X_ptr.dtype.element_ty), mask=mask)


def fused_rmsnorm_residual(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused (x + residual) and RMSNorm(x + residual) * weight on 2D/3D contiguous CUDA tensors."""
    assert x.is_cuda and residual.is_cuda and weight.is_cuda
    assert x.shape == residual.shape
    orig_shape = x.shape
    n_cols = orig_shape[-1]
    assert weight.shape == (n_cols,)

    x_2d = x.contiguous().view(-1, n_cols)
    res_2d = residual.contiguous().view(-1, n_cols)
    n_rows = x_2d.shape[0]

    y_norm = torch.empty_like(x_2d)
    y_res = torch.empty_like(x_2d)

    block_size = triton.next_power_of_2(n_cols)
    num_warps = 4 if block_size <= 2048 else (8 if block_size <= 4096 else 16)

    _fused_rmsnorm_residual_kernel[(n_rows,)](
        x_2d,
        res_2d,
        weight.contiguous(),
        y_norm,
        y_res,
        x_2d.stride(0),
        N_COLS=n_cols,
        EPS=eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y_norm.view(orig_shape), y_res.view(orig_shape)


@triton.jit
def _fused_binary_rerank_prob_kernel(
    LOGITS_ptr,
    OUT_ptr,
    stride_row,
    NO_ID: tl.constexpr,
    YES_ID: tl.constexpr,
    N_ROWS,
    BLOCK_M: tl.constexpr,
):
    """Read only 2 logits (NO_ID, YES_ID) per row in parallel; compute exact sigmoid(yes - no)."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rows < N_ROWS

    no_val = tl.load(LOGITS_ptr + rows * stride_row + NO_ID, mask=mask, other=0.0).to(tl.float32)
    yes_val = tl.load(LOGITS_ptr + rows * stride_row + YES_ID, mask=mask, other=0.0).to(tl.float32)
    prob = tl.sigmoid(yes_val - no_val)
    tl.store(OUT_ptr + rows, prob, mask=mask)


def fused_binary_rerank_prob(logits: torch.Tensor, no_id: int, yes_id: int) -> torch.Tensor:
    """Compute exact P(yes | yes, no) for [batch, vocab_size] logits without full-vocab softmax."""
    assert logits.is_cuda and logits.ndim == 2
    n_rows = logits.shape[0]
    out = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
    block_m = 128
    grid = (triton.cdiv(n_rows, block_m),)
    _fused_binary_rerank_prob_kernel[grid](
        logits,
        out,
        logits.stride(0),
        NO_ID=no_id,
        YES_ID=yes_id,
        N_ROWS=n_rows,
        BLOCK_M=block_m,
    )
    return out


def pytorch_rmsnorm_residual_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unfused PyTorch eager reference (3 separate HBM passes)."""
    y_res = x + residual
    var = y_res.float().pow(2).mean(dim=-1, keepdim=True)
    y_norm = (y_res.float() * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)
    return y_norm, y_res
