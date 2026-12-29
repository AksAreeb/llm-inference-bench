"""Benchmark custom fused Triton kernels vs PyTorch eager and torch.compile.

Measures:
  - Numerical accuracy (max abs error vs fp32 reference)
  - Median latency (ms) via triton.testing.do_bench
  - Achieved HBM memory bandwidth (GB/s) and speedup over PyTorch eager
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import triton

from triton_kernels.fused_rmsnorm_residual import (
    fused_binary_rerank_prob,
    fused_rmsnorm_residual,
    pytorch_rmsnorm_residual_ref,
)


def bench_rmsnorm_residual(device: torch.device) -> list[dict[str, Any]]:
    compiled_ref = torch.compile(pytorch_rmsnorm_residual_ref)
    configs = [
        (512, 2560),   # Qwen3-4B hidden dim
        (2048, 2560),
        (4096, 2560),
        (2048, 4096),  # Qwen3-8B / Llama-8B hidden dim
        (4096, 4096),
        (2048, 8192),  # 70B hidden dim
    ]
    results: list[dict[str, Any]] = []
    for m, n in configs:
        x = torch.randn((m, n), device=device, dtype=torch.bfloat16)
        res = torch.randn((m, n), device=device, dtype=torch.bfloat16)
        w = torch.ones((n,), device=device, dtype=torch.bfloat16)

        # Numerical correctness check (bf16 ULP is 0.03125 for |v| in [4, 8]; compare in fp32)
        yn_tri, yr_tri = fused_rmsnorm_residual(x, res, w)
        yn_ref, yr_ref = pytorch_rmsnorm_residual_ref(x, res, w)
        max_err = float(max((yn_tri.float() - yn_ref.float()).abs().max().item(), (yr_tri.float() - yr_ref.float()).abs().max().item()))
        assert torch.allclose(yn_tri, yn_ref, atol=4e-2, rtol=2e-2), f"Numerical mismatch ({max_err}) at M={m}, N={n}"
        assert torch.allclose(yr_tri, yr_ref, atol=4e-2, rtol=2e-2), f"Residual mismatch ({max_err}) at M={m}, N={n}"

        # Warm up torch.compile
        _ = compiled_ref(x, res, w)
        torch.cuda.synchronize()

        ms_eager = float(triton.testing.do_bench(lambda: pytorch_rmsnorm_residual_ref(x, res, w), warmup=25, rep=100))
        ms_compile = float(triton.testing.do_bench(lambda: compiled_ref(x, res, w), warmup=25, rep=100))
        ms_triton = float(triton.testing.do_bench(lambda: fused_rmsnorm_residual(x, res, w), warmup=25, rep=100))

        # Effective bytes moved for fused kernel: read x + read res + read w + write y_norm + write y_res
        # (2 bytes per bf16 element)
        bytes_moved = (4 * m * n + n) * 2
        gbps_eager = (bytes_moved / (ms_eager * 1e-3)) / 1e9
        gbps_compile = (bytes_moved / (ms_compile * 1e-3)) / 1e9
        gbps_triton = (bytes_moved / (ms_triton * 1e-3)) / 1e9

        row = {
            "op": "fused_rmsnorm_residual",
            "M": m,
            "N": n,
            "max_abs_err_bf16": round(max_err, 6),
            "eager_ms": round(ms_eager, 4),
            "compile_ms": round(ms_compile, 4),
            "triton_ms": round(ms_triton, 4),
            "speedup_vs_eager": round(ms_eager / ms_triton, 2),
            "speedup_vs_compile": round(ms_compile / ms_triton, 2),
            "eager_gbps": round(gbps_eager, 1),
            "compile_gbps": round(gbps_compile, 1),
            "triton_gbps": round(gbps_triton, 1),
        }
        results.append(row)
        print(
            f"[RMSNorm+Res M={m:4d} N={n:4d}] eager={ms_eager:.3f}ms ({gbps_eager:.0f} GB/s) | "
            f"compile={ms_compile:.3f}ms ({gbps_compile:.0f} GB/s) | "
            f"triton={ms_triton:.3f}ms ({gbps_triton:.0f} GB/s) | "
            f"speedup={row['speedup_vs_eager']:.2f}x vs eager",
            flush=True,
        )
    return results


def bench_rerank_prob(device: torch.device) -> list[dict[str, Any]]:
    vocab = 151_936  # Qwen3 vocabulary size
    no_id, yes_id = 2152, 9693
    results: list[dict[str, Any]] = []
    for batch in [32, 128, 512, 1024]:
        logits = torch.randn((batch, vocab), device=device, dtype=torch.bfloat16)

        def eager_full_softmax():
            return torch.softmax(logits.float(), dim=-1)[:, yes_id]

        def eager_two_token():
            yn = torch.stack([logits[:, no_id], logits[:, yes_id]], dim=-1).float()
            return torch.softmax(yn, dim=-1)[:, 1]

        p_tri = fused_binary_rerank_prob(logits, no_id, yes_id)
        p_ref = eager_two_token()
        max_err = float((p_tri - p_ref).abs().max().item())
        assert max_err < 1e-5, f"Rerank prob mismatch: {max_err}"

        ms_full = float(triton.testing.do_bench(eager_full_softmax, warmup=25, rep=100))
        ms_two = float(triton.testing.do_bench(eager_two_token, warmup=25, rep=100))
        ms_tri = float(triton.testing.do_bench(lambda: fused_binary_rerank_prob(logits, no_id, yes_id), warmup=25, rep=100))

        row = {
            "op": "fused_binary_rerank_prob",
            "batch": batch,
            "vocab": vocab,
            "max_abs_err": round(max_err, 7),
            "full_vocab_softmax_ms": round(ms_full, 4),
            "two_token_eager_ms": round(ms_two, 4),
            "triton_ms": round(ms_tri, 4),
            "speedup_vs_full_softmax": round(ms_full / ms_tri, 1),
            "speedup_vs_two_token": round(ms_two / ms_tri, 2),
        }
        results.append(row)
        print(
            f"[RerankProb B={batch:4d} V={vocab}] full_softmax={ms_full:.3f}ms | "
            f"two_tok_eager={ms_two:.4f}ms | triton={ms_tri:.4f}ms | "
            f"speedup={row['speedup_vs_full_softmax']:.1f}x vs full softmax",
            flush=True,
        )
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=Path("results/triton_kernels.json"))
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required to benchmark Triton kernels."
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Benchmarking Triton kernels on {gpu_name} (PyTorch {torch.__version__}, Triton {triton.__version__})", flush=True)

    res = {
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "rmsnorm_residual": bench_rmsnorm_residual(device),
        "binary_rerank_prob": bench_rerank_prob(device),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved kernel benchmark results to {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
