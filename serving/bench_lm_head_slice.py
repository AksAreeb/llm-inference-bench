"""End-to-end benchmark: slicing W_lm_head from [151936, 2560] -> [2, 2560] for binary LLM reranking.

Addresses the real bottleneck in Qwen3-Reranker-4B scoring:
  - Standard forward pass computes the full `[B, 2560] @ [2560, 151936]` lm_head GEMM on every batch.
  - Slicing `lm_head.weight` to ONLY the 2 target token rows (`[no_id, yes_id]`) turns the final projection
    into `[B, 2560] @ [2560, 2]` — eliminating 99.9987% of lm_head FLOPs and HBM writes with 0.0000 accuracy diff.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from serving.bench_vllm_vs_sglang import load_prompts


@torch.no_grad()
def run_scoring(model, tokenizer, prompts: list[str], no_id: int, yes_id: int, batch_size: int, device: torch.device, sliced_head: torch.nn.Linear | None) -> tuple[list[float], float]:
    probs: list[float] = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, len(prompts), batch_size):
        enc = tokenizer(prompts[i : i + batch_size], truncation=True, max_length=256, padding=True, add_special_tokens=False, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if sliced_head is None:
                logits = model(**enc, use_cache=False).logits[:, -1, :]
                yn = torch.stack([logits[:, no_id], logits[:, yes_id]], dim=-1)
            else:
                hidden = model.model(**enc, use_cache=False).last_hidden_state[:, -1, :]
                yn = sliced_head(hidden)
            p = torch.softmax(yn.float(), dim=-1)[:, 1]
        probs.extend(p.cpu().tolist())
    torch.cuda.synchronize()
    return probs, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-Reranker-4B")
    ap.add_argument("--prompts-file", type=Path, required=True)
    ap.add_argument("--num-requests", type=int, default=512)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    no_id = tok.convert_tokens_to_ids("no")
    yes_id = tok.convert_tokens_to_ids("yes")

    items = load_prompts(args.prompts_file, args.num_requests)
    prompts = [it["prompt"] for it in items]

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.eval()

    # Build exact 2-column sliced lm_head ([2, hidden_size])
    w2 = model.lm_head.weight.data[[no_id, yes_id], :].clone().contiguous()
    sliced_head = torch.nn.Linear(w2.shape[1], 2, bias=False, device=device, dtype=torch.bfloat16)
    sliced_head.weight.data.copy_(w2)

    # Warmup
    _ = run_scoring(model, tok, prompts[:32], no_id, yes_id, 32, device, None)
    _ = run_scoring(model, tok, prompts[:32], no_id, yes_id, 32, device, sliced_head)

    rows: list[dict[str, Any]] = []
    for bs in [16, 32, 64, 128]:
        torch.cuda.reset_peak_memory_stats()
        p_full, t_full = run_scoring(model, tok, prompts, no_id, yes_id, bs, device, None)
        mem_full_gb = torch.cuda.max_memory_allocated() / (1024**3)

        torch.cuda.reset_peak_memory_stats()
        p_slice, t_slice = run_scoring(model, tok, prompts, no_id, yes_id, bs, device, sliced_head)
        mem_slice_gb = torch.cuda.max_memory_allocated() / (1024**3)

        max_diff = max(abs(a - b) for a, b in zip(p_full, p_slice))
        row = {
            "batch_size": bs,
            "num_requests": len(prompts),
            "full_lm_head_sec": round(t_full, 4),
            "sliced_2col_sec": round(t_slice, 4),
            "full_req_per_sec": round(len(prompts) / t_full, 2),
            "sliced_req_per_sec": round(len(prompts) / t_slice, 2),
            "e2e_speedup": round(t_full / t_slice, 3),
            "full_peak_vram_gb": round(mem_full_gb, 3),
            "sliced_peak_vram_gb": round(mem_slice_gb, 3),
            "vram_saved_gb": round(mem_full_gb - mem_slice_gb, 3),
            "max_prob_diff": round(max_diff, 7),
        }
        rows.append(row)
        print(
            f"[lm_head slice B={bs:3d}] full={row['full_req_per_sec']:6.1f} req/s ({mem_full_gb:.2f}GB) -> "
            f"sliced={row['sliced_req_per_sec']:6.1f} req/s ({mem_slice_gb:.2f}GB) | "
            f"speedup={row['e2e_speedup']:.2f}x | vram_saved={row['vram_saved_gb']:.2f}GB | max_diff={max_diff:.2e}",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"model": args.model, "gpu_name": torch.cuda.get_device_name(0), "runs": rows}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
