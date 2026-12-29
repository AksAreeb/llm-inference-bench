"""Async OpenAI-compatible serving benchmark for vLLM vs. SGLang (TTFT, TPOT, throughput, prefix caching, and accuracy).

Designed to benchmark any OpenAI-compatible LLM server (vLLM or SGLang) on:
  1. Shared-prefix MACE entity-resolution reranking prompts (measuring prefix-cache speedup + exact accuracy
     on the sealed 212-pair human-gold test set when logprobs are returned).
  2. Multi-token generation workload (measuring TTFT, TPOT/ITL, and output tokens/sec across concurrency 1, 8, 32, 64).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

SYSTEM_PROMPT = (
    'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
    'Note that the answer can only be "yes" or "no".'
)
INSTRUCT = (
    "Determine whether two Canadian public-sector organization names refer to the exact same legal entity "
    "(yes), rather than different entities or distinct corporate-family members such as parent/subsidiary, "
    "regional chapters, affiliated hospitals, or student societies (no)."
)


def build_rerank_prompt(name_a: str, prov_a: str, name_b: str, prov_b: str) -> str:
    qa = f"{name_a.strip()} [PROV: {prov_a.strip().upper()}]" if prov_a.strip() else name_a.strip()
    db = f"{name_b.strip()} [PROV: {prov_b.strip().upper()}]" if prov_b.strip() else name_b.strip()
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n<Instruct>: {INSTRUCT}\n<Query>: {qa}\n<Document>: {db}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def load_prompts(prompts_file: Path, limit: int) -> list[dict[str, Any]]:
    if prompts_file.suffix == ".json":
        data = json.loads(prompts_file.read_text(encoding="utf-8"))
        rows = data.get("pairs", data)
    else:
        rows = [json.loads(l) for l in prompts_file.open("r", encoding="utf-8") if l.strip()]
    out = []
    for r in rows:
        out.append({
            "pair_id": r.get("pair_id", ""),
            "prompt": build_rerank_prompt(r.get("name_a", ""), r.get("prov_a", ""), r.get("name_b", ""), r.get("prov_b", "")),
            "gold_label": r.get("gold_label", r.get("raw_label", "")),
            "bn_conflict": int(r.get("bn_conflict", 0)),
        })
    if limit > len(out):
        # Cycle deterministically for high-concurrency stress test
        reps = math.ceil(limit / len(out))
        out = (out * reps)[:limit]
    else:
        out = out[:limit]
    return out


async def send_completion_stream(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    want_logprobs: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": not want_logprobs,
    }
    if want_logprobs:
        payload["logprobs"] = 5

    async with sem:
        t0 = time.perf_counter()
        if want_logprobs:
            r = await client.post(f"{base_url}/v1/completions", json=payload, timeout=60.0)
            r.raise_for_status()
            t_end = time.perf_counter()
            j = r.json()
            choice = j["choices"][0]
            top_lp = ((choice.get("logprobs") or {}).get("top_logprobs") or [{}])[0] or {}
            # Extract exact P(yes | yes, no) from top_logprobs
            lp_yes = top_lp.get("yes", top_lp.get("Yes", -20.0))
            lp_no = top_lp.get("no", top_lp.get("No", -20.0))
            m = max(lp_yes, lp_no)
            prob_yes = math.exp(lp_yes - m) / (math.exp(lp_yes - m) + math.exp(lp_no - m))
            usage = j.get("usage") or {}
            return {
                "ttft_ms": (t_end - t0) * 1000.0,
                "total_ms": (t_end - t0) * 1000.0,
                "tpot_ms": 0.0,
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 1)),
                "prob_yes": prob_yes,
            }

        # Streaming mode for true TTFT and TPOT measurement
        first_tok_t: float | None = None
        n_toks = 0
        async with client.stream("POST", f"{base_url}/v1/completions", json=payload, timeout=120.0) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                body = line[6:].strip()
                if body == "[DONE]":
                    break
                chunk = json.loads(body)
                txt = (chunk.get("choices") or [{}])[0].get("text", "")
                if txt:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    n_toks += 1
        t_end = time.perf_counter()
        if first_tok_t is None:
            first_tok_t = t_end
        ttft_ms = (first_tok_t - t0) * 1000.0
        total_ms = (t_end - t0) * 1000.0
        tpot_ms = ((t_end - first_tok_t) * 1000.0 / max(1, n_toks - 1)) if n_toks > 1 else 0.0
        return {
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "tpot_ms": tpot_ms,
            "prompt_tokens": 0,
            "completion_tokens": max(1, n_toks),
            "prob_yes": None,
        }


async def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    items = load_prompts(args.prompts_file, args.num_requests)
    out: dict[str, Any] = {
        "engine": args.engine,
        "label": args.label,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "num_requests": len(items),
        "runs": [],
    }

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=256, max_keepalive_connections=128)) as client:
        # Warm up prefix cache / CUDA graphs with 4 requests
        warm_sem = asyncio.Semaphore(4)
        await asyncio.gather(
            *(send_completion_stream(client, warm_sem, args.base_url, args.model, items[i]["prompt"], args.max_tokens, args.eval_accuracy) for i in range(min(4, len(items))))
        )

        for conc in args.concurrency:
            sem = asyncio.Semaphore(conc)
            t0 = time.perf_counter()
            res = await asyncio.gather(
                *(send_completion_stream(client, sem, args.base_url, args.model, it["prompt"], args.max_tokens, args.eval_accuracy) for it in items)
            )
            elapsed = time.perf_counter() - t0
            ttfts = np.array([r["ttft_ms"] for r in res])
            tpots = np.array([r["tpot_ms"] for r in res if r["tpot_ms"] > 0])
            totals = np.array([r["total_ms"] for r in res])
            tot_comp_toks = sum(r["completion_tokens"] for r in res)

            row: dict[str, Any] = {
                "concurrency": conc,
                "wall_sec": round(elapsed, 3),
                "req_per_sec": round(len(items) / elapsed, 2),
                "output_tok_per_sec": round(tot_comp_toks / elapsed, 1),
                "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
                "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
                "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2) if len(tpots) else 0.0,
                "tpot_p95_ms": round(float(np.percentile(tpots, 95)), 2) if len(tpots) else 0.0,
                "e2e_p50_ms": round(float(np.percentile(totals, 50)), 2),
                "e2e_p95_ms": round(float(np.percentile(totals, 95)), 2),
            }

            if args.eval_accuracy and conc == args.concurrency[0]:
                # Compute exact precision/recall/F1 on the 212 frozen test pairs at t=0.50
                tp = fp = fn = fam_fp = 0
                for it, r in zip(items, res):
                    p = 0.0 if it["bn_conflict"] == 1 else float(r["prob_yes"] or 0.0)
                    pred = 1 if p >= 0.50 else 0
                    is_pos = it["gold_label"] in {"same_entity", "S"}
                    is_fam = it["gold_label"] in {"corporate_family", "F"}
                    if is_pos and pred == 1:
                        tp += 1
                    elif not is_pos and pred == 1:
                        fp += 1
                        if is_fam:
                            fam_fp += 1
                    elif is_pos and pred == 0:
                        fn += 1
                prec = round(tp / (tp + fp), 4) if (tp + fp) else 1.0
                rec = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
                f1 = round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0
                row["frozen_eval_t50"] = {"tp": tp, "fp": fp, "fn": fn, "family_false_merges": fam_fp, "precision": prec, "recall": rec, "f1": f1}

            out["runs"].append(row)
            print(f"[{args.engine} | {args.label} | c={conc:2d}] {row['req_per_sec']:6.1f} req/s | {row['output_tok_per_sec']:7.1f} tok/s | TTFT p50={row['ttft_p50_ms']:.1f}ms p95={row['ttft_p95_ms']:.1f}ms | TPOT p50={row['tpot_p50_ms']:.2f}ms", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", type=str, required=True, choices=["vllm", "sglang"])
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--prompts-file", type=Path, required=True)
    ap.add_argument("--num-requests", type=int, default=212)
    ap.add_argument("--max-tokens", type=int, default=1)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64])
    ap.add_argument("--eval-accuracy", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    asyncio.run(run_sweep(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
