"""Multi-LoRA scheduling & multi-tenant KV-cache / prefix-cache contention benchmark for vLLM.

Measures two production multi-tenant LLM serving bottlenecks on an OpenAI-compatible vLLM server:
  1. Multi-LoRA scaling (`--mode multilora`):
     Sweeps K in [1, 4, 8, 16] active concurrent LoRA adapters at fixed concurrency (default c=32)
     and measures req/s, output tok/s, TTFT p50/p95, TPOT p50/p95, plus live vLLM Prometheus
     metrics (KV-cache usage, prefix-cache hit rate, preemptions).
  2. Multi-tenant prefix-cache contention (`--mode prefix_contention`):
     Sweeps T in [1, 4, 16, 64] distinct ~900-token tenant system prompts under fixed KV-cache
     budget so the cache transitions from 100% hit rate -> partial hit -> thrashing/eviction,
     measuring exact prefix-cache hit rate (from `/metrics`), TTFT p50/p95, TPOT p50/p95, and
     throughput degradation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np


def make_tenant_system_prompt(tenant_idx: int, approx_tokens: int = 850) -> str:
    """Deterministic ~approx_tokens tenant-specific system prompt (unique prefix per tenant)."""
    header = (
        f"You are the dedicated compliance and entity-resolution assistant for Tenant #{tenant_idx:03d} "
        f"(Organization Profile ID: TENANT-{tenant_idx:03d}-CA). "
        "Follow every rule in this tenant's policy handbook strictly before answering.\n"
    )
    # ~18 tokens per policy line; unique tenant_idx on every line prevents accidental cross-tenant block sharing
    lines = [
        f"Rule {i:02d} [Tenant-{tenant_idx:03d}]: Verify legal entity boundaries, federal business numbers, "
        f"provincial registry codes, and corporate family separation for division {i:02d} before merging."
        for i in range(1, max(2, approx_tokens // 22))
    ]
    return header + "\n".join(lines)


def make_user_query(req_idx: int) -> str:
    orgs = [
        ("Bell Canada", "Bell Mobility Inc."),
        ("Royal Bank of Canada", "RBC Dominion Securities Inc."),
        ("SNC-Lavalin Group Inc.", "AtkinsRealis Canada Inc."),
        ("Queen's University", "Alma Mater Society of Queen's University"),
        ("University of Toronto", "University of Toronto Students' Union"),
        ("Hydro One Networks Inc.", "Hydro One Remote Communities Inc."),
        ("Canadian National Railway Company", "CN Rail"),
        ("Metrolinx", "GO Transit"),
    ]
    a, b = orgs[req_idx % len(orgs)]
    return (
        f"Request #{req_idx:04d}: Compare '{a}' and '{b}'. "
        "In 1-2 short sentences, state whether they are the same legal entity or distinct corporate-family members."
    )


async def scrape_vllm_metrics(client: httpx.AsyncClient, base_url: str) -> dict[str, float]:
    """Read key Prometheus counters/gauges from vLLM's /metrics endpoint."""
    out: dict[str, float] = {}
    try:
        r = await client.get(f"{base_url}/metrics", timeout=10.0)
        r.raise_for_status()
        text = r.text
    except Exception:
        return out

    patterns = {
        "prefix_cache_hits": r"^vllm:prefix_cache_hits_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
        "prefix_cache_queries": r"^vllm:prefix_cache_queries_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
        "kv_cache_usage_perc": r"^vllm:kv_cache_usage_perc(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
        "num_preemptions": r"^vllm:num_preemptions_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
        # Fallback metric names for older/newer vLLM versions
        "gpu_cache_usage_perc": r"^vllm:gpu_cache_usage_perc(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
    }
    for key, pat in patterns.items():
        vals = [float(m.group(1)) for m in re.finditer(pat, text, flags=re.MULTILINE)]
        if vals:
            out[key] = sum(vals)
    return out


async def send_streaming_chat(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    async with sem:
        t0 = time.perf_counter()
        first_t: float | None = None
        n_toks = 0
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, timeout=180.0) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                body = line[6:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                delta = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                if delta:
                    if first_t is None:
                        first_t = time.perf_counter()
                    n_toks += 1
        t_end = time.perf_counter()
        if first_t is None:
            first_t = t_end
        ttft_ms = (first_t - t0) * 1000.0
        total_ms = (t_end - t0) * 1000.0
        tpot_ms = ((t_end - first_t) * 1000.0 / max(1, n_toks - 1)) if n_toks > 1 else 0.0
        return {
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "tpot_ms": tpot_ms,
            "completion_tokens": n_toks,
        }


async def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {
        "mode": args.mode,
        "base_model": args.model,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "num_requests": args.num_requests,
        "runs": [],
    }

    limits = httpx.Limits(max_connections=max(64, args.concurrency * 2), max_keepalive_connections=64)
    async with httpx.AsyncClient(limits=limits) as client:
        # Warmup 4 requests so CUDA graphs / LoRA buffers are hot
        warm_model = f"{args.lora_prefix}1" if args.mode == "multilora" else args.model
        warm_sys = make_tenant_system_prompt(1, approx_tokens=args.prefix_tokens)
        sem_warm = asyncio.Semaphore(4)
        await asyncio.gather(*[
            send_streaming_chat(client, sem_warm, args.base_url, warm_model, warm_sys, make_user_query(i), args.max_tokens)
            for i in range(4)
        ])

        for k in args.sweep:
            sem = asyncio.Semaphore(args.concurrency)
            m_before = await scrape_vllm_metrics(client, args.base_url)

            # Build request plan
            reqs = []
            for i in range(args.num_requests):
                tenant_id = (i % k) + 1
                if args.mode == "multilora":
                    req_model = f"{args.lora_prefix}{tenant_id}"
                    # Shared prefix across all LoRA tenants to isolate LoRA scheduling overhead,
                    # unless --per-tenant-prefix is set.
                    sys_prompt = make_tenant_system_prompt(
                        tenant_id if args.per_tenant_prefix else 1,
                        approx_tokens=args.prefix_tokens,
                    )
                else:
                    req_model = args.model
                    sys_prompt = make_tenant_system_prompt(tenant_id, approx_tokens=args.prefix_tokens)
                reqs.append((req_model, sys_prompt, make_user_query(i)))

            # For prefix_contention, run 1 warmup pass across the K prefixes first?
            # No: sending num_requests (e.g. 160) cycles through K=1 (160x), K=4 (40x),
            # K=16 (10x), K=64 (2.5x) naturally, measuring real steady-state hit rate & eviction!
            t0 = time.perf_counter()
            results = await asyncio.gather(*[
                send_streaming_chat(client, sem, args.base_url, m, s, u, args.max_tokens)
                for (m, s, u) in reqs
            ])
            wall = time.perf_counter() - t0
            m_after = await scrape_vllm_metrics(client, args.base_url)

            ttfts = np.array([r["ttft_ms"] for r in results], dtype=np.float64)
            tpots = np.array([r["tpot_ms"] for r in results if r["tpot_ms"] > 0], dtype=np.float64)
            tot_out = sum(r["completion_tokens"] for r in results)

            hits_delta = m_after.get("prefix_cache_hits", 0.0) - m_before.get("prefix_cache_hits", 0.0)
            queries_delta = m_after.get("prefix_cache_queries", 0.0) - m_before.get("prefix_cache_queries", 0.0)
            hit_rate = round((hits_delta / queries_delta) * 100.0, 2) if queries_delta > 0 else None
            preemptions_delta = int(round(m_after.get("num_preemptions", 0.0) - m_before.get("num_preemptions", 0.0)))

            row = {
                "active_tenants_or_loras": k,
                "num_requests": args.num_requests,
                "wall_sec": round(wall, 3),
                "req_per_sec": round(args.num_requests / wall, 2),
                "output_tok_per_sec": round(tot_out / wall, 1),
                "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
                "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
                "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2) if len(tpots) else 0.0,
                "tpot_p95_ms": round(float(np.percentile(tpots, 95)), 2) if len(tpots) else 0.0,
                "prefix_cache_hit_rate_pct": hit_rate,
                "prefix_cache_hits_delta": round(hits_delta, 1),
                "prefix_cache_queries_delta": round(queries_delta, 1),
                "preemptions_delta": preemptions_delta,
            }
            out["runs"].append(row)
            print(
                f"[{args.mode} | K={k:2d}] {row['req_per_sec']:6.2f} req/s | {row['output_tok_per_sec']:7.1f} tok/s | "
                f"TTFT p50={row['ttft_p50_ms']:6.1f}ms p95={row['ttft_p95_ms']:6.1f}ms | "
                f"TPOT p50={row['tpot_p50_ms']:5.2f}ms | cache_hit={hit_rate}% | preempts={preemptions_delta}",
                flush=True,
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, required=True, choices=["multilora", "prefix_contention"])
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--lora-prefix", type=str, default="tenant_")
    ap.add_argument("--per-tenant-prefix", action="store_true")
    ap.add_argument("--prefix-tokens", type=int, default=850)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--num-requests", type=int, default=160)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--sweep", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    asyncio.run(run_sweep(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
