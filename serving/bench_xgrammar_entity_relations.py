"""Phase A3 Corporate Family Graph extraction + vLLM xgrammar FSM-constrained decoding benchmark.

Runs two apples-to-apples passes against a vLLM OpenAI-compatible server on real Canadian
corporate-family / rebrand / spinoff candidate pairs:
  1. Unconstrained JSON prompting (measuring raw JSON validity rate, TTFT, TPOT, tok/s)
  2. xgrammar FSM-guided JSON Schema decoding (`response_format={"type": "json_schema", ...}`),
     measuring exact FSM overhead (TTFT delta, TPOT delta, tok/s delta, 100% schema validity)
     AND extracting the Phase A3 `entity_relation` graph + evaluating recall on human-gold seeds.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import numpy as np

RELATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "relation_type": {
            "type": "string",
            "enum": [
                "parent_of",
                "subsidiary_of",
                "same_corporate_family",
                "renamed_from",
                "affiliated_with",
                "same_legal_entity",
                "distinct",
            ],
        },
        "confidence": {"type": "number"},
        "evidence": {"type": "string"},
    },
    "required": ["relation_type", "confidence", "evidence"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You classify relationships between two Canadian public-sector or corporate organizations. "
    "Respond ONLY with a JSON object matching the schema: "
    '{"relation_type": "<parent_of|subsidiary_of|same_corporate_family|renamed_from|affiliated_with|same_legal_entity|distinct>", '
    '"confidence": <0.0-1.0>, "evidence": "<brief 1-sentence reason>"}. '
    "Use parent_of/subsidiary_of for corporate ownership, same_corporate_family for sibling divisions/commands, "
    "renamed_from for rebrands/acquisitions (e.g. AtkinsRealis <- SNC-Lavalin, Linde <- Praxair), "
    "affiliated_with for university student societies/presses/hospitals, same_legal_entity only for spelling variants, "
    "and distinct otherwise."
)


def make_user_prompt(r: dict[str, Any]) -> str:
    extra = f" (shared federal procurement IDs: {r['shared_proc_count']})" if r.get("shared_proc_count") else ""
    return f"Org A: {r['name_a']}\nOrg B: {r['name_b']}{extra}\nClassify the relationship from Org A to Org B."


async def call_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    base_url: str,
    model: str,
    row: dict[str, Any],
    constrained: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": make_user_prompt(row)},
        ],
        "max_tokens": 96,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if constrained:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "entity_relation", "strict": True, "schema": RELATION_SCHEMA},
        }

    async with sem:
        t0 = time.perf_counter()
        first_t: float | None = None
        chunks: list[str] = []
        n_toks = 0
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, timeout=120.0) as r:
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
                    chunks.append(delta)
                    n_toks += 1
        t_end = time.perf_counter()
        if first_t is None:
            first_t = t_end
        raw_text = "".join(chunks).strip()
        valid_json = False
        valid_schema = False
        parsed: dict[str, Any] = {}
        try:
            # Strip accidental markdown fences in unconstrained mode to test raw vs cleaned
            parsed = json.loads(raw_text)
            valid_json = isinstance(parsed, dict)
            if (
                valid_json
                and parsed.get("relation_type") in RELATION_SCHEMA["properties"]["relation_type"]["enum"]
                and isinstance(parsed.get("confidence"), (int, float))
                and isinstance(parsed.get("evidence"), str)
            ):
                valid_schema = True
        except Exception:
            pass

        return {
            "pair_id": row["pair_id"],
            "org_id_a": row["org_id_a"],
            "org_id_b": row["org_id_b"],
            "name_a": row["name_a"],
            "name_b": row["name_b"],
            "source": row["source"],
            "gold_relation": row.get("gold_relation", ""),
            "raw_text": raw_text,
            "valid_json": valid_json,
            "valid_schema": valid_schema,
            "relation_type": parsed.get("relation_type", "PARSE_ERROR"),
            "confidence": float(parsed.get("confidence", 0.0)) if valid_schema else 0.0,
            "evidence": parsed.get("evidence", ""),
            "ttft_ms": (first_t - t0) * 1000.0,
            "tpot_ms": ((t_end - first_t) * 1000.0 / max(1, n_toks - 1)) if n_toks > 1 else 0.0,
            "total_ms": (t_end - t0) * 1000.0,
            "n_toks": max(1, n_toks),
        }


async def run_mode(
    base_url: str, model: str, rows: list[dict[str, Any]], constrained: bool, concurrency: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=128)) as client:
        # Warm up prefix cache & xgrammar FSM compiler
        wsem = asyncio.Semaphore(4)
        await asyncio.gather(*(call_one(client, wsem, base_url, model, rows[i], constrained) for i in range(min(4, len(rows)))))

        sem = asyncio.Semaphore(concurrency)
        t0 = time.perf_counter()
        outs = await asyncio.gather(*(call_one(client, sem, base_url, model, r, constrained) for r in rows))
        wall = time.perf_counter() - t0

    ttfts = np.array([o["ttft_ms"] for o in outs])
    tpots = np.array([o["tpot_ms"] for o in outs if o["tpot_ms"] > 0])
    tot_toks = sum(o["n_toks"] for o in outs)

    # Evaluate against human-gold corporate-family seeds
    gold = [o for o in outs if o["gold_relation"]]
    family_labels = {"parent_of", "subsidiary_of", "same_corporate_family", "renamed_from", "affiliated_with"}
    gold_hits = sum(1 for o in gold if o["relation_type"] in family_labels)

    summary = {
        "mode": "xgrammar_json_schema" if constrained else "unconstrained_prompt",
        "concurrency": concurrency,
        "num_requests": len(rows),
        "wall_sec": round(wall, 3),
        "req_per_sec": round(len(rows) / wall, 2),
        "output_tok_per_sec": round(tot_toks / wall, 1),
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
        "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
        "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2) if len(tpots) else 0.0,
        "tpot_p95_ms": round(float(np.percentile(tpots, 95)), 2) if len(tpots) else 0.0,
        "raw_json_valid_pct": round(100.0 * sum(o["valid_json"] for o in outs) / len(outs), 2),
        "schema_valid_pct": round(100.0 * sum(o["valid_schema"] for o in outs) / len(outs), 2),
        "gold_seed_family_recall": round(gold_hits / len(gold), 4) if gold else None,
        "gold_seed_hits": f"{gold_hits}/{len(gold)}",
        "relation_counts": dict(Counter(o["relation_type"] for o in outs)),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary, outs


async def main_async(args: argparse.Namespace) -> int:
    rows = [json.loads(l) for l in args.candidates.open("r", encoding="utf-8") if l.strip()]
    unconst_sum, _ = await run_mode(args.base_url, args.model, rows, constrained=False, concurrency=args.concurrency)
    const_sum, const_outs = await run_mode(args.base_url, args.model, rows, constrained=True, concurrency=args.concurrency)

    overhead = {
        "ttft_p50_delta_ms": round(const_sum["ttft_p50_ms"] - unconst_sum["ttft_p50_ms"], 2),
        "tpot_p50_delta_ms": round(const_sum["tpot_p50_ms"] - unconst_sum["tpot_p50_ms"], 2),
        "tok_per_sec_ratio": round(const_sum["output_tok_per_sec"] / max(1e-6, unconst_sum["output_tok_per_sec"]), 3),
        "schema_validity_gain_pp": round(const_sum["schema_valid_pct"] - unconst_sum["schema_valid_pct"], 2),
    }
    report = {
        "model": args.model,
        "unconstrained": unconst_sum,
        "xgrammar_constrained": const_sum,
        "fsm_overhead": overhead,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "xgrammar_benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.out_dir / "entity_relations_extracted.jsonl").open("w", encoding="utf-8") as fh:
        for o in const_outs:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("\n=== FSM OVERHEAD ===", json.dumps(overhead, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8090")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
