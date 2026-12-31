"""Generate publication-grade benchmark charts from verified RTX 4090 JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHARTS = ROOT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

# Clean modern styling (readable on both GitHub light & dark themes via white figure facecolor)
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#d0d7de",
    "axes.grid": True,
    "grid.color": "#e5e7eb",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.framealpha": 0.95,
})

C_BLUE = "#2563eb"
C_TEAL = "#0d9488"
C_ORANGE = "#ea580c"
C_RED = "#dc2626"
C_SLATE = "#64748b"
C_PURPLE = "#7c3aed"


def plot_triton_hbm() -> None:
    data = json.loads((ROOT / "results" / "triton_kernels.json").read_text(encoding="utf-8"))
    rows = data["rmsnorm_residual"]
    labels = [f"{r['M']}x{r['N']}" for r in rows]
    x = np.arange(len(labels))
    w = 0.26

    eager = [r["eager_gbps"] for r in rows]
    comp = [r["compile_gbps"] for r in rows]
    triton = [r["triton_gbps"] for r in rows]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    b1 = ax.bar(x - w, eager, w, label="PyTorch Eager", color=C_SLATE)
    b2 = ax.bar(x, comp, w, label="torch.compile", color=C_ORANGE)
    b3 = ax.bar(x + w, triton, w, label="Custom Triton (Fused)", color=C_BLUE)

    ax.axhline(1008.0, color=C_RED, linestyle="--", linewidth=1.4, label="RTX 4090 HBM Peak (1,008 GB/s)")

    for rect, r in zip(b3, rows):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 18,
            f"{r['triton_gbps']:.0f}\n({r['speedup_vs_eager']:.1f}x)",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=C_BLUE,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1140)
    ax.set_ylabel("Achieved HBM Bandwidth (GB/s)")
    ax.set_xlabel("Tensor Shape (Tokens M × Hidden Dim N, bf16)")
    ax.set_title("Fused Triton RMSNorm + Residual vs. PyTorch Eager & torch.compile (RTX 4090)")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(CHARTS / "01_triton_hbm_roofline.png", dpi=160)
    plt.close(fig)


def plot_lm_head_slice() -> None:
    data = json.loads((ROOT / "results_a3" / "lm_head_slice.json").read_text(encoding="utf-8"))
    rows = data["runs"]
    bs = [str(r["batch_size"]) for r in rows]
    x = np.arange(len(bs))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=160)

    # Panel 1: Peak VRAM
    full_v = [r["full_peak_vram_gb"] for r in rows]
    sl_v = [r["sliced_peak_vram_gb"] for r in rows]
    ax1.bar(x - w / 2, full_v, w, label="Full W_lm_head [151936, 2560]", color=C_SLATE)
    b_sl = ax1.bar(x + w / 2, sl_v, w, label="2-Col Sliced [2, 2560]", color=C_TEAL)
    for idx, r in enumerate(rows):
        saved = r["vram_saved_gb"]
        ax1.text(
            x[idx] + w / 2,
            sl_v[idx] + 0.45,
            f"-{saved:.1f} GB",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=C_TEAL,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"B={b}" for b in bs])
    ax1.set_ylim(0, 23.5)
    ax1.set_ylabel("Peak GPU VRAM (GB)")
    ax1.set_title("Peak VRAM: -11.01 GB (-54.2%) at B=128")
    ax1.legend(loc="upper left")

    # Panel 2: E2E Throughput
    full_r = [r["full_req_per_sec"] for r in rows]
    sl_r = [r["sliced_req_per_sec"] for r in rows]
    ax2.bar(x - w / 2, full_r, w, label="Full W_lm_head", color=C_SLATE)
    ax2.bar(x + w / 2, sl_r, w, label="2-Col Sliced", color=C_BLUE)
    for idx, r in enumerate(rows):
        pct = (r["e2e_speedup"] - 1.0) * 100.0
        ax2.text(
            x[idx] + w / 2,
            sl_r[idx] + 1.8,
            f"+{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=C_BLUE,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"B={b}" for b in bs])
    ax2.set_ylim(0, 125)
    ax2.set_ylabel("End-to-End Throughput (req/s)")
    ax2.set_title("End-to-End Throughput: +16.8% at B=128")
    ax2.legend(loc="upper right")

    fig.suptitle("Qwen3-Reranker-4B: Slicing W_lm_head Before Final Matmul (RTX 4090)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(CHARTS / "02_lm_head_vram_and_throughput.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_vllm_vs_sglang() -> None:
    v_off = json.loads((ROOT / "results_a3" / "vllm_bf16_base_nocache.json").read_text(encoding="utf-8"))["runs"]
    v_on = json.loads((ROOT / "results_a3" / "vllm_bf16_base_apc.json").read_text(encoding="utf-8"))["runs"]
    s_off = json.loads((ROOT / "results" / "sglang_bf16_noradix.json").read_text(encoding="utf-8"))["runs"]
    s_on = json.loads((ROOT / "results" / "sglang_bf16_radix.json").read_text(encoding="utf-8"))["runs"]

    concs = [r["concurrency"] for r in v_on]
    x = np.arange(len(concs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=160)

    # Panel 1: Throughput
    ax1.plot(x, [r["req_per_sec"] for r in v_off], marker="o", linestyle="--", color=C_SLATE, label="vLLM APC OFF")
    ax1.plot(x, [r["req_per_sec"] for r in v_on], marker="o", linewidth=2.2, color=C_BLUE, label="vLLM APC ON")
    ax1.plot(x, [r["req_per_sec"] for r in s_off], marker="s", linestyle="--", color=C_ORANGE, label="SGLang Radix OFF")
    ax1.plot(x, [r["req_per_sec"] for r in s_on], marker="s", linewidth=2.2, color=C_TEAL, label="SGLang Radix ON")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"c={c}" for c in concs])
    ax1.set_ylabel("Throughput (req/s)")
    ax1.set_title("Shared-Prefix Reranking Throughput")
    ax1.legend(loc="upper left")

    # Annotate c=64
    ax1.annotate(
        "326.5 req/s\n(+36.4% vs vLLM APC)",
        xy=(3, s_on[-1]["req_per_sec"]),
        xytext=(1.75, 345),
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.2},
        fontsize=8.5,
        fontweight="bold",
        color=C_TEAL,
    )

    # Panel 2: TTFT p95
    ax2.plot(x, [r["ttft_p95_ms"] for r in v_off], marker="o", linestyle="--", color=C_SLATE, label="vLLM APC OFF")
    ax2.plot(x, [r["ttft_p95_ms"] for r in v_on], marker="o", linewidth=2.2, color=C_BLUE, label="vLLM APC ON")
    ax2.plot(x, [r["ttft_p95_ms"] for r in s_off], marker="s", linestyle="--", color=C_ORANGE, label="SGLang Radix OFF")
    ax2.plot(x, [r["ttft_p95_ms"] for r in s_on], marker="s", linewidth=2.2, color=C_TEAL, label="SGLang Radix ON")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"c={c}" for c in concs])
    ax2.set_ylabel("TTFT p95 Latency (ms, lower is better)")
    ax2.set_title("Tail Latency (TTFT p95)")
    ax2.legend(loc="upper left")

    fig.suptitle("Apples-to-Apples Base Qwen3-Reranker-4B (BF16, No LoRA): vLLM APC vs. SGLang RadixAttention", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(CHARTS / "03_vllm_vs_sglang_prefix_caching.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_multilora_and_kv_cliff() -> None:
    ml = json.loads((ROOT / "results_ml" / "multilora_scaling.json").read_text(encoding="utf-8"))["runs"]
    kv = json.loads((ROOT / "results_ml" / "prefix_cache_contention.json").read_text(encoding="utf-8"))["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=160)

    # Panel 1: Multi-LoRA Scaling
    ks = [str(r["active_tenants_or_loras"]) for r in ml]
    x1 = np.arange(len(ks))
    rps1 = [r["req_per_sec"] for r in ml]
    tpot1 = [r["tpot_p50_ms"] for r in ml]

    bars = ax1.bar(x1, rps1, width=0.48, color=C_BLUE, alpha=0.85, label="Throughput (req/s)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"K={k}" for k in ks])
    ax1.set_ylim(0, 60)
    ax1.set_ylabel("Throughput (req/s)", color=C_BLUE)
    ax1.set_xlabel("Concurrent Active Rank-16 LoRA Adapters (c=32)")
    ax1.set_title("Multi-LoRA Scaling: Flat to K=8, -11.8% at K=16")

    ax1b = ax1.twinx()
    ax1b.grid(False)
    ax1b.plot(x1, tpot1, color=C_ORANGE, marker="o", linewidth=2.2, label="Decode TPOT p50 (ms)")
    ax1b.set_ylim(0, 24)
    ax1b.set_ylabel("Decode TPOT p50 (ms)", color=C_ORANGE)
    for i, val in enumerate(tpot1):
        ax1b.text(i, val + 0.7, f"{val:.1f}ms", ha="center", fontsize=8.5, fontweight="bold", color=C_ORANGE)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left")

    # Panel 2: Multi-Tenant KV-Cache Eviction Cliff
    ts = [str(r["active_tenants_or_loras"]) for r in kv]
    x2 = np.arange(len(ts))
    hits = [r["prefix_cache_hit_rate_pct"] for r in kv]
    ttft = [r["ttft_p50_ms"] for r in kv]

    ax2.bar(x2, hits, width=0.48, color=C_TEAL, alpha=0.82, label="Prefix-Cache Hit Rate (%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"T={t}" for t in ts])
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Prefix-Cache Hit Rate (% from /metrics)", color=C_TEAL)
    ax2.set_xlabel("Distinct ~900-Token Tenant Prefixes (c=32)")
    ax2.set_title("Multi-Tenant KV-Cache Eviction Cliff (5.15x Drop)")

    for i, val in enumerate(hits):
        ax2.text(i, val + 2.5, f"{val:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=C_TEAL)

    ax2b = ax2.twinx()
    ax2b.grid(False)
    ax2b.plot(x2, ttft, color=C_RED, marker="D", linewidth=2.2, label="TTFT p50 (ms)")
    ax2b.set_ylim(0, 2650)
    ax2b.set_ylabel("TTFT p50 Latency (ms)", color=C_RED)
    for i, val in enumerate(ttft):
        ax2b.text(i, val + 75, f"{val:.0f}ms", ha="center", fontsize=8.5, fontweight="bold", color=C_RED)

    h3, l3 = ax2.get_legend_handles_labels()
    h4, l4 = ax2b.get_legend_handles_labels()
    ax2.legend(h3 + h4, l3 + l4, loc="center left")

    fig.suptitle("vLLM Multi-Tenant Serving Bottlenecks on Qwen3-4B (RTX 4090)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(CHARTS / "04_multilora_and_kv_eviction_cliff.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_w8a16_gemv() -> None:
    data = json.loads((ROOT / "results" / "triton_w8a16_gemv.json").read_text(encoding="utf-8"))
    rows = data["w8a16_decode_gemv"]
    m1_rows = [r for r in rows if r["M"] == 1]
    llama_rows = [r for r in rows if "14336x4096" in r["label"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=160)

    # Panel 1: M=1 single-token decode latency across LLM shapes
    labels1 = [r["label"].replace(" (", "\n(") for r in m1_rows]
    x1 = np.arange(len(labels1))
    w = 0.26
    ax1.bar(x1 - w, [r["naive_w8a16_ms"] for r in m1_rows], w, label="PyTorch Naive W8A16", color=C_SLATE)
    ax1.bar(x1, [r["cublas_bf16_ms"] for r in m1_rows], w, label="cuBLAS BF16", color=C_ORANGE)
    b3 = ax1.bar(x1 + w, [r["triton_w8a16_ms"] for r in m1_rows], w, label="Triton Fused W8A16", color=C_BLUE)
    for rect, r in zip(b3, m1_rows):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 0.012,
            f"{r['speedup_vs_cublas_bf16']:.2f}x\nvs BF16",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=C_BLUE,
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels1, fontsize=8.5)
    ax1.set_ylim(0, 0.68)
    ax1.set_ylabel("Latency (ms, lower is better)")
    ax1.set_title("M=1 Decode: Beats cuBLAS BF16 up to 1.47x (5.8x vs Naive)")
    ax1.legend(loc="upper left")

    # Panel 2: Scalar SIMT vs Tensor Core crossover across M=1, 4, 8 (Llama-8B MLP)
    ms = [r["M"] for r in llama_rows]
    x2 = np.arange(len(ms))
    ax2.plot(x2, [r["cublas_bf16_ms"] for r in llama_rows], marker="o", linewidth=2.2, color=C_ORANGE, label="cuBLAS BF16 (Tensor Cores)")
    ax2.plot(x2, [r["triton_w8a16_ms"] for r in llama_rows], marker="s", linewidth=2.2, color=C_BLUE, label="Triton Scalar W8A16 (FP32 SIMT)")
    ax2.plot(x2, [r["naive_w8a16_ms"] for r in llama_rows], marker="^", linestyle="--", color=C_SLATE, label="PyTorch Naive W8A16")
    for i, r in enumerate(llama_rows):
        ax2.text(i, r["triton_w8a16_ms"] + 0.025, f"{r['speedup_vs_cublas_bf16']:.2f}x", ha="center", fontsize=8.5, fontweight="bold", color=C_BLUE)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"M={m}\n(AI={r['arithmetic_intensity_flops_per_byte']:.0f} F/B)" for m, r in zip(ms, llama_rows)])
    ax2.set_ylim(0, 0.72)
    ax2.set_ylabel("Latency (ms, lower is better)")
    ax2.set_title("Llama-8B MLP: M=1 Bandwidth Win vs. M>=4 Tensor-Core Crossover")
    ax2.legend(loc="upper left")

    fig.suptitle("Custom Triton Fused W8A16 (INT8) Decode GEMV on RTX 4090", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(CHARTS / "05_triton_w8a16_decode_gemv.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    plot_triton_hbm()
    plot_lm_head_slice()
    plot_vllm_vs_sglang()
    plot_multilora_and_kv_cliff()
    plot_w8a16_gemv()
    for p in sorted(CHARTS.glob("*.png")):
        print(f"WROTE {p.name} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
