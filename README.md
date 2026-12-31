# llm-inference-bench

Reproducible LLM inference, structured-decoding, multi-tenant serving, and custom Triton GPU kernel benchmark suite. All numbers below were measured on an **NVIDIA RTX 4090 (24 GB, `1,008 GB/s` theoretical HBM peak)** using `Qwen/Qwen3-Reranker-4B` (with and without MACE LoRA) and `Qwen/Qwen3-4B`, with every raw JSON artifact committed in `results/`, `results_a3/`, and `results_ml/`.

---

## 1. Custom Fused Triton Kernels (`triton_kernels/`)
- **`fused_rmsnorm_residual`** (`triton_kernels/fused_rmsnorm_residual.py`): fuses `x + residual` and `RMSNorm(x + residual) * weight` into a single SRAM pass (eliminating intermediate HBM reads/writes). Achieved **`893 GB/s` (`88.6%` of RTX 4090 `1,008 GB/s` HBM peak)** and up to **`5.94×` speedup** over PyTorch eager (`0.150ms` vs `0.893ms` at `M=4096, N=4096`), beating `torch.compile` across all 6 tested hidden dimensions (`2560, 4096, 8192`).
- **`fused_w8a16_gemv`** (`triton_kernels/fused_int8_gemv.py`): fuses per-channel `INT8` weight load + on-the-fly FP32 dequantize + dot-product accumulation for memory-bound LLM decode (`M=1..8`, `AI = 2–16 FLOPs/byte`). At `M=1` single-token decode, halving HBM weight bytes beats both PyTorch naive W8A16 (**`4.53×–5.80×`**) and **NVIDIA cuBLAS BF16**: **`1.47×` faster** on `Qwen3-4B` MLP (`9728×2560`, `0.0525ms` vs `0.0773ms`, `0.00000` err) and **`1.46×` faster** on `Llama-8B` MLP (`14336×4096`, `0.0995ms` vs `0.1455ms`, `591 GB/s`). Also exposes the exact **`M >= 4` scalar-SIMT vs. Tensor Core crossover** where cuBLAS BF16 overtakes scalar FP32 accumulation (`0.74×` at `M=4`, `0.40×` at `M=8`), explaining why production W8A16/W4A16 kernels (Marlin) pad `M` onto `mma.sync` Tensor Cores.

![Fused Triton RMSNorm+Residual HBM Bandwidth](charts/01_triton_hbm_roofline.png)

![Fused Triton W8A16 Decode GEMV](charts/05_triton_w8a16_decode_gemv.png)

---

## 2. `W_lm_head` 2-Column Slicing (`serving/bench_lm_head_slice.py`)
- For binary rerankers (`yes`/`no`), projecting the hidden state through the full `[151,936, 2,560]` language-model head allocates gigabytes of unused logits in HBM.
- Slicing `W_lm_head` to `[2, 2,560]` **before** the final matmul on `Qwen/Qwen3-Reranker-4B` delivered **`+16.8%` end-to-end throughput** (`72.1 → 84.3 req/s` at `B=128`) and cut peak GPU VRAM by **`11.01 GB` (`-54.2%`, `20.32 → 9.31 GB`)**.

![W_lm_head 2-Column Slice VRAM & Throughput](charts/02_lm_head_vram_and_throughput.png)

---

## 3. Apples-to-Apples Prefix Caching & FP8 Quantization (`serving/bench_vllm_vs_sglang.py`)
- Shared-prefix entity-resolution reranking (`212` pairs, `Qwen/Qwen3-Reranker-4B`, BF16, base model, no LoRA, `c=64`):
  - **vLLM APC OFF:** `133.9 req/s` (`TTFT p50=402.8ms`, `p95=560.1ms`)
  - **vLLM APC ON:** **`239.4 req/s`** (`+78.8%`; `TTFT p50=248.0ms`, `p95=357.3ms`)
  - **SGLang RadixAttention ON:** **`326.5 req/s`** (`+36.4%` over base vLLM APC, **`5.02×`** over SGLang no-cache `65.0 req/s`; `TTFT p95=307.0ms`)
- **FP8 + LoRA accuracy verification:** vLLM native `FP8 + LoRA + APC` cut `c=1` TTFT by **`-13.0%`** (`20.2 → 17.6ms`) and raised `c=8` throughput **`+16.4%`** (`165.2 → 192.2 req/s`) with **`0.0%` accuracy loss** on the sealed 212-pair human-gold test set.

![vLLM APC vs SGLang RadixAttention](charts/03_vllm_vs_sglang_prefix_caching.png)

---

## 4. Multi-LoRA Scheduling & Multi-Tenant KV-Cache Contention (`serving/bench_multilora_kv_contention.py`)
- **Multi-LoRA scaling (`K = 1, 4, 8, 16` concurrent rank-16 LoRAs, `Qwen3-4B`, `c=32`):** throughput held flat up to `K=8` (`48.5 → 48.1 req/s`), then dropped **`-11.8%`** at `K=16` (`42.7 req/s`) while decode `TPOT p50` rose **`+31.3%`** (`13.65 → 17.92ms`) and `TTFT p95` rose **`+42.3%`** (`294.8 → 419.5ms`).
- **Multi-tenant KV-cache eviction cliff (`T = 1, 4, 16, 64` distinct ~900-token tenant prefixes, `c=32`, live vLLM Prometheus `/metrics`):**
  - `T=1..4` sustained `93.5% → 92.0%` prefix-cache hit rate (`46.4 → 43.6 req/s`, `TTFT p50 ~180ms`).
  - At `T=16`, cache hit rate collapsed to **`4.80%`** (**`0.24%`** at `T=64`), crashing throughput **`5.15×`** (`46.4 → 9.0 req/s`), exploding `TTFT p50` **`12.2×`** (`180.9 → 2,210.9ms`), and more than doubling decode `TPOT` (`16.21 → 40.31ms`) via chunked-prefill interference—quantifying why multi-tenant serving requires prefix-aware / tenant-affinity routing.

![Multi-LoRA Scaling & KV-Cache Eviction Cliff](charts/04_multilora_and_kv_eviction_cliff.png)

---

## 5. `vLLM xgrammar` FSM-Constrained JSON Decoding (`serving/bench_xgrammar_entity_relations.py`)
- On `Qwen/Qwen3-4B` (`285` Canadian corporate-family/rebrand pairs, `c=32`), `xgrammar` JSON Schema FSM guaranteed **`100.0%` schema validity (`285/285`)** vs `99.65%` unconstrained with only **`2.5%` throughput overhead** (`1,951.1 → 1,902.3 tok/s`, `+3.73ms` p50 TTFT, `+0.59ms/tok` p50 TPOT), extracting `250` corporate-family / rebrand / affiliation edges (`22/34` zero-shot gold-seed recall).

---

## Reproduce

```bash
# Re-generate all 4 charts from committed JSON results
python scripts/plot_benchmarks.py

# Run full GPU benchmark suite on a CUDA machine
bash scripts/run_all_benchmarks_runpod.sh
```
