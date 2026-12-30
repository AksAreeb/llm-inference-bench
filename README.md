# llm-inference-bench

Reproducible LLM inference, structured-decoding, and GPU kernel benchmark suite (benchmarked on NVIDIA RTX 4090, `1,008 GB/s` theoretical HBM peak) covering:

1. **Custom Fused Triton Kernels & `W_lm_head` Slicing** (`triton_kernels/`, `serving/bench_lm_head_slice.py`):
   - `fused_rmsnorm_residual`: fuses `x + residual` and `RMSNorm(x + residual) * weight` into one SRAM pass — up to **`5.94×`** faster than PyTorch eager (`0.150ms` vs `0.893ms` at `M=4096, N=4096`), hitting **`893 GB/s` (`88.6%` of RTX 4090 HBM peak)** and beating `torch.compile` across all 6 tested hidden dims (`2560, 4096, 8192`).
   - `W_lm_head` 2-column slice (`[151936, 2560] → [2, 2560]` before the final matmul on `Qwen3-Reranker-4B`): delivers **`+16.8%` end-to-end throughput** (`72.1 → 84.3 req/s` at `B=128`) and cuts peak GPU VRAM by **`11.01 GB` (`-54.2%`, `20.32 → 9.31 GB`)**.
2. **Apples-to-Apples vLLM vs. SGLang Prefix Caching & FP8 Quantization** (`serving/bench_vllm_vs_sglang.py`):
   - On `Qwen/Qwen3-Reranker-4B` (BF16, base, no LoRA) shared-prefix entity-resolution prompts (`212` pairs, `c=64`):
     - **vLLM APC OFF:** `133.9 req/s` (`TTFT p50=402.8ms`, `p95=560.1ms`)
     - **vLLM APC ON:** **`239.4 req/s`** (`+78.8%` from Automatic Prefix Caching; `TTFT p50=248.0ms`, `p95=357.3ms`)
     - **SGLang RadixAttention ON:** **`326.5 req/s`** (`+36.4%` over base vLLM APC, `5.02×` over SGLang no-cache `65.0 req/s`; `TTFT p95=307.0ms`)
   - **vLLM native FP8 + LoRA + APC vs. BF16 + LoRA + APC:** `-13.0%` `c=1` TTFT (`20.2 → 17.6ms`) and `+16.4%` `c=8` throughput (`165.2 → 192.2 req/s`) with **`0.0%` accuracy loss** on the sealed 212-pair human-gold test set.
3. **vLLM `xgrammar` FSM-Constrained JSON Decoding** (`serving/bench_xgrammar_entity_relations.py`):
   - On `Qwen/Qwen3-4B` (`285` Canadian corporate-family/rebrand pairs, `c=32`), `xgrammar` JSON Schema FSM guarantees **`100.0%` schema validity (`285/285`)** with only **`2.5%` throughput overhead** (`1,951.1 → 1,902.3 tok/s`, `+3.73ms` p50 TTFT, `+0.59ms/tok` p50 TPOT), extracting `250` corporate-family / rebrand / affiliation edges (`22/34` zero-shot gold-seed recall).

## Quick start (on a Linux CUDA GPU machine)

```bash
bash scripts/run_all_benchmarks_runpod.sh
```
