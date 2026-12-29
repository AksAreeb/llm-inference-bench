# llm-inference-bench

Reproducible LLM inference and GPU kernel benchmark suite covering:
1. **Custom Fused Triton Kernels** (`kernels/`):
   - `fused_rmsnorm_residual`: fuses `x + residual` and `RMSNorm(x + residual) * weight` into a single HBM pass (eliminating intermediate tensor reads/writes).
   - `fused_yes_no_rerank_prob`: computes exact 2-class reranker probability `softmax([logit_no, logit_yes])` in SRAM without materializing a full `151,936`-vocab softmax tensor in HBM.
   - Benchmarked against PyTorch eager and `torch.compile` for latency (`ms`) and achieved HBM memory bandwidth (`GB/s` and `% of peak`).
2. **vLLM vs. SGLang vs. PyTorch Serving Benchmark** (`serving/`):
   - Measures **TTFT** (p50/p95), **TPOT/ITL** (p50/p95), **throughput (req/s & tok/s)**, and **peak VRAM (GB)** across concurrency levels (`1, 8, 32, 64`).
   - Ablates **Prefix Caching** (vLLM Automatic Prefix Caching vs. SGLang RadixAttention) on shared-prefix entity-resolution prompts.
   - Evaluates **BF16 vs. FP8 quantization** and **LoRA serving (`--enable-lora`)** with accuracy verification on a sealed 212-pair human-gold entity-resolution benchmark.

## Quick start (on a Linux CUDA GPU machine)

```bash
bash scripts/run_all_benchmarks_runpod.sh
```
