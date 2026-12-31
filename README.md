# llm-inference-bench

GPU kernel and LLM serving benchmarks I ran on a single RTX 4090 (24 GB, 1,008 GB/s HBM) while working on a 4B Qwen3 entity-resolution reranker and testing how vLLM, SGLang, and Triton behave under different loads.

All raw JSON outputs are in `results/`, `results_a3/`, and `results_ml/`.

## Triton kernels (`triton_kernels/`)

### Fused RMSNorm + residual (`fused_rmsnorm_residual.py`)
Combines `x + residual` and `RMSNorm(x + residual) * weight` into one pass so the intermediate tensor stays in SRAM instead of going back to HBM. Across 6 hidden sizes (`2560`, `4096`, `8192` in bf16), it hit up to 893 GB/s (88.6% of the 4090's theoretical HBM peak), up to 5.94x faster than PyTorch eager (`0.150 ms` vs `0.893 ms` at `4096x4096`), and slightly ahead of `torch.compile` on every shape tested.

![Fused Triton RMSNorm+Residual HBM Bandwidth](charts/01_triton_hbm_roofline.png)

### Fused INT8 decode GEMV (`fused_int8_gemv.py`)
For single-token decode (`M=1`), linear layers are memory-bandwidth bound (~2 FLOPs/byte), so storing weights as per-channel INT8 cuts weight reads in half compared to bf16. Naive PyTorch dequantization writes a bf16 copy back to HBM before the matmul and ends up slower than bf16. Fusing the INT8 load and fp32 dequantize in registers beat cuBLAS bf16 at `M=1` on the larger MLP layers:

- Qwen3-4B MLP (`9728x2560`, `M=1`): `0.0525 ms` vs `0.0773 ms` cuBLAS bf16 (1.47x) and `0.2376 ms` naive W8A16 (4.53x)
- Llama-8B MLP (`14336x4096`, `M=1`): `0.0995 ms` (591 GB/s) vs `0.1455 ms` cuBLAS bf16 (1.46x) and `0.5770 ms` naive W8A16 (5.80x)
- Llama-8B Attn (`4096x4096`, `M=1`): `0.0461 ms` vs `0.0574 ms` cuBLAS bf16 (1.25x)

At `M=4` and `M=8`, cuBLAS bf16 pulled ahead (`0.74x` and `0.40x`) because my kernel uses scalar fp32 accumulation while cuBLAS pads small batches onto Tensor Cores.

![Fused Triton W8A16 Decode GEMV](charts/05_triton_w8a16_decode_gemv.png)

## Slicing `W_lm_head` for binary reranking (`serving/bench_lm_head_slice.py`)

A yes/no reranker only needs 2 logits out of Qwen3's 151,936-token vocabulary. Slicing `W_lm_head` from `[151936, 2560]` down to `[2, 2560]` before the final matmul avoided allocating the full logits tensor: at `B=128`, peak VRAM dropped from `20.32 GB` to `9.31 GB` (-11.01 GB / -54.2%) and end-to-end throughput went from `72.1` to `84.3 req/s` (+16.8%).

![W_lm_head 2-Column Slice VRAM & Throughput](charts/02_lm_head_vram_and_throughput.png)

## Prefix caching and FP8: vLLM vs SGLang (`serving/bench_vllm_vs_sglang.py`)

Tested on 212 shared-prefix reranking prompts with base `Qwen/Qwen3-Reranker-4B` (bf16, no LoRA) at concurrency 1 to 64. At `c=64`:

| Setup | Throughput | TTFT p50 | TTFT p95 |
|---|---:|---:|---:|
| vLLM (prefix cache off) | 133.9 req/s | 402.8 ms | 560.1 ms |
| vLLM (APC on) | 239.4 req/s | 248.0 ms | 357.3 ms |
| SGLang (RadixAttention off) | 65.0 req/s | 1,622.6 ms | 2,284.0 ms |
| SGLang (RadixAttention on) | 326.5 req/s | 178.9 ms | 307.0 ms |

Also compared vLLM `FP8 + LoRA + APC` against `BF16 + LoRA + APC`: FP8 cut `c=1` TTFT by 13.0% (`20.2 ms` to `17.6 ms`) and raised `c=8` throughput by 16.4% (`165.2` to `192.2 req/s`), with identical predictions on the 212-pair test set.

![vLLM APC vs SGLang RadixAttention](charts/03_vllm_vs_sglang_prefix_caching.png)

## Multi-LoRA and KV-cache contention (`serving/bench_multilora_kv_contention.py`)

Two multi-tenant tests on `Qwen/Qwen3-4B` in vLLM at `c=32`, scraping `/metrics` for live prefix-cache hit counts:

1. **Active rank-16 LoRAs (`K = 1, 4, 8, 16`)**: throughput held around `48.5 req/s` through `K=8`, then dropped to `42.7 req/s` (-11.8%) at `K=16`, with decode TPOT rising from `13.65 ms` to `17.92 ms` (+31.3%) and p95 TTFT from `294.8 ms` to `419.5 ms`.
2. **Distinct ~900-token tenant prefixes (`T = 1, 4, 16, 64`, `--gpu-memory-utilization 0.50`)**: `T=1` and `T=4` stayed above 92% cache hit rate (`46.4` and `43.6 req/s`, p50 TTFT ~180 ms). Once active prefixes outgrew the KV cache at `T=16`, cache hits fell to 4.8% (0.24% at `T=64`), throughput dropped to `9.0 req/s` (5.15x slower), p50 TTFT jumped to `2,211 ms` (12.2x), and decode TPOT rose from `16.2 ms` to `40.3 ms`.

![Multi-LoRA Scaling & KV-Cache Eviction Cliff](charts/04_multilora_and_kv_eviction_cliff.png)

## Structured JSON decoding (`serving/bench_xgrammar_entity_relations.py`)

Compared unconstrained JSON prompting vs vLLM's `xgrammar` JSON Schema FSM on 285 organization-pair classification prompts (`Qwen/Qwen3-4B`, `c=32`). `xgrammar` brought schema validity from 99.65% (1 parse error) to 100% (`285/285`) at a 2.5% throughput cost (`1,951` vs `1,902 tok/s`, +3.7 ms p50 TTFT, +0.59 ms/tok TPOT).

## Running locally

```bash
# Regenerate charts from the saved JSON files
python scripts/plot_benchmarks.py

# Run the GPU suite on a Linux CUDA box
bash scripts/run_all_benchmarks_runpod.sh
```
