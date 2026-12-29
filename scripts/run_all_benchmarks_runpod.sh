#!/usr/bin/env bash
set -euo pipefail

# End-to-end RunPod GPU benchmark script:
#   1. Custom fused Triton kernels (RMSNorm+Residual & Binary Rerank Prob) vs PyTorch eager & torch.compile
#   2. vLLM serving: BF16 (Prefix Cache OFF vs ON) + LoRA + FP8 quantization (throughput, TTFT, accuracy)
#   3. SGLang serving: BF16 (RadixAttention Prefix Cache OFF vs ON)

WORKDIR="${WORKDIR:-/workspace/llm-inference-bench}"
PROMPTS="${PROMPTS:-$WORKDIR/data/public_er_benchmark_v2.json}"
LORA_DIR="${LORA_DIR:-/workspace/teacher_adapters/checkpoints/seed_13}"
MODEL="Qwen/Qwen3-Reranker-4B"
OUT="$WORKDIR/results"
mkdir -p "$OUT"

cd "$WORKDIR"
export PYTHONPATH="$WORKDIR"

echo "=== [1/5] Custom Fused Triton Kernels ==="
python3 -u kernels/benchmark_kernels.py --out-json "$OUT/triton_kernels.json"

wait_server() {
  local url="$1"
  for i in $(seq 1 120); do
    if curl -sf "$url/health" >/dev/null 2>&1 || curl -sf "$url/v1/models" >/dev/null 2>&1; then
      echo "Server ready at $url"
      return 0
    fi
    sleep 2
  done
  echo "Server failed to start at $url"
  return 1
}

echo "=== [2/5] vLLM BF16 + LoRA (Prefix Cache OFF) ==="
python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --dtype bfloat16 --max-model-len 1024 \
  --no-enable-prefix-caching --enable-lora --lora-modules "mace-er=$LORA_DIR" \
  --port 8000 > "$OUT/vllm_nocache.log" 2>&1 &
PID=$!
wait_server "http://127.0.0.1:8000"
python3 -u serving/bench_vllm_vs_sglang.py \
  --engine vllm --label "bf16_lora_nocache" --model "mace-er" \
  --prompts-file "$PROMPTS" --num-requests 212 --max-tokens 1 --concurrency 1 8 32 64 \
  --eval-accuracy --out-json "$OUT/vllm_bf16_lora_nocache.json"
kill "$PID" && wait "$PID" 2>/dev/null || true
sleep 5

echo "=== [3/5] vLLM BF16 + LoRA (Prefix Cache ON — APC) ==="
python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --dtype bfloat16 --max-model-len 1024 \
  --enable-prefix-caching --enable-lora --lora-modules "mace-er=$LORA_DIR" \
  --port 8000 > "$OUT/vllm_apc.log" 2>&1 &
PID=$!
wait_server "http://127.0.0.1:8000"
python3 -u serving/bench_vllm_vs_sglang.py \
  --engine vllm --label "bf16_lora_apc" --model "mace-er" \
  --prompts-file "$PROMPTS" --num-requests 212 --max-tokens 1 --concurrency 1 8 32 64 \
  --eval-accuracy --out-json "$OUT/vllm_bf16_lora_apc.json"
python3 -u serving/bench_vllm_vs_sglang.py \
  --engine vllm --label "bf16_gen32_apc" --model "$MODEL" \
  --prompts-file "$PROMPTS" --num-requests 128 --max-tokens 32 --concurrency 1 8 32 \
  --out-json "$OUT/vllm_bf16_gen32_apc.json"
kill "$PID" && wait "$PID" 2>/dev/null || true
sleep 5

echo "=== [4/5] vLLM FP8 Quantization + LoRA (Prefix Cache ON) ==="
python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --quantization fp8 --max-model-len 1024 \
  --enable-prefix-caching --enable-lora --lora-modules "mace-er=$LORA_DIR" \
  --port 8000 > "$OUT/vllm_fp8.log" 2>&1 &
PID=$!
if wait_server "http://127.0.0.1:8000"; then
  python3 -u serving/bench_vllm_vs_sglang.py \
    --engine vllm --label "fp8_lora_apc" --model "mace-er" \
    --prompts-file "$PROMPTS" --num-requests 212 --max-tokens 1 --concurrency 1 8 32 64 \
    --eval-accuracy --out-json "$OUT/vllm_fp8_lora_apc.json"
fi
kill "$PID" && wait "$PID" 2>/dev/null || true
sleep 5

echo "=== [5/5] SGLang BF16 (RadixAttention Prefix Cache ON vs OFF) ==="
python3 -m sglang.launch_server \
  --model-path "$MODEL" --dtype bfloat16 --context-length 1024 --port 8001 \
  --disable-radix-cache > "$OUT/sglang_nocache.log" 2>&1 &
PID=$!
if wait_server "http://127.0.0.1:8001"; then
  python3 -u serving/bench_vllm_vs_sglang.py \
    --engine sglang --label "bf16_noradix" --base-url "http://127.0.0.1:8001" --model "$MODEL" \
    --prompts-file "$PROMPTS" --num-requests 212 --max-tokens 1 --concurrency 1 8 32 64 \
    --out-json "$OUT/sglang_bf16_noradix.json"
fi
kill "$PID" && wait "$PID" 2>/dev/null || true
sleep 5

python3 -m sglang.launch_server \
  --model-path "$MODEL" --dtype bfloat16 --context-length 1024 --port 8001 \
  > "$OUT/sglang_radix.log" 2>&1 &
PID=$!
if wait_server "http://127.0.0.1:8001"; then
  python3 -u serving/bench_vllm_vs_sglang.py \
    --engine sglang --label "bf16_radix" --base-url "http://127.0.0.1:8001" --model "$MODEL" \
    --prompts-file "$PROMPTS" --num-requests 212 --max-tokens 1 --concurrency 1 8 32 64 \
    --out-json "$OUT/sglang_bf16_radix.json"
  python3 -u serving/bench_vllm_vs_sglang.py \
    --engine sglang --label "bf16_gen32_radix" --base-url "http://127.0.0.1:8001" --model "$MODEL" \
    --prompts-file "$PROMPTS" --num-requests 128 --max-tokens 32 --concurrency 1 8 32 \
    --out-json "$OUT/sglang_bf16_gen32_radix.json"
fi
kill "$PID" && wait "$PID" 2>/dev/null || true

echo "ALL_INFERENCE_BENCHMARKS_DONE"
