#!/usr/bin/env bash
# Start llama.cpp's OpenAI-compatible server on the GPU:
#   base Qwen3-1.7B (4-bit GGUF) + our CUAD LoRA adapter, switchable per request.
#
#   ./scripts/serve.sh                     # Q8_0 base + adapter (default)
#   QUANT=Q4_K_M ./scripts/serve.sh        # 4-bit base instead (faster load, lower F1)
#   MODEL=models/gguf/merged-Q4_K_M.gguf ADAPTER= ./scripts/serve.sh   # merged model, no adapter
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD=tools/llama.cpp/llama-b13559
CUDART=tools/llama.cpp/cudart-llama-b13559-bin-ubuntu-cuda-12.8-x64
export LD_LIBRARY_PATH="$PWD/$BUILD:$PWD/$CUDART:${LD_LIBRARY_PATH:-}"

QUANT=${QUANT:-Q8_0}   # Q8 + adapter kept F1 at 54.1% vs 54.6% unquantized; Q4 + adapter dropped to 47.8%
MODEL=${MODEL:-models/gguf/qwen3-1.7b-$QUANT.gguf}
ADAPTER=${ADAPTER-models/gguf/cuad-lora-bf16.gguf}
PORT=${PORT:-8080}

ARGS=(-m "$MODEL" --host 127.0.0.1 --port "$PORT"
      -ngl 99            # put every layer on the GPU
      -c 8192 -np 2      # 2 parallel requests x 4096 tokens each
      --jinja            # use the model's own chat template (needed for enable_thinking)
      --metrics)         # Prometheus metrics at /metrics
if [[ -n "$ADAPTER" ]]; then
  ARGS+=(--lora "$ADAPTER" --lora-init-without-apply)   # loaded, scale chosen per request
fi
exec "$BUILD/llama-server" "${ARGS[@]}"
