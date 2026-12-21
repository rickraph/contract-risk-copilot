#!/usr/bin/env bash
# Step 7: turn the trained LoRA adapter into llama.cpp files.
#   1. base model -> GGUF (bf16) -> 4-bit and 8-bit         (skipped if already done)
#   2. LoRA adapter -> GGUF adapter (loaded on top of the base at serve time)
#   3. base + adapter merged -> one standalone GGUF, 4-bit   (for publishing / comparison)
set -euo pipefail
cd "$(dirname "$0")/.."

ADAPTER_DIR=${ADAPTER_DIR:-models/qwen3-1.7b-cuad-lora}
OUT=models/gguf
BUILD=tools/llama.cpp/llama-b13559
CUDART=tools/llama.cpp/cudart-llama-b13559-bin-ubuntu-cuda-12.8-x64
export LD_LIBRARY_PATH="$PWD/$BUILD:$PWD/$CUDART:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/tools/llama.cpp-src/gguf-py"
PY=.venv/bin/python
BASE=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-1.7B'))")
mkdir -p "$OUT"

if [[ ! -f $OUT/qwen3-1.7b-Q4_K_M.gguf ]]; then
  $PY tools/llama.cpp-src/convert_hf_to_gguf.py "$BASE" --outtype bf16 --outfile $OUT/qwen3-1.7b-bf16.gguf
  for q in Q4_K_M Q8_0; do $BUILD/llama-quantize $OUT/qwen3-1.7b-bf16.gguf $OUT/qwen3-1.7b-$q.gguf $q; done
fi

$PY tools/llama.cpp-src/convert_lora_to_gguf.py "$ADAPTER_DIR" --base "$BASE" \
    --outtype bf16 --outfile $OUT/cuad-lora-bf16.gguf

$PY - "$ADAPTER_DIR" <<'PYEOF'
import sys, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
adapter = sys.argv[1]
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
model.save_pretrained("models/merged-hf")
AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B").save_pretrained("models/merged-hf")
PYEOF
$PY tools/llama.cpp-src/convert_hf_to_gguf.py models/merged-hf --outtype bf16 --outfile $OUT/merged-bf16.gguf
$BUILD/llama-quantize $OUT/merged-bf16.gguf $OUT/merged-Q4_K_M.gguf Q4_K_M
rm -f $OUT/merged-bf16.gguf
ls -lh $OUT
