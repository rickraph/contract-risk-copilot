"""Step 4a: run the UNTRAINED Qwen3-1.7B on a few validation flashcards
and compare its answers with the correct ones."""
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT = Path(__file__).resolve().parents[1]
VAL = PROJECT / "data/processed/sft_val.jsonl"
MODEL = "Qwen/Qwen3-1.7B"
MAX_NEW_TOKENS = 512          # longest answer we allow the model to write

# ---------- 1. load tokenizer + model onto the GPU ----------
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")
model.eval()
print(f"Model on GPU, using {torch.cuda.memory_allocated() / 1e9:.2f} GB of VRAM\n")

# ---------- 2. pick 3 flashcards with clauses + 2 empty ones ----------
examples = [json.loads(line) for line in open(VAL)]
with_clause = [e for e in examples if e["messages"][2]["content"] != "{}"][:3]
empty = [e for e in examples if e["messages"][2]["content"] == "{}"][:2]

# ---------- 3. ask the model, compare with the correct answer ----------
for ex in with_clause + empty:
    question = ex["messages"][:2]               # system + user only (answer hidden)
    correct = ex["messages"][2]["content"]

    prompt = tok.apply_chat_template(question, tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    inputs = tok(prompt, return_tensors="pt").to("cuda")

    start = time.time()
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    seconds = time.time() - start

    new_tokens = output[0][inputs["input_ids"].shape[1]:]   # only the answer part
    answer = tok.decode(new_tokens, skip_special_tokens=True)

    print("=" * 70)
    print(f"Contract: {ex['contract'][:60]}  (chunk {ex['chunk_id']})")
    print(f"CORRECT : {correct[:300]}")
    print(f"MODEL   : {' '.join(answer.split())[:300]}")
    print(f"          {len(new_tokens)} tokens in {seconds:.1f}s "
          f"({len(new_tokens) / seconds:.0f} tokens/sec)")

print(f"\nPeak VRAM used: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")