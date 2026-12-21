"""Step 4b: score the UNTRAINED Qwen3-1.7B on 200 validation flashcards.

Saves every raw answer (results/baseline_predictions.jsonl) and the final
numbers (results/baseline_metrics.json), so we can compare after training.
"""
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scoring import parse_answer, score_example, summarize

PROJECT = Path(__file__).resolve().parents[1]
VAL = PROJECT / "data/processed/sft_val.jsonl"
RESULTS = PROJECT / "results"

MODEL = "Qwen/Qwen3-1.7B"
N_EXAMPLES = 200        # a random sample of the 1,175 validation flashcards
BATCH_SIZE = 4          # flashcards answered at the same time (8 ran out of GPU memory)
MAX_NEW_TOKENS = 1024   # longest correct answer in val is ~1,075 tokens
SEED = 42

# ---------- 1. load model ----------
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"          # pad on the left so every answer starts right after its question
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")
model.eval()

# ---------- 2. pick the same 200 flashcards every time ----------
examples = [json.loads(line) for line in open(VAL)]
random.seed(SEED)
examples = random.sample(examples, N_EXAMPLES)

# ---------- 3. ask the model in batches, score each answer ----------
RESULTS.mkdir(exist_ok=True)
results, corrects = [], []
start = time.time()

with open(RESULTS / "baseline_predictions.jsonl", "w") as preds_file:
    for i in range(0, len(examples), BATCH_SIZE):
        batch = examples[i:i + BATCH_SIZE]
        prompts = [
            tok.apply_chat_template(ex["messages"][:2], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
            for ex in batch
        ]
        inputs = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        answers = tok.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        for ex, raw_answer in zip(batch, answers):
            correct = json.loads(ex["messages"][2]["content"])
            predicted = parse_answer(raw_answer)
            excerpt = ex["messages"][1]["content"].split("Excerpt:\n", 1)[1]
            results.append(score_example(correct, predicted, excerpt))
            corrects.append(correct)
            preds_file.write(json.dumps({
                "contract": ex["contract"], "chunk_id": ex["chunk_id"],
                "correct": correct, "raw_answer": raw_answer,
            }, ensure_ascii=False) + "\n")

        done = min(i + BATCH_SIZE, len(examples))
        print(f"{done:3d}/{len(examples)} done | {time.time() - start:4.0f}s | "
              f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

# ---------- 4. final numbers ----------
m = summarize(results, corrects)
m["model"] = MODEL
m["seconds_per_example"] = (time.time() - start) / len(examples)
(RESULTS / "baseline_metrics.json").write_text(json.dumps(m, indent=2))

print(f"\n===== BASELINE: untrained {MODEL} on {m['examples']} val flashcards =====")
print(f"Valid JSON           : {m['json_valid']:.1%}")
print(f"Precision            : {m['precision']:.1%}   ({m['tp']} right out of {m['tp'] + m['fp']} reported)")
print(f"Recall               : {m['recall']:.1%}   ({m['tp']} found out of {m['tp'] + m['fn']} real clauses)")
print(f"F1                   : {m['f1']:.1%}")
print(f"Empty pieces correct : {m['empty_correct']:.1%}   (answered nothing when there was nothing)")
print(f"Copied word for word : {m['grounded']:.1%}   (of all passages it reported)")
print(f"Speed                : {m['seconds_per_example']:.1f} s per flashcard")