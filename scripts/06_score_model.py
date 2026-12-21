"""Step 6: score a model on the same flashcards and scoring rules as the baseline.

Two backends:
  --backend hf      : Hugging Face base model + optional LoRA adapter, on this GPU
  --backend server  : any OpenAI-compatible server (e.g. llama.cpp llama-server)

Examples:
  python scripts/06_score_model.py --name finetuned --adapter models/qwen3-1.7b-cuad-lora
  python scripts/06_score_model.py --name gguf-q4 --backend server --url http://127.0.0.1:8080/v1
  python scripts/06_score_model.py --name finetuned-test --split test --n 0 --adapter ...   (n=0: all)
"""
import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

from scoring import parse_answer, score_example, summarize

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
SEED = 42

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True, help="label for the result files")
parser.add_argument("--backend", choices=["hf", "server"], default="hf")
parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
parser.add_argument("--adapter", default=None, help="path to a LoRA adapter (hf backend)")
parser.add_argument("--url", default="http://127.0.0.1:8080/v1", help="server backend base URL")
parser.add_argument("--adapter-scale", type=float, default=1.0,
                    help="server backend: LoRA scale per request (1 = fine-tuned, 0 = base)")
parser.add_argument("--split", choices=["val", "test"], default="val")
parser.add_argument("--n", type=int, default=200, help="number of flashcards; 0 = all")
parser.add_argument("--batch-size", type=int, default=4)
parser.add_argument("--max-new-tokens", type=int, default=1024)
args = parser.parse_args()

# ---------- pick flashcards: identical to the baseline when split=val, n=200 ----------
examples = [json.loads(line) for line in open(PROJECT / f"data/processed/sft_{args.split}.jsonl")]
if args.n:
    random.seed(SEED)
    examples = random.sample(examples, args.n)


# ---------- backends: both return a list of raw answer strings ----------
if args.backend == "hf":
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model = model.to("cuda").eval()

    def answer_batch(batch):
        prompts = [tok.apply_chat_template(ex["messages"][:2], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
                   for ex in batch]
        inputs = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        return tok.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

else:
    def ask_server(ex):
        body = {
            "messages": ex["messages"][:2],
            "temperature": 0,
            "max_tokens": args.max_new_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "lora": [{"id": 0, "scale": args.adapter_scale}],
        }
        req = urllib.request.Request(f"{args.url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read())["choices"][0]["message"]["content"]

    def answer_batch(batch):
        return [ask_server(ex) for ex in batch]


# ---------- run + score ----------
RESULTS.mkdir(exist_ok=True)
results, corrects = [], []
start = time.time()
with open(RESULTS / f"{args.name}_predictions.jsonl", "w") as preds_file:
    for i in range(0, len(examples), args.batch_size):
        batch = examples[i:i + args.batch_size]
        for ex, raw in zip(batch, answer_batch(batch)):
            correct = json.loads(ex["messages"][2]["content"])
            excerpt = ex["messages"][1]["content"].split("Excerpt:\n", 1)[1]
            results.append(score_example(correct, parse_answer(raw), excerpt))
            corrects.append(correct)
            preds_file.write(json.dumps({"contract": ex["contract"], "chunk_id": ex["chunk_id"],
                                         "correct": correct, "raw_answer": raw},
                                        ensure_ascii=False) + "\n")
        done = min(i + args.batch_size, len(examples))
        if done % 20 == 0 or done == len(examples):
            print(f"{done:4d}/{len(examples)} | {time.time() - start:5.0f}s", flush=True)

m = summarize(results, corrects)
m.update({"name": args.name, "backend": args.backend, "model": args.model, "adapter": args.adapter,
          "split": args.split, "seconds_per_example": (time.time() - start) / len(examples)})
(RESULTS / f"{args.name}_metrics.json").write_text(json.dumps(m, indent=2))

print(f"\n===== {args.name}: {m['examples']} {args.split} flashcards =====")
print(f"Valid JSON           : {m['json_valid']:.1%}")
print(f"Precision            : {m['precision']:.1%}   ({m['tp']} right of {m['tp'] + m['fp']} reported)")
print(f"Recall               : {m['recall']:.1%}   ({m['tp']} found of {m['tp'] + m['fn']} real)")
print(f"F1                   : {m['f1']:.1%}")
print(f"Empty pieces correct : {m['empty_correct']:.1%}")
grounded = m["grounded"]
print(f"Copied word for word : {grounded:.1%}" if grounded is not None else "Copied word for word : n/a")
print(f"Speed                : {m['seconds_per_example']:.2f} s per flashcard")
