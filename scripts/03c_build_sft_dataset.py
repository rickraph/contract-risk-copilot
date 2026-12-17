"""Step 3c: turn each chunk into a chat-format training example (a "flashcard").

system    -> the model's job
user      -> instruction + list of 41 clause types + the contract excerpt
assistant -> the correct answer as JSON, e.g. {"Governing Law": ["..."]} or {}

We also count the exact number of tokens per example with the Qwen3 tokenizer,
to check that examples fit in the 2,048-token window we'll train with.
"""
import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer

# ---------- settings ----------
PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data/raw/cuad/CUAD_v1/CUAD_v1.json"
PROCESSED = PROJECT / "data/processed"

TOKENIZER = "Qwen/Qwen3-4B"   # Qwen3-1.7B uses the same tokenizer
MAX_TOKENS = 2048             # the training window we plan to use

# the 41 clause types, in CUAD's own order (taken from the first contract)
raw = json.loads(RAW.read_text())["data"]
CATEGORIES = [q["id"].rsplit("__", 1)[1] for q in raw[0]["paragraphs"][0]["qas"]]

SYSTEM = "You are a contract analyst. You extract clauses from commercial contracts exactly as written."

INSTRUCTION = (
    "Below is an excerpt from a commercial contract. "
    "Find every passage that belongs to one of these clause types:\n"
    + "\n".join(f"- {c}" for c in CATEGORIES)
    + "\n\nRules:\n"
    "- Copy each passage word for word from the excerpt. Do not paraphrase.\n"
    "- Answer with a JSON object mapping clause type to a list of passages.\n"
    "- Leave out clause types that are not present. If none are present, answer {}.\n\n"
    "Excerpt:\n"
)


def build_answer(spans: list[dict]) -> str:
    """Group the chunk's clauses by category and return them as a JSON string."""
    answer = {}
    for sp in spans:
        answer.setdefault(sp["category"], []).append(sp["text"])
    return json.dumps(answer, ensure_ascii=False)


# ---------- load the tokenizer (downloads a few MB the first time) ----------
tok = AutoTokenizer.from_pretrained(TOKENIZER)

# ---------- build one output file per group ----------
for split in ["train", "val", "test"]:
    token_counts = []
    in_path = PROCESSED / f"chunks_{split}.jsonl"
    out_path = PROCESSED / f"sft_{split}.jsonl"

    with open(in_path) as fin, open(out_path, "w") as fout:
        for line in fin:
            chunk = json.loads(line)

            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": INSTRUCTION + chunk["text"]},
                {"role": "assistant", "content": build_answer(chunk["spans"])},
            ]

            # exact token count, using the model's own chat format
            text = tok.apply_chat_template(messages, tokenize=False, enable_thinking=False)
            n_tokens = len(tok(text)["input_ids"])
            token_counts.append(n_tokens)

            record = {
                "contract": chunk["contract"],
                "chunk_id": chunk["chunk_id"],
                "char_start": chunk["char_start"],
                "char_end": chunk["char_end"],
                "messages": messages,
                "n_tokens": n_tokens,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    token_counts.sort()
    n = len(token_counts)
    too_long = sum(t > MAX_TOKENS for t in token_counts)
    print(f"{split:5s}: {n:5d} examples | tokens median {statistics.median(token_counts):.0f}, "
          f"95th pct {token_counts[int(0.95 * n)]}, max {token_counts[-1]} | "
          f"over {MAX_TOKENS}: {too_long}")

print(f"\nInstruction alone is ~{len(tok(SYSTEM + INSTRUCTION)['input_ids'])} tokens")
print(f"Wrote sft_*.jsonl to {PROCESSED.relative_to(PROJECT)}/")
