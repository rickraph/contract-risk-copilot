"""Step 2: look at CUAD before converting anything.

CUAD_v1.json is SQuAD-format: one entry per contract, holding the full text
("context") and 41 questions, one per clause category. Each question has
zero or more answer spans (exact character offsets into the text).
"""
import json
import statistics
from collections import Counter
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data/raw/cuad/CUAD_v1/CUAD_v1.json"


def category_of(qa_id: str) -> str:
    # ids look like "<ContractTitle>__<Category>"
    return qa_id.rsplit("__", 1)[1]


data = json.loads(RAW.read_text())["data"]
print(f"Contracts: {len(data)}")

lengths, present, spans_per_cat = [], Counter(), Counter()
span_lens = []
for doc in data:
    para = doc["paragraphs"][0]  # one paragraph = whole contract
    lengths.append(len(para["context"]))
    for qa in para["qas"]:
        cat = category_of(qa["id"])
        if qa["answers"]:
            present[cat] += 1
            spans_per_cat[cat] += len(qa["answers"])
            span_lens += [len(a["text"]) for a in qa["answers"]]

cats = sorted({category_of(q["id"]) for q in data[0]["paragraphs"][0]["qas"]})
print(f"Categories per contract: {len(cats)}")
print(f"Total labelled spans: {sum(spans_per_cat.values())}")

print("\nContract length (characters):")
print(f"  median {statistics.median(lengths):,.0f}  min {min(lengths):,}  max {max(lengths):,}")
print(f"  ~median tokens {statistics.median(lengths) / 4:,.0f}  (rule of thumb: 4 chars ~ 1 token)")
print(f"Answer span length: median {statistics.median(span_lens):.0f} chars, max {max(span_lens):,}")

print("\nHow many contracts contain each clause (of 510):")
for cat, n in present.most_common():
    print(f"  {n:4d}  {100 * n / len(data):5.1f}%  {cat}")
missing = [c for c in cats if c not in present]
if missing:
    print("  never present:", missing)

# One concrete example: a risk clause we care about
doc = next(d for d in data if any(
    category_of(q["id"]) == "Uncapped Liability" and q["answers"] for q in d["paragraphs"][0]["qas"]))
qa = next(q for q in doc["paragraphs"][0]["qas"] if category_of(q["id"]) == "Uncapped Liability")
print("\n--- Example ---")
print("Contract:", doc["title"])
print("Question:", qa["question"][:200])
a = qa["answers"][0]
print(f"Answer (char {a['answer_start']}):", a["text"][:400])
ctx = doc["paragraphs"][0]["context"]
print("Offset check:", ctx[a["answer_start"]:a["answer_start"] + len(a["text"])] == a["text"])
