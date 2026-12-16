"""Step 3a: split the 510 CUAD contracts into train / validation / test.

We split by CONTRACT, so no contract appears in more than one split.
That prevents data leakage (test pieces looking familiar to the model).
"""
import json
import random
from collections import Counter
from pathlib import Path

# ---------- settings ----------
PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data/raw/cuad/CUAD_v1/CUAD_v1.json"
OUT = PROJECT / "data/splits.json"

SEED = 42                       # makes the shuffle repeatable
TRAIN_FRAC, VAL_FRAC = 0.8, 0.1  # test gets whatever is left (0.1)


def category_of(qa_id: str) -> str:
    """Question ids look like 'ContractTitle__Governing Law'. Return the part after '__'."""
    return qa_id.rsplit("__", 1)[1]


# ---------- 1. load contract names ----------
data = json.loads(RAW.read_text())["data"]
titles = sorted(doc["title"] for doc in data)

# ---------- 2. shuffle (repeatably) ----------
random.seed(SEED)
random.shuffle(titles)

# ---------- 3. cut into three groups ----------
n = len(titles)
n_train = int(n * TRAIN_FRAC)
n_val = int(n * VAL_FRAC)

splits = {
    "train": sorted(titles[:n_train]),
    "val": sorted(titles[n_train:n_train + n_val]),
    "test": sorted(titles[n_train + n_val:]),
}

# ---------- 4. safety checks ----------
everything = splits["train"] + splits["val"] + splits["test"]
assert len(everything) == n, "some contract went missing"
assert len(set(everything)) == n, "a contract appears in two splits!"

# ---------- 5. save ----------
OUT.write_text(json.dumps(splits, indent=2))
print(f"Saved {OUT.relative_to(PROJECT)}")
for name, group in splits.items():
    print(f"  {name:5s}: {len(group)} contracts")

# ---------- 6. which clause types landed where? ----------
clauses_in = {}   # contract title -> set of clause types it contains
for doc in data:
    qas = doc["paragraphs"][0]["qas"]
    clauses_in[doc["title"]] = {category_of(q["id"]) for q in qas if q["answers"]}

counts = {name: Counter() for name in splits}
for name, group in splits.items():
    for title in group:
        counts[name].update(clauses_in[title])

all_cats = sorted(set().union(*clauses_in.values()))
print(f"\n{'clause type':38s} train  val  test")
for cat in sorted(all_cats, key=lambda c: counts["train"][c]):
    tr, va, te = counts["train"][cat], counts["val"][cat], counts["test"][cat]
    warn = "  <-- few test examples" if te < 3 else ""
    print(f"{cat:38s} {tr:5d} {va:4d} {te:5d}{warn}")