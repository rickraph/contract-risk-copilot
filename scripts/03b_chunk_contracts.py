"""Step 3b: cut each contract into overlapping chunks and attach its clause labels.

Our model can only read ~1-2K tokens at once, but contracts are ~8K tokens.
So we cut them into ~3,000-character pieces with a 500-character overlap,
and for each piece we record which lawyer-highlighted clauses fall fully inside it.
"""
import json
import statistics
from collections import Counter
from pathlib import Path

# ---------- settings ----------
PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data/raw/cuad/CUAD_v1/CUAD_v1.json"
SPLITS = PROJECT / "data/splits.json"
OUT_DIR = PROJECT / "data/processed"

CHUNK_CHARS = 3000    # max size of one piece (~750 tokens)
OVERLAP_CHARS = 500   # how much each piece repeats from the previous one
MIN_CUT = 0.7         # never cut before 70% of the piece (keeps pieces from getting tiny)


def category_of(qa_id: str) -> str:
    """'ContractTitle__Governing Law' -> 'Governing Law'"""
    return qa_id.rsplit("__", 1)[1]


def find_cut(text: str, lo: int, hi: int) -> int:
    """Best place to end a chunk somewhere between lo and hi.

    Prefer right after a line break, then right after a full stop,
    and only if neither exists, cut exactly at hi.
    """
    i = text.rfind("\n", lo, hi)      # last line break in the window
    if i != -1:
        return i + 1
    i = text.rfind(". ", lo, hi)      # last sentence end in the window
    if i != -1:
        return i + 2
    return hi


def chunk_bounds(text: str) -> list[tuple[int, int]]:
    """Return a list of (start, end) character positions, one per chunk."""
    bounds = []
    start = 0
    n = len(text)
    while True:
        end = min(start + CHUNK_CHARS, n)
        if end < n:  # not the last chunk: look for a nice cutting point
            end = find_cut(text, start + int(CHUNK_CHARS * MIN_CUT), end)
        bounds.append((start, end))
        if end >= n:
            break
        start = end - OVERLAP_CHARS   # step back to create the overlap
    return bounds


# ---------- 1. load contracts and our split ----------
data = json.loads(RAW.read_text())["data"]
splits = json.loads(SPLITS.read_text())
split_of = {title: name for name, titles in splits.items() for title in titles}

# ---------- 2. open one output file per group ----------
OUT_DIR.mkdir(parents=True, exist_ok=True)
files = {name: open(OUT_DIR / f"chunks_{name}.jsonl", "w") for name in splits}

stats = {name: Counter() for name in splits}
lost_by_category = Counter()
chunk_lengths = []

# ---------- 3. process every contract ----------
for doc in data:
    title = doc["title"]
    para = doc["paragraphs"][0]
    text = para["context"]
    split = split_of[title]

    # all highlighted clauses in this contract, as (category, start, end)
    spans = set()
    for qa in para["qas"]:
        cat = category_of(qa["id"])
        for ans in qa["answers"]:
            s = ans["answer_start"]
            spans.add((cat, s, s + len(ans["text"])))

    placed = set()   # clauses that fit fully inside at least one chunk
    for chunk_id, (cs, ce) in enumerate(chunk_bounds(text)):
        inside = []
        for cat, s, e in sorted(spans, key=lambda sp: sp[1]):
            if cs <= s and e <= ce:          # clause fully inside this chunk
                inside.append({
                    "category": cat,
                    "start": s - cs,          # position relative to the chunk
                    "end": e - cs,
                    "text": text[s:e],
                })
                placed.add((cat, s, e))

        record = {
            "contract": title,
            "chunk_id": chunk_id,
            "char_start": cs,                 # position in the full contract
            "char_end": ce,
            "text": text[cs:ce],
            "spans": inside,                  # empty list = "nothing here"
        }
        files[split].write(json.dumps(record) + "\n")

        st = stats[split]
        st["chunks"] += 1
        st["chunks_with_clause"] += bool(inside)
        chunk_lengths.append(ce - cs)

    lost = spans - placed
    stats[split]["clauses_total"] += len(spans)
    stats[split]["clauses_lost"] += len(lost)
    for cat, _, _ in lost:
        lost_by_category[cat] += 1

for f in files.values():
    f.close()

# ---------- 4. report ----------
print(f"Chunk size {CHUNK_CHARS} chars, overlap {OVERLAP_CHARS} chars")
print(f"Chunk length: median {statistics.median(chunk_lengths):.0f}, "
      f"min {min(chunk_lengths)}, max {max(chunk_lengths)}\n")
for name, st in stats.items():
    pct_with = 100 * st["chunks_with_clause"] / st["chunks"]
    pct_lost = 100 * st["clauses_lost"] / st["clauses_total"]
    print(f"{name:5s}: {st['chunks']:5d} chunks | {pct_with:4.1f}% contain a clause | "
          f"lost {st['clauses_lost']}/{st['clauses_total']} clauses ({pct_lost:.1f}%)")
print("\nMost-lost categories:", lost_by_category.most_common(5))
print(f"\nWrote files to {OUT_DIR.relative_to(PROJECT)}/")
