"""Clause extraction: chunk the contract, ask the fine-tuned model about each chunk,
then locate every returned passage in the original text to get its page number.

With self_correct=True (the default) three repairs run on the model's output:
  1. a chunk whose answer is not valid JSON is asked again (up to 2 more times, sampled
     at a low temperature so the retry can differ);
  2. a "clause" that is only a heading or section number is dropped (checks.is_heading);
  3. a quote that is not word for word in the contract is snapped to the real text when
     it is at least 85% similar (checks.snap_to_source); otherwise it stays "unverified".
"""
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from .checks import PLAIN, is_heading, snap_to_source
from .chunking import chunk_bounds
from .pdf import Document
from .prompts import CATEGORIES, extraction_messages
from .scoring import parse_answer


@dataclass
class Clause:
    category: str
    text: str
    page: int | None          # None if the passage could not be found in the contract
    char_start: int | None
    verified: bool            # True = copied word for word from the contract

    def to_dict(self):
        return asdict(self)


def locate(passage: str, doc_text: str, chunk_start: int, chunk_end: int) -> int | None:
    """Find a passage inside its chunk. Exact match first; then ignoring differences in
    whitespace and in curly vs straight quotes/dashes."""
    i = doc_text.find(passage, chunk_start, chunk_end)
    if i != -1:
        return i
    words = passage.translate(PLAIN).split()
    if not words:
        return None
    pattern = r"\s+".join(re.escape(w) for w in words)
    m = re.search(pattern, doc_text[chunk_start:chunk_end].translate(PLAIN))
    return chunk_start + m.start() if m else None


JSON_RETRIES = 2
RETRY_TEMPERATURE = 0.4


def extract_clauses(doc: Document, llm, workers: int = 2,
                    self_correct: bool = True) -> tuple[list[Clause], dict]:
    bounds = chunk_bounds(doc.text)

    def ask(bound):
        start, end = bound
        messages = extraction_messages(doc.text[start:end])
        parsed, retries = parse_answer(llm.chat(messages, adapter_scale=1.0)), 0
        while parsed is None and self_correct and retries < JSON_RETRIES:
            retries += 1
            parsed = parse_answer(llm.chat(messages, adapter_scale=1.0, temperature=RETRY_TEMPERATURE))
        return bound, parsed, retries

    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(ask, bounds))

    clauses, seen = [], set()
    stats = {"chunks": len(bounds), "invalid_json_chunks": 0, "json_retries": 0,
             "repaired_json_chunks": 0, "dropped_headings": 0, "snapped_quotes": 0}
    for (start, end), parsed, retries in answers:
        stats["json_retries"] += retries
        if parsed is None:
            stats["invalid_json_chunks"] += 1
            continue
        stats["repaired_json_chunks"] += retries > 0
        for category, passages in parsed.items():
            if category not in CATEGORIES:
                continue
            for passage in passages:
                if self_correct and is_heading(category, passage):
                    stats["dropped_headings"] += 1
                    continue
                pos = locate(passage, doc.text, start, end)
                if pos is None and self_correct:
                    span = snap_to_source(passage, doc.text, start, end)
                    if span:
                        passage, pos = doc.text[span[0]:span[1]], span[0]
                        stats["snapped_quotes"] += 1
                key = (category, " ".join(passage.translate(PLAIN).split()).lower())
                if key in seen:                    # same clause found again in an overlap
                    continue
                seen.add(key)
                clauses.append(Clause(category, passage,
                                      page=doc.page_of(pos) if pos is not None else None,
                                      char_start=pos, verified=pos is not None))
    clauses.sort(key=lambda c: (c.char_start is None, c.char_start or 0))
    stats["clauses"] = len(clauses)
    stats["unverified"] = sum(not c.verified for c in clauses)
    return clauses, stats
