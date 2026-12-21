"""Clause extraction: chunk the contract, ask the fine-tuned model about each chunk,
then locate every returned passage in the original text to get its page number."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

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


def _normalize(s: str) -> str:
    return " ".join(s.split())


def locate(passage: str, doc_text: str, chunk_start: int, chunk_end: int) -> int | None:
    """Find a passage inside its chunk. Exact match first, then whitespace-insensitive."""
    i = doc_text.find(passage, chunk_start, chunk_end)
    if i != -1:
        return i
    chunk = doc_text[chunk_start:chunk_end]
    flat_chunk, flat_passage = _normalize(chunk), _normalize(passage)
    j = flat_chunk.find(flat_passage)
    if j == -1:
        return None
    # map position in the flattened chunk back to the original chunk (approximate: first word)
    first_word = flat_passage.split(" ", 1)[0]
    k = chunk.find(first_word)
    return chunk_start + k if k != -1 else chunk_start


def extract_clauses(doc: Document, llm, workers: int = 2) -> tuple[list[Clause], dict]:
    bounds = chunk_bounds(doc.text)

    def ask(bound):
        start, end = bound
        raw = llm.chat(extraction_messages(doc.text[start:end]), adapter_scale=1.0)
        return bound, parse_answer(raw)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(ask, bounds))

    clauses, seen, invalid = [], set(), 0
    for (start, end), parsed in answers:
        if parsed is None:
            invalid += 1
            continue
        for category, passages in parsed.items():
            if category not in CATEGORIES:
                continue
            for passage in passages:
                key = (category, _normalize(passage).lower())
                if key in seen:                    # same clause found again in an overlap
                    continue
                seen.add(key)
                pos = locate(passage, doc.text, start, end)
                clauses.append(Clause(category, passage,
                                      page=doc.page_of(pos) if pos is not None else None,
                                      char_start=pos, verified=pos is not None))
    clauses.sort(key=lambda c: (c.char_start is None, c.char_start or 0))
    stats = {"chunks": len(bounds), "invalid_json_chunks": invalid, "clauses": len(clauses),
             "unverified": sum(not c.verified for c in clauses)}
    return clauses, stats
