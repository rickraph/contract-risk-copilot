"""Clause extraction: chunk the contract, ask the fine-tuned model about each chunk,
then locate every returned passage in the original text to get its page number.

With self_correct=True (the default) three repairs run on the model's output:
  1. a chunk whose answer is not valid JSON is asked again (up to 2 more times, sampled
     at a low temperature so the retry can differ);
  2. a "clause" that is only a heading or section number is dropped (checks.is_heading);
  3. a quote that is not word for word in the contract is snapped to the real text when
     it is at least 85% similar (checks.snap_to_source); otherwise it stays "unverified";
  4. a second model checks the clause type (verifier.py, trained on CUAD's lawyer labels).
     A clause it doubts is re-labelled if it is at least 95% sure of another type, otherwise
     moved to stats["hidden"] (not deleted, so a reviewer can still see it);
  5. if the model returned no Agreement Date or Effective Date containing an actual date, the preamble is searched for
     the standard wording ("entered into as of <date>", "effective as of <date>").
"""
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from . import verifier
from .checks import DATE, PLAIN, find_dates, is_heading, snap_to_source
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
    relabelled_from: str | None = None   # set when the type check moved it to another type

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
             "repaired_json_chunks": 0, "dropped_headings": 0, "snapped_quotes": 0, "hidden_by_type_check": 0,
             "relabelled_by_type_check": 0}
    hidden = []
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
                clause = Clause(category, passage, page=doc.page_of(pos) if pos is not None else None,
                                char_start=pos, verified=pos is not None)
                score = verifier.confidence(category, passage) if self_correct else None
                if score is not None and score < verifier.threshold():
                    other = verifier.best_other_type(category, passage)
                    if other is None:
                        seen.add(key)
                        stats["hidden_by_type_check"] += 1
                        hidden.append({**clause.to_dict(), "type_confidence": round(score, 3)})
                        continue
                    seen.add(key)                  # the original label, so repeats skip straight away
                    clause.category, clause.relabelled_from = other[0], category
                    key = (other[0], key[1])
                    if key in seen:
                        continue
                    stats["relabelled_by_type_check"] += 1
                seen.add(key)
                clauses.append(clause)
    if self_correct:
        # a date clause only counts if it contains a date ("As of the Effective Date, ..." does not)
        have = {c.category for c in clauses if re.search(DATE, c.text, re.I)}
        preamble = re.search(r"\b(by and between|entered into|is made|made and entered)\b", doc.text, re.I)
        for category, (s, e) in find_dates(doc.text, max(0, preamble.start() - 300) if preamble else 0).items():
            if category not in have:
                clauses.append(Clause(category, doc.text[s:e], page=doc.page_of(s), char_start=s, verified=True))
                stats["dates_filled_by_rule"] = stats.get("dates_filled_by_rule", 0) + 1
    clauses.sort(key=lambda c: (c.char_start is None, c.char_start or 0))
    stats["clauses"] = len(clauses)
    stats["unverified"] = sum(not c.verified for c in clauses)
    stats["hidden"] = sorted(hidden, key=lambda h: h["char_start"] or 0)
    return clauses, stats
