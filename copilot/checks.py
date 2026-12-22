"""Deterministic checks the app runs on the model's output, and the repairs they allow.

The self-correcting steps only act on mistakes that can be detected reliably without a
second opinion from the (same, small) model:

  - a "clause" that is only a heading or a section number  -> drop it
  - a quote that is not word-for-word in the contract        -> snap it to the real text, if close
  - an answer that names things missing from its sources     -> search again (see qa.py)
  - a citation to a page that was not among the sources      -> fix the citation
"""
import re
from difflib import SequenceMatcher

# Typographic characters the model tends to write in their plain form. Each maps to exactly
# one character, so positions in the translated text equal positions in the original.
PLAIN = str.maketrans({"\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2018": "'", "\u2019": "'",
                       "\u2010": "-", "\u2011": "-", "\u2013": "-", "\u2014": "-", "\u00a0": " "})

# In CUAD, 63-90% of lawyer-marked answers for these types are under 6 words (names, dates,
# titles). For every other type it is 0-6%, so a short "clause" there is a heading or a
# table-of-contents line, e.g. "2.3" or "Books and Records; Audits".
SHORT_ANSWER_TYPES = {"Parties", "Document Name", "Agreement Date", "Effective Date"}
MIN_CLAUSE_WORDS = 6


GENERIC_PARTY = {"party", "parties", "the parties", "each party", "either party"}


def is_heading(category: str, text: str) -> bool:
    """A heading or a stray fragment rather than a clause. Names, dates and titles may be short,
    but they contain a capital letter or a digit, so "or", "means" and "and/or" are fragments;
    "Party" / "Parties" is the generic word, not a party's name."""
    if category in SHORT_ANSWER_TYPES:
        return not re.search(r"[A-Z0-9]", text) or text.strip(" .,;:\"'()\u201c\u201d").lower() in GENERIC_PARTY
    return len(text.split()) < MIN_CLAUSE_WORDS


# ---------- snapping a near-miss quote to the real contract text ----------

ANCHOR_WORDS = 4
MIN_SIMILARITY = 0.85


def _words_pattern(words: list[str]) -> str:
    return r"\s+".join(re.escape(w) for w in words)


def snap_to_source(passage: str, text: str, start: int, end: int) -> tuple[int, int] | None:
    """The model sometimes changes a word or two while copying (a typo, a dropped word).
    Find the span of text[start:end] that begins with the passage's first words and ends
    with its last words, and accept it if it is at least 85% similar. Returns (start, end)
    in `text` coordinates, or None."""
    words = passage.translate(PLAIN).split()
    if len(words) < 2 * ANCHOR_WORDS:
        return _snap_short(words, text, start, end)
    chunk = text[start:end].translate(PLAIN)
    head, tail = _words_pattern(words[:ANCHOR_WORDS]), _words_pattern(words[-ANCHOR_WORDS:])
    target = " ".join(words)
    best, best_score = None, MIN_SIMILARITY
    for h in re.finditer(head, chunk, re.I):
        limit = h.start() + int(len(target) * 1.5) + 50
        for t in re.finditer(tail, chunk[h.start():limit], re.I):
            span = (h.start(), h.start() + t.end())
            score = SequenceMatcher(None, " ".join(chunk[span[0]:span[1]].split()).lower(), target.lower()).ratio()
            if score >= best_score:
                best, best_score = span, score
    if best is None:   # the changed word is among the first or last words: anchor on the other end only
        n, slack = len(target), max(10, len(target) // 6)
        spans = [(h.start(), e) for h in re.finditer(head, chunk, re.I)
                 for e in _word_edges(chunk, h.start() + n - slack, h.start() + n + slack, ends=True)]
        spans += [(b, t.end()) for t in re.finditer(tail, chunk, re.I)
                  for b in _word_edges(chunk, t.end() - n - slack, t.end() - n + slack, ends=False)]
        for span in spans:
            score = SequenceMatcher(None, " ".join(chunk[span[0]:span[1]].split()).lower(), target.lower()).ratio()
            if score >= best_score:
                best, best_score = span, score
    return (start + best[0], start + best[1]) if best else None


def _word_edges(text: str, lo: int, hi: int, ends: bool) -> list[int]:
    """Positions in [lo, hi) where a word ends (ends=True) or starts."""
    lo, hi = max(0, lo), min(len(text), hi)
    edges = [m.end() if ends else m.start() for m in re.finditer(r"\S+", text)]
    return [p for p in edges if lo <= p < hi or (ends and p == hi)]


def _snap_short(words: list[str], text: str, start: int, end: int) -> tuple[int, int] | None:
    """For short quotes (names, dates): slide a window of the same number of words over the
    chunk and take the most similar one, e.g. "agenx BV" -> "argenx BV" (similarity 0.94)."""
    target = " ".join(words).lower()
    if len(target) < 5:
        return None
    tokens = [(m.start(), m.end()) for m in re.finditer(r"\S+", text[start:end].translate(PLAIN))]
    chunk = text[start:end].translate(PLAIN)
    best, best_score = None, MIN_SIMILARITY
    for i in range(len(tokens) - len(words) + 1):
        s, e = tokens[i][0], tokens[i + len(words) - 1][1]
        candidate = chunk[s:e].strip(".,;:()\"'").lower()
        score = SequenceMatcher(None, candidate, target).ratio()
        if score > best_score:
            best, best_score = (s, s + len(chunk[s:e].rstrip(".,;:)\"'"))), score
    if best and chunk[best[0]] in "(\"'":
        best = (best[0] + 1, best[1])
    return (start + best[0], start + best[1]) if best else None


# ---------- checking a Q&A answer against its sources ----------

CITATION = re.compile(r"\[\s*p(?:age)?\.?\s*(\d+)\s*\]", re.I)
NOT_FOUND = re.compile(
    r"does not (state|specify|mention|contain|provide|include|say)|not (stated|specified|found|mentioned|provided)"
    r"|could not find|cannot find|no information|cannot be determined", re.I)
# Words an answer can use without them appearing in the sources.
FREE_WORDS = {
    "the", "this", "that", "these", "those", "it", "its", "a", "an", "in", "if", "yes", "no", "under",
    "according", "each", "either", "both", "however", "also", "there", "they", "their", "as", "for",
    "and", "or", "not", "to", "of", "so", "excerpt", "excerpts", "page", "pages", "p", "note", "based",
    "retrieved", "text", "contract", "agreement", "party", "parties", "answer", "section", "sections",
    "additionally", "furthermore", "specifically", "therefore", "while", "when", "then", "he", "she",
}


def _flat(s: str) -> str:
    return " ".join(s.translate(PLAIN).lower().split())


def check_answer(answer: str, passages: list[dict]) -> dict:
    """What can be verified about an answer without asking a model.

    ungrounded = names and numbers in the answer that appear in none of the sources.
    """
    body = CITATION.sub(" ", answer)
    body = re.sub(r"\bExcerpt\s+\d+\b|\(page\s+\d+\)|\bpage\s+\d+\b", " ", body, flags=re.I)
    source = _flat(" ".join(p["text"] for p in passages))
    candidates = re.findall(r"\b[A-Z][\w'’&-]*\w|\b\d[\d,.]*\d\b|\b\d\b", body)
    ungrounded = []
    for c in candidates:
        token = _flat(c).strip(".,")
        if token in FREE_WORDS or not token:
            continue
        if token.endswith("'s"):
            token = token[:-2]
        if token not in source and token not in ungrounded:
            ungrounded.append(token)
    pages = {p["page"] for p in passages}
    cited = [int(n) for n in CITATION.findall(answer)]
    return {
        "not_found": bool(NOT_FOUND.search(answer)),
        "ungrounded": ungrounded,
        "cited_pages": cited,
        "bad_citations": [n for n in cited if n not in pages],
    }


def best_source_page(answer: str, passages: list[dict]) -> int | None:
    """Page of the source passage that best matches the answer. Words found in fewer of the
    sources count more (like IDF), so "University" or "LLC" decide, not "parties"."""
    import math
    words = set(re.findall(r"\w{3,}", _flat(CITATION.sub(" ", answer)))) - FREE_WORDS
    if not words or not passages:
        return None
    sets = [set(re.findall(r"\w{3,}", _flat(p["text"]))) for p in passages]
    weight = {w: math.log((1 + len(sets)) / (1 + sum(w in s for s in sets))) + 1 for w in words}
    scored = [(sum(weight[w] for w in words & s), -i, p["page"]) for i, (s, p) in enumerate(zip(sets, passages))]
    best = max(scored)
    return best[2] if best[0] > 0 else None


def fix_citations(answer: str, passages: list[dict]) -> tuple[str, bool]:
    """Remove citations to pages that were not among the sources, and add the best-matching
    source page when the answer cites nothing. Returns (answer, changed)."""
    pages = {p["page"] for p in passages}
    fixed = CITATION.sub(lambda m: m.group(0) if int(m.group(1)) in pages else "", answer)
    fixed = re.sub(r"[ \t]+([.,;])", r"\1", fixed).strip()
    if not CITATION.search(fixed) and not NOT_FOUND.search(fixed):
        page = best_source_page(fixed, passages)
        if page is not None:
            fixed = f"{fixed} [p. {page}]"
    return fixed, fixed != answer.strip()


# ---------- filling in dates the model missed ----------

_MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE = (rf"(?:{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}"                       # April 1, 2026
        rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?{_MONTH},?\s+\d{{4}}"      # 7th day of January, 2004
        rf"|\d{{1,2}}/\d{{1,2}}/\d{{2,4}})")                                          # 4/28/2017
# How contracts state their dates in the opening paragraph.
DATE_RULES = [
    ("Effective Date", re.compile(rf"effective\s+(?:as\s+of|on)\s+(?:the\s+)?({DATE})", re.I)),
    ("Effective Date", re.compile(rf"({DATE})\s*\(?\s*(?:the\s+)?[\"\u201c]?Effective Date", re.I)),
    ("Agreement Date", re.compile(rf"(?:entered\s+into|made|executed|dated)\s+(?:and\s+entered\s+into\s+)?"
                                  rf"(?:as\s+of|on|this)\s+(?:the\s+)?({DATE})", re.I)),
]
OPENING_CHARS = 6000     # dates are stated in the preamble, near the start


def find_dates(text: str, start: int = 0) -> dict[str, tuple[int, int]]:
    """{'Agreement Date' | 'Effective Date': (start, end)} for dates stated in the preamble,
    found by the wording contracts use. Searches from `start` (the preamble) onward."""
    window = text[start:start + OPENING_CHARS]
    found = {}
    for category, rule in DATE_RULES:
        m = rule.search(window)
        if m and category not in found:
            found[category] = (start + m.start(1), start + m.end(1))
    return found
