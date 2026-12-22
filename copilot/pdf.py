"""PDF -> plain text, remembering where each page starts so we can cite page numbers.

PDF text comes out one printed line at a time, with page headers and footers mixed in
(a browser's "Save as PDF" adds the date, the URL and "3/7" to every page). The model
copies quotes word for word, so a clause broken by line ends and a footer comes back
as several fragments. clean_pages() removes those headers/footers and re-joins wrapped
lines into paragraphs before anything else sees the text.
"""
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Document:
    text: str
    page_starts: list[int] = field(default_factory=lambda: [0])   # char offset where each page begins
    name: str = "contract"

    def page_of(self, offset: int) -> int:
        """1-based page number for a character offset."""
        return bisect_right(self.page_starts, offset)


# ---------- cleaning ----------

EDGE = 4                     # running headers/footers are looked for in the first/last 4 lines of a page
MAX_NOISE = 8                # at most this many noise lines are removed from each end of a page
PAGE_NUMBER = re.compile(r"^(page\s*)?\d{1,4}(\s*(/|of)\s*\d{1,4})?$", re.I)          # "2", "3/7", "Page 4 of 9"
BROWSER_DATE = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}(\s*[AP]M)?$", re.I)  # "12/21/26, 3:17 PM"
URL = re.compile(r"^(https?://|file://)\S+$")
# A line that starts a new numbered item: "3.", "3.1", "12.4.2 Term", "(a)", "(iv) ...", "A. ..."
NEW_ITEM = re.compile(r"^(\d{1,3}(\.\d+)*\.?|\([a-zA-Z0-9]{1,4}\)|[A-Z]\.|[ivx]{1,4}\.)(\s|$)")
END_OF_SENTENCE = ".:;!?"
# Typesetting ligatures (one character for "fi", "fl", ...) and soft hyphens. Left in, "conﬂict"
# matches neither the model's quote "conflict" nor a search for it.
LIGATURES = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
                           "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st", "\u00ad": None})
WRAP_FRACTION = 0.75         # a line at least this full (vs. the page's typical width) was wrapped


def _is_noise(line: str, repeated: set[str]) -> bool:
    s = line.strip()
    return bool(PAGE_NUMBER.match(s) or BROWSER_DATE.match(s) or URL.match(s) or s in repeated)


# A page line: its text and whether it runs to the right margin (None = unknown, e.g. plain text).
Line = tuple[str, bool | None]


def _repeated_edge_lines(pages: list[list[Line]]) -> set[str]:
    """Short lines found at the top or bottom of at least half the pages (running headers/footers)."""
    if len(pages) < 3:
        return set()
    counts = Counter()
    for lines in pages:
        nonblank = [t.strip() for t, _ in lines if t.strip()]
        counts.update({l for l in nonblank[:EDGE] + nonblank[-EDGE:] if len(l) <= 100})
    return {l for l, n in counts.items() if n >= max(3, len(pages) / 2)}


def _strip_edges(lines: list[Line], repeated: set[str]) -> list[Line]:
    """Drop header/footer lines from the top and bottom of one page."""
    lines = [(t.rstrip(), full) for t, full in lines]
    for _ in range(2):                                         # top, then bottom (via reverse)
        out, seen = [], 0
        for i, (t, full) in enumerate(lines):
            if not t.strip():
                out.append((t, full))
                continue
            if seen < MAX_NOISE and _is_noise(t, repeated):
                seen += 1
                continue
            out.extend(lines[i:])
            break
        lines = out[::-1]
    return lines


def _joins(prev: str, prev_full: bool | None, nxt: str, width: int) -> bool:
    """Is `nxt` the continuation of the same paragraph as `prev`?

    A line counts as wrapped if its character count is close to the document's typical
    line, or if the PDF layout shows it spanning the text column (prev_full). The layout
    signal catches lines in CAPITALS, which hold fewer characters per line; the character
    count catches ragged-right text, where wrapped lines stop short of the margin."""
    p, n = prev.strip(), nxt.strip()
    if not p or not n:
        return False
    if n[0].islower():                                         # "...granted by" / "licensee shall"
        return True
    if NEW_ITEM.match(n):                                      # next line starts "3.2", "(b)", ...
        return False
    wrapped = prev_full is True or len(p) >= WRAP_FRACTION * width
    return wrapped and p[-1] not in END_OF_SENTENCE


def _glue(prev: str, nxt: str) -> str:
    """Join two lines: keep a hyphen at the line end ("non-" + "refundable" -> "non-refundable")."""
    prev, nxt = prev.rstrip(), nxt.lstrip()
    return prev + nxt if prev.endswith(("-", "\u2010", "\u2011")) else prev + " " + nxt


def _width(lines: list[str]) -> int:
    lengths = sorted(len(l.strip()) for l in lines if l.strip())
    return lengths[int(len(lengths) * 0.9)] if lengths else 0


def clean_pages(raw_pages: list) -> list[str]:
    """Remove headers/footers, re-join wrapped lines and spell out ligatures. Returns one string per page.

    Each page is either a string (lines split on newlines, wrap guessed from line length) or a
    list of (line, reaches_right_margin) pairs from the PDF layout (see load_pdf).
    A paragraph that runs across a page break is joined onto the end of the earlier page,
    so the next page's text starts after it.
    """
    pages = [[(t, None) for t in p.splitlines()] if isinstance(p, str) else list(p) for p in raw_pages]
    pages = [[(t.translate(LIGATURES), full) for t, full in lines] for lines in pages]
    repeated = _repeated_edge_lines(pages)
    pages = [_strip_edges(lines, repeated) for lines in pages]
    width = _width([t for lines in pages for t, _ in lines])

    out: list[list[list]] = []                                 # pages -> paragraphs -> [text, last line full?]
    for lines in pages:
        paras: list[list] = []
        blank = False                                          # a blank line ends the paragraph
        for line, full in lines:
            if not line.strip():
                blank = True
                continue
            earlier = next((p for p in reversed(out) if p), None)
            if paras and not blank and _joins(paras[-1][0], paras[-1][1], line, width):
                paras[-1] = [_glue(paras[-1][0], line), full]
            elif not paras and earlier and _joins(earlier[-1][0], earlier[-1][1], line, width):
                earlier[-1] = [_glue(earlier[-1][0], line), full]   # paragraph continues from the previous page
            else:
                paras.append([line.strip(), full])
            blank = False
        out.append(paras)
    return ["\n".join(t for t, _ in p) for p in out]


# ---------- loading ----------

RIGHT_MARGIN_SLACK = 0.04    # a line ending within 4% of the page width of the right margin ...
MIN_WIDTH_FRACTION = 0.6     # ... and at least 60% as wide as the text column spans the column


def _layout_lines(page) -> list[Line]:
    """The page's lines in reading order, each marked with whether it spans the text column:
    it ends at the right margin AND is wide (so a short right-aligned date does not count).
    Margins are where most long lines start and end (10th / 90th percentile)."""
    raw = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            x0, _, x1, _ = line["bbox"]
            raw.append(("".join(span["text"] for span in line["spans"]), x0, x1))
    long = [(x0, x1) for t, x0, x1 in raw if len(t.strip()) >= 20]
    if not long:
        return [(t, None) for t, _, _ in raw]
    lefts, rights = sorted(x0 for x0, _ in long), sorted(x1 for _, x1 in long)
    left, right = lefts[int(len(lefts) * 0.1)], rights[int(len(rights) * 0.9)]
    slack = page.rect.width * RIGHT_MARGIN_SLACK
    return [(t, x1 >= right - slack and (x1 - x0) >= MIN_WIDTH_FRACTION * (right - left))
            for t, x0, x1 in raw]


def _document(pages: list[str], name: str) -> Document:
    starts, pos = [], 0
    for p in pages:
        starts.append(pos)
        pos += len(p) + 1                                      # +1 for the "\n" we join with
    return Document(text="\n".join(pages), page_starts=starts or [0], name=name)


def load_pdf(data: bytes, name: str = "contract.pdf") -> Document:
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        raw = [_layout_lines(page) for page in pdf]
    return _document(clean_pages(raw), name)


def load_text(text: str, name: str = "contract.txt") -> Document:
    return Document(text=text, page_starts=[0], name=name)
