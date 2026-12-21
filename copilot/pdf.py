"""PDF -> plain text, remembering where each page starts so we can cite page numbers."""
from bisect import bisect_right
from dataclasses import dataclass, field


@dataclass
class Document:
    text: str
    page_starts: list[int] = field(default_factory=lambda: [0])   # char offset where each page begins
    name: str = "contract"

    def page_of(self, offset: int) -> int:
        """1-based page number for a character offset."""
        return bisect_right(self.page_starts, offset)


def load_pdf(data: bytes, name: str = "contract.pdf") -> Document:
    import pymupdf

    parts, starts, pos = [], [], 0
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for page in pdf:
            page_text = page.get_text("text")
            starts.append(pos)
            parts.append(page_text)
            pos += len(page_text) + 1          # +1 for the "\n" we join with
    return Document(text="\n".join(parts), page_starts=starts or [0], name=name)


def load_text(text: str, name: str = "contract.txt") -> Document:
    return Document(text=text, page_starts=[0], name=name)
