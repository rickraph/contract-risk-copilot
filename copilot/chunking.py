"""Chunking, identical to scripts/03b_chunk_contracts.py so inference matches training."""

CHUNK_CHARS = 3000
OVERLAP_CHARS = 500
MIN_CUT = 0.7


def find_cut(text: str, lo: int, hi: int) -> int:
    i = text.rfind("\n", lo, hi)
    if i != -1:
        return i + 1
    i = text.rfind(". ", lo, hi)
    if i != -1:
        return i + 2
    return hi


def chunk_bounds(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[tuple[int, int]]:
    bounds, start, n = [], 0, len(text)
    if n == 0:
        return []
    while True:
        end = min(start + size, n)
        if end < n:
            end = find_cut(text, start + int(size * MIN_CUT), end)
        bounds.append((start, end))
        if end >= n:
            break
        start = end - overlap
    return bounds
