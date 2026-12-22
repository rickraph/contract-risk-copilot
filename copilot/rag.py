"""Hybrid retrieval for cited Q&A:
   dense vectors (bge-small, stored in pgvector or in memory) + BM25 keywords
   -> merged with Reciprocal Rank Fusion -> re-ranked by a cross-encoder."""
import os
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .pdf import Document

EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge convention

_models = {}


def _embedder():
    if "embed" not in _models:
        from sentence_transformers import SentenceTransformer
        _models["embed"] = SentenceTransformer(EMBED_MODEL, device="cpu")   # GPU is busy with the LLM
    return _models["embed"]


def _reranker():
    if "rerank" not in _models:
        from sentence_transformers import CrossEncoder
        _models["rerank"] = CrossEncoder(RERANK_MODEL, device="cpu")
    return _models["rerank"]


def embed(texts: list[str]) -> np.ndarray:
    return _embedder().encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


# ---------------- vector stores ----------------
class MemoryStore:
    """Keeps vectors in RAM. Used when Postgres/pgvector is not available (and in tests)."""
    kind = "memory"

    def __init__(self):
        self.docs: dict[str, np.ndarray] = {}

    def add(self, doc_id: str, passages: list[dict], vectors: np.ndarray):
        self.docs[doc_id] = vectors

    def search(self, doc_id: str, query_vec: np.ndarray, k: int) -> list[int]:
        scores = self.docs[doc_id] @ query_vec
        return list(np.argsort(-scores)[:k])


class PgVectorStore:
    """Stores vectors in PostgreSQL with the pgvector extension (cosine distance, HNSW index)."""
    kind = "pgvector"

    def __init__(self, dsn: str, dim: int = 384):
        import psycopg
        from pgvector.psycopg import register_vector

        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(f"""
            CREATE TABLE IF NOT EXISTS passages (
                doc_id TEXT, idx INT, page INT, text TEXT, embedding vector({dim}),
                PRIMARY KEY (doc_id, idx))""")
        self.conn.execute("CREATE INDEX IF NOT EXISTS passages_hnsw ON passages "
                          "USING hnsw (embedding vector_cosine_ops)")

    def add(self, doc_id: str, passages: list[dict], vectors: np.ndarray):
        with self.conn.cursor() as cur:
            cur.execute("DELETE FROM passages WHERE doc_id = %s", (doc_id,))
            cur.executemany(
                "INSERT INTO passages (doc_id, idx, page, text, embedding) VALUES (%s, %s, %s, %s, %s)",
                [(doc_id, i, p["page"], p["text"], v) for i, (p, v) in enumerate(zip(passages, vectors))])

    def search(self, doc_id: str, query_vec: np.ndarray, k: int) -> list[int]:
        rows = self.conn.execute(
            "SELECT idx FROM passages WHERE doc_id = %s ORDER BY embedding <=> %s LIMIT %s",
            (doc_id, query_vec, k)).fetchall()
        return [r[0] for r in rows]


def make_store():
    dsn = os.environ.get("DATABASE_URL")
    if dsn:
        try:
            return PgVectorStore(dsn)
        except Exception as e:                      # fall back rather than refuse to start
            print(f"[rag] pgvector unavailable ({e}); using in-memory store")
    return MemoryStore()


# ---------------- passages ----------------
# Q&A passages are built from whole sentences, so a sentence such as
# 'entered into by A ("Licensor") and B ("Licensee")' is never cut in half.
# (Clause extraction keeps its own 3,000-char chunks in chunking.py, to match training.)
SENTENCE_END = re.compile(r'(?<=[.;:!?])["\u201d)]?\s+(?=["\u201c(]?[A-Z0-9])|\n+')


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence or paragraph line, whitespace between them excluded."""
    spans, start = [], 0
    for m in SENTENCE_END.finditer(text):
        if text[start:m.start()].strip():
            spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text.rstrip())))
    return spans


MIN_SENTENCE = 80     # shorter pieces ("11.3.", "Liability Cap.") are headings: keep them with what follows


def _attach_headings(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge each short piece into the sentence after it, so a heading never stands alone."""
    out, pending = [], None
    for s, e in spans:
        s = pending if pending is not None else s
        if e - s < MIN_SENTENCE:
            pending = s
            continue
        out.append((s, e))
        pending = None
    if pending is not None:                    # short text at the very end joins the last sentence
        if out:
            out[-1] = (out[-1][0], spans[-1][1])
        else:
            out.append((pending, spans[-1][1]))
    return out


def _split_long(text: str, start: int, end: int, size: int) -> list[tuple[int, int]]:
    """Cut one over-long sentence at word boundaries."""
    out = []
    while end - start > size:
        cut = text.rfind(" ", start + size // 2, start + size)
        cut = cut if cut != -1 else start + size
        out.append((start, cut))
        start = cut + 1
    out.append((start, end))
    return out


def passage_bounds(text: str, size: int = 1000, overlap: int = 200) -> list[tuple[int, int]]:
    """Pack whole sentences into passages of at most ~`size` chars. Each passage repeats the
    last sentence(s) of the previous one, up to `overlap` chars, so context carries over."""
    sents = [piece for s, e in _attach_headings(sentence_spans(text)) for piece in _split_long(text, s, e, size)]
    bounds, i = [], 0
    while i < len(sents):
        j = i
        while j + 1 < len(sents) and sents[j + 1][1] - sents[i][0] <= size:
            j += 1
        bounds.append((sents[i][0], sents[j][1]))
        if j + 1 >= len(sents):
            break
        # next passage starts at the earliest sentence (after i) that ends this one within `overlap` chars
        i = next((k for k in range(i + 1, j + 1) if sents[j][1] - sents[k][0] <= overlap), j + 1)
    return bounds


# ---------------- index ----------------
PREAMBLE = re.compile(r"\b(by and between|entered into|is made|are made|made and entered)\b", re.I)


class ContractIndex:
    def __init__(self, doc_id: str, doc: Document, store, size: int = 1000, overlap: int = 200):
        self.doc_id = doc_id
        self.passages = [{"text": doc.text[s:e], "page": doc.page_of(s), "start": s, "end": e}
                         for s, e in passage_bounds(doc.text, size=size, overlap=overlap)]
        self.store = store
        self.bm25 = BM25Okapi([_tokens(p["text"]) for p in self.passages])
        store.add(doc_id, self.passages, embed([p["text"] for p in self.passages]))
        self.preamble = self._find_preamble()
        self.clause_passages: dict[str, list[int]] = {}
        self.found: dict[str, list[dict]] = {}

    def _find_preamble(self) -> int:
        """Index of the passage that introduces the parties ("... is entered into by and
        between A and B"). It usually follows the title, cover notes and a table of contents,
        so look through the first 40% of the contract; fall back to the first passage."""
        for i, p in enumerate(self.passages[: max(1, int(len(self.passages) * 0.4))]):
            if PREAMBLE.search(p["text"]):
                return i
        return 0

    def set_clauses(self, clauses) -> None:
        """Remember the clauses the extractor found (verified quotes only), and which passages hold them, by type."""
        self.clause_passages, self.found = {}, {}
        for c in clauses:
            if c.char_start is None:
                continue
            self.found.setdefault(c.category, []).append({"text": c.text, "page": c.page})
            for i, p in enumerate(self.passages):
                if p["start"] <= c.char_start < p["end"]:
                    self.clause_passages.setdefault(c.category, [])
                    if i not in self.clause_passages[c.category]:
                        self.clause_passages[c.category].append(i)
                    break

    def clauses_of(self, category: str) -> list[dict]:
        return self.found.get(category, [])

    def clause_types(self) -> list[str]:
        return sorted(self.clause_passages)

    def passages_for(self, categories: list[str], per_type: int = 2) -> list[dict]:
        out = []
        for cat in categories:
            out += [self.passages[i] for i in self.clause_passages.get(cat, [])[:per_type]]
        return out

    def retrieve(self, question: str, k: int = 4, candidates: int = 20, rerank: bool = True,
                 preamble: str = "detect") -> list[dict]:
        """Hybrid search, then always add the opening passage that names the parties, the date
        and the document, because it rarely uses the words people ask with ("Who are the
        parties?") and so ranks low. preamble="first" uses the very first passage instead
        (the behaviour before preamble detection)."""
        qvec = embed([QUERY_PREFIX + question])[0]
        dense = self.store.search(self.doc_id, qvec, candidates)
        sparse = list(np.argsort(-self.bm25.get_scores(_tokens(question)))[:candidates])

        fused: dict[int, float] = {}                 # Reciprocal Rank Fusion
        for ranking in (dense, sparse):
            for rank, idx in enumerate(ranking):
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)
        top = sorted(fused, key=fused.get, reverse=True)[:candidates]

        if rerank and top:
            scores = _reranker().predict([(question, self.passages[i]["text"]) for i in top])
            top = [i for _, i in sorted(zip(scores, top), reverse=True)]
        chosen = top[:k]
        opening = self.preamble if preamble == "detect" else 0
        if self.passages and opening not in chosen:
            chosen.append(opening)
        return [self.passages[i] for i in chosen]
