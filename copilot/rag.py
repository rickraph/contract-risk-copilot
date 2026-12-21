"""Hybrid retrieval for cited Q&A:
   dense vectors (bge-small, stored in pgvector or in memory) + BM25 keywords
   -> merged with Reciprocal Rank Fusion -> re-ranked by a cross-encoder."""
import os
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import chunk_bounds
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


# ---------------- index ----------------
class ContractIndex:
    def __init__(self, doc_id: str, doc: Document, store, size: int = 1000, overlap: int = 200):
        self.doc_id = doc_id
        self.passages = [{"text": doc.text[s:e], "page": doc.page_of(s)}
                         for s, e in chunk_bounds(doc.text, size=size, overlap=overlap)
                         if doc.text[s:e].strip()]
        self.store = store
        self.bm25 = BM25Okapi([_tokens(p["text"]) for p in self.passages])
        store.add(doc_id, self.passages, embed([p["text"] for p in self.passages]))

    def retrieve(self, question: str, k: int = 4, candidates: int = 20, rerank: bool = True) -> list[dict]:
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
        return [self.passages[i] for i in top[:k]]
