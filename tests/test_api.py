import numpy as np
from fastapi.testclient import TestClient

from copilot import api, rag
from fakes import CONTRACT, FakeLLM


def fake_embed(texts):
    # deterministic bag-of-letters vectors: no model download in CI
    v = np.array([[t.lower().count(ch) for ch in "abcdefghijklmnopqrstuvwxyz"] for t in texts], float)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def test_analyze_then_ask(monkeypatch):
    monkeypatch.setattr(rag, "embed", fake_embed)
    monkeypatch.setattr(rag.ContractIndex, "retrieve",
                        lambda self, q, k=4, candidates=20, rerank=True, preamble="detect": self.passages[:k])
    api.app.state.llm = FakeLLM()
    api.app.state.store = rag.MemoryStore()
    client = TestClient(api.app)

    r = client.post("/analyze", files={"file": ("msa.txt", CONTRACT.encode(), "text/plain")})
    assert r.status_code == 200
    rep = r.json()
    assert {"Governing Law", "Non-Compete"} <= set(rep["clauses"])

    a = client.post("/ask", json={"doc_id": rep["doc_id"], "question": "Which law applies?"})
    assert a.status_code == 200 and "[p. 1]" in a.json()["answer"]
    assert api.app.state.llm.calls[-1] == 0.0       # Q&A uses the base model, adapter off

    assert client.get("/health").json()["vector_store"] == "memory"
    assert client.post("/ask", json={"doc_id": "nope", "question": "x"}).status_code == 404
