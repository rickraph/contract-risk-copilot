"""FastAPI service.

  GET  /          minimal web page (upload a contract, see flags, ask questions)
  GET  /health    is the model server up? which vector store?
  POST /analyze   upload a PDF or .txt -> clauses, risk flags, page citations
  POST /ask       {"doc_id", "question"} -> answer with page citations
  GET  /review    the human-review queue
"""
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import tracing
from .graph import build_graph
from .llm import LLM
from .pdf import load_pdf, load_text
from .prompts import qa_messages
from .rag import ContractIndex, make_store

tracing.setup()
app = FastAPI(title="Contract-Risk Copilot")
app.state.llm = LLM()
app.state.store = None
app.state.indexes = {}
app.state.review_queue = []

UI = (Path(__file__).parent / "static" / "index.html")


def store():
    if app.state.store is None:
        app.state.store = make_store()
    return app.state.store


class Question(BaseModel):
    doc_id: str
    question: str


@app.get("/", response_class=HTMLResponse)
def home():
    return UI.read_text()


@app.get("/health")
def health():
    return {"llm": app.state.llm.healthy(), "vector_store": store().kind,
            "documents": len(app.state.indexes)}


@app.post("/analyze")
async def analyze(file: UploadFile):
    data = await file.read()
    name = file.filename or "contract"
    if name.lower().endswith(".pdf"):
        doc = load_pdf(data, name)
    else:
        doc = load_text(data.decode("utf-8", errors="replace"), name)
    if not doc.text.strip():
        raise HTTPException(422, "No text found. Scanned PDFs need OCR first.")

    with tracing.span("analyze", document=name):
        state = build_graph(app.state.llm, app.state.review_queue).invoke({"doc": doc})
        doc_id = uuid.uuid4().hex[:12]
        with tracing.span("index", kind="RETRIEVER"):
            app.state.indexes[doc_id] = ContractIndex(doc_id, doc, store())
    return {"doc_id": doc_id, **state["report"]}


@app.post("/ask")
def ask(q: Question):
    index = app.state.indexes.get(q.doc_id)
    if index is None:
        raise HTTPException(404, "Unknown doc_id. Analyze the contract first.")
    with tracing.span("ask", question=q.question):
        passages = index.retrieve(q.question)
        answer = app.state.llm.chat(qa_messages(q.question, passages), adapter_scale=0.0, max_tokens=512)
    return {"answer": answer.strip(), "sources": passages}


@app.get("/review")
def review():
    return {"items": app.state.review_queue}
