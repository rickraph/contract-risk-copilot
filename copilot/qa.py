r"""Cited Q&A as a self-correcting LangGraph workflow ("corrective RAG"):

   retrieve -> answer -> check --(ok, or out of attempts)--> finalize
                  ^          |                                   ^
                  |      (not found / names missing from sources) |
                  |          v                                    |
               retrieve <- rewrite --(same search as before)------+
               (rewrite = a better search query + which extracted clause types to use)

check is deterministic (checks.check_answer): it flags an answer that says it found nothing,
or that contains names or numbers that appear in none of its sources. rewrite asks the base
model (adapter off) for contract-style search words and for the relevant clause types among
those the extractor found; their passages are added to the context. finalize fixes citations
and, if names are still unsupported after the retries, says so instead of hiding it. If the
answer is "not stated" but the extractor found a clause of the type the question names, the two
disagree: the clause is shown with its page for a person to check (the small base model often
misses a clause worded differently, e.g. "terminate without cause" for "for convenience").

A question that names a clause type ("terminate for convenience", "liability cap") also gets,
from the first attempt, the extractor's clauses of that type and CUAD's definition of the term
(copilot/definitions.py), so wording like "terminate without cause" is recognised.

self_correct=False runs the earlier single pass: retrieve -> answer.
"""
import json
import re
from typing import TypedDict

from langgraph.graph import END, StateGraph

from .checks import check_answer, fix_citations
from .definitions import DEFINITIONS, types_in
from .prompts import qa_messages
from .tracing import span

MAX_ATTEMPTS = 2            # extra search rounds after the first answer
MAX_PASSAGES = 7            # fits easily in one 4,096-token server slot

REWRITE_PROMPT = """A search over a contract did not find a supported answer to this question.

Question: {question}
Clause types found in this contract: {types}

Reply with JSON only, no explanation:
{{"query": "<8-15 search words a contract would use for the answer>", "clause_types": [<up to 2 of the clause types above whose text would answer the question, or none>]}}"""


class QAState(TypedDict, total=False):
    question: str
    query: str
    clause_types: list
    passages: list
    answer: str
    check: dict
    attempts: int
    repeated: bool
    steps: list


def _merge(*lists: list[dict]) -> list[dict]:
    out, seen = [], set()
    for p in (p for lst in lists for p in lst):
        if p["start"] not in seen:
            seen.add(p["start"])
            out.append(p)
    return out[:MAX_PASSAGES]


def _parse_rewrite(raw: str, question: str, allowed: list[str]) -> tuple[str, list[str]]:
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    query = str(data.get("query") or "").strip() or question
    types = [t for t in data.get("clause_types") or [] if t in allowed][:2]
    return query, types


def _short(text: str, words: int = 60) -> str:
    w = text.split()
    return " ".join(w[:words]) + (" ..." if len(w) > words else "")


def build_qa_graph(llm, index, self_correct: bool = True):
    def retrieve(state: QAState) -> QAState:
        with span("qa.retrieve", kind="RETRIEVER", query=state["query"]):
            found = index.retrieve(state["query"], preamble="detect" if self_correct else "first")
            if not self_correct:
                return {"passages": found}
            hinted = index.passages_for(state.get("clause_types", []))
            return {"passages": _merge(hinted, found, state.get("passages", []))}

    def answer(state: QAState) -> QAState:
        terms = {t: DEFINITIONS[t] for t in types_in(state["question"])} if self_correct else None
        raw = llm.chat(qa_messages(state["question"], state["passages"], terms), adapter_scale=0.0, max_tokens=512)
        return {"answer": raw.strip()}

    def check(state: QAState) -> QAState:
        result = check_answer(state["answer"], state["passages"])
        return {"check": result, "steps": state.get("steps", []) + [
            {"attempt": state.get("attempts", 0), "query": state["query"],
             "clause_types": state.get("clause_types", []), "answer": state["answer"], **result}]}

    def route(state: QAState) -> str:
        c = state["check"]
        if (c["not_found"] or c["ungrounded"]) and state.get("attempts", 0) < MAX_ATTEMPTS:
            return "rewrite"
        return "finalize"

    def rewrite(state: QAState) -> QAState:
        allowed = index.clause_types()
        prompt = REWRITE_PROMPT.format(question=state["question"], types=", ".join(allowed) or "none")
        raw = llm.chat([{"role": "user", "content": prompt}], adapter_scale=0.0, max_tokens=120)
        query, types = _parse_rewrite(raw, state["question"], allowed)
        tried = {(s["query"].lower(), tuple(s["clause_types"])) for s in state.get("steps", [])}
        return {"query": query, "clause_types": types, "attempts": state.get("attempts", 0) + 1,
                "repeated": (query.lower(), tuple(types)) in tried}

    def finalize(state: QAState) -> QAState:
        text, _ = fix_citations(state["answer"], state["passages"])
        missing = check_answer(text, state["passages"])["ungrounded"]
        if missing:
            text += ("\n\nCheck: these words were not found in the sources above: "
                     + ", ".join(f'"{w}"' for w in missing[:5]) + ".")
        if state["check"]["not_found"]:   # the two models disagree: show the extractor's clause, let a person decide
            for t in types_in(state["question"]):
                found = index.clauses_of(t) if hasattr(index, "clauses_of") else []
                if found:
                    c = found[0]
                    text += (f'\n\nReview: the clause extractor tagged this as {t}: "{_short(c["text"])}" '
                             f'[p. {c["page"]}]. Check whether it answers the question.')
                    break
        return {"answer": text}

    g = StateGraph(QAState)
    g.add_node("retrieve", retrieve)
    g.add_node("answer", answer)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "answer")
    if self_correct:
        g.add_node("check", check)
        g.add_node("rewrite", rewrite)
        g.add_node("finalize", finalize)
        g.add_edge("answer", "check")
        g.add_conditional_edges("check", route, {"rewrite": "rewrite", "finalize": "finalize"})
        g.add_conditional_edges("rewrite", lambda st: "finalize" if st.get("repeated") else "retrieve",
                                {"retrieve": "retrieve", "finalize": "finalize"})
        g.add_edge("finalize", END)
    else:
        g.add_edge("answer", END)
    return g.compile()


def answer_question(llm, index, question: str, self_correct: bool = True) -> dict:
    with span("ask", question=question, self_correct=self_correct):
        start = {"question": question, "query": question}
        if self_correct:   # a question that names a clause type gets the extractor's clauses of that type
            start["clause_types"] = [t for t in types_in(question) if t in index.clause_types()]
        state = build_qa_graph(llm, index, self_correct).invoke(start)
    steps = state.get("steps", [])
    return {
        "answer": state["answer"],
        "sources": [{"text": p["text"], "page": p["page"]} for p in state["passages"]],
        "self_check": {
            "attempts": len(steps),
            "searches": [s["query"] for s in steps],
            "corrected": len(steps) > 1,
        } if self_correct else None,
    }
