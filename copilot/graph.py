r"""The analysis workflow as a LangGraph state machine:

   extract -> assess_risk -> (needs a human?) -> review_queue -> report
                                     \______________________________/
"""
from typing import TypedDict

from langgraph.graph import END, StateGraph

from .extract import extract_clauses
from .risk import assess


class State(TypedDict, total=False):
    doc: object
    clauses: list
    extraction_stats: dict
    flags: list
    review_items: list
    report: dict


def build_graph(llm, review_queue: list):
    def extract(state: State) -> State:
        clauses, stats = extract_clauses(state["doc"], llm)
        return {"clauses": clauses, "extraction_stats": stats}

    def assess_risk(state: State) -> State:
        return {"flags": assess(state["clauses"])}

    def needs_human(state: State) -> str:
        return "review_queue" if any(f["needs_review"] for f in state["flags"]) else "report"

    def to_review_queue(state: State) -> State:
        items = [{"document": state["doc"].name, **f} for f in state["flags"] if f["needs_review"]]
        review_queue.extend(items)
        return {"review_items": items}

    def report(state: State) -> State:
        clauses = state["clauses"]
        summary = {}
        for c in clauses:
            summary.setdefault(c.category, []).append({"text": c.text, "page": c.page, "verified": c.verified,
                                                      "relabelled_from": c.relabelled_from})
        return {"report": {
            "document": state["doc"].name,
            "risk_flags": state["flags"],
            "high_risk": sum(f["level"] == "high" for f in state["flags"]),
            "needs_review": len(state.get("review_items", [])),
            "clauses": summary,
            "stats": state["extraction_stats"],
        }}

    g = StateGraph(State)
    g.add_node("extract", extract)
    g.add_node("assess_risk", assess_risk)
    g.add_node("review_queue", to_review_queue)
    g.add_node("report", report)
    g.set_entry_point("extract")
    g.add_edge("extract", "assess_risk")
    g.add_conditional_edges("assess_risk", needs_human, {"review_queue": "review_queue", "report": "report"})
    g.add_edge("review_queue", "report")
    g.add_edge("report", END)
    return g.compile()
