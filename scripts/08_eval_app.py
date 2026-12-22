"""End-to-end evaluation of the app on real PDFs (eval/app_cases.json).

For each contract: load the PDF, extract clauses, build the Q&A index, ask the questions,
and check the results against answers written by reading the contract.

    python scripts/08_eval_app.py --mode before    # single pass, no self-correction
    python scripts/08_eval_app.py --mode after     # self-correcting extraction + Q&A
    python scripts/08_eval_app.py --mode both      # both, plus a comparison table

Needs ./scripts/serve.sh running (the fine-tuned model). Writes results/app_eval_{mode}.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from copilot.checks import CITATION, is_heading  # noqa: E402
from copilot.extract import extract_clauses  # noqa: E402
from copilot.llm import LLM  # noqa: E402
from copilot.pdf import load_pdf  # noqa: E402
from copilot.qa import answer_question  # noqa: E402
from copilot.rag import ContractIndex, MemoryStore  # noqa: E402


def norm(s: str) -> str:
    return " ".join(s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"').lower().split())


def cuad_types(title_part: str) -> set[str]:
    data = json.load(open(ROOT / "data/raw/cuad/CUAD_v1/CUAD_v1.json"))["data"]
    contract = next(c for c in data if title_part.lower() in c["title"].lower())
    return {qa["id"].split("__")[-1] for qa in contract["paragraphs"][0]["qas"] if qa["answers"]}


def grade_question(case: dict, result: dict) -> dict:
    a = norm(result["answer"])
    must_ok = all(any(norm(p) in a for p in group) for group in case["must"])
    must_not_ok = not any(norm(p) in a for p in case.get("must_not", []))
    cited = [int(n) for n in CITATION.findall(result["answer"])]
    cite_ok = None if "pages" not in case else any(p in case["pages"] for p in cited)
    return {"q": case["q"], "correct": must_ok and must_not_ok, "cites_right_page": cite_ok,
            "answer": result["answer"], "self_check": result.get("self_check")}


def evaluate(doc_case: dict, llm, self_correct: bool) -> dict:
    path = ROOT / doc_case["file"]
    doc = load_pdf(path.read_bytes(), path.name)

    t0 = time.time()
    clauses, stats = extract_clauses(doc, llm, self_correct=self_correct)
    extract_s = time.time() - t0

    found = {}
    for c in clauses:
        found.setdefault(c.category, []).append(c)
    expect = []
    for e in doc_case["expect_clauses"]:
        hit = any(norm(e["contains"]) in norm(c.text) and c.verified
                  for cat in e["categories"] for c in found.get(cat, []))
        expect.append({**e, "found": hit})
    forbidden = [cat for cat in doc_case.get("forbid_categories", []) if cat in found]
    wrong_type = [f"{c.category}: {f['contains']}" for f in doc_case.get("forbid_clauses", [])
                  for cat in f["categories"] for c in found.get(cat, []) if norm(f["contains"]) in norm(c.text)]
    headings = [{"category": c.category, "text": c.text} for c in clauses if is_heading(c.category, c.text)]

    cuad = None
    if "cuad_title_contains" in doc_case:
        gold, got = cuad_types(doc_case["cuad_title_contains"]), set(found)
        cuad = {"lawyer_types": len(gold), "found": len(gold & got), "extra_types": sorted(got - gold),
                "missed_types": sorted(gold - got)}

    index = ContractIndex(doc_case["id"], doc, MemoryStore())
    if self_correct:
        index.set_clauses(clauses)
    t0 = time.time()
    questions = [grade_question(q, answer_question(llm, index, q["q"], self_correct=self_correct))
                 for q in doc_case["questions"]]
    qa_s = time.time() - t0

    return {"id": doc_case["id"], "stats": stats, "extract_seconds": round(extract_s, 1),
            "qa_seconds": round(qa_s, 1), "expected_clauses": expect, "forbidden_found": forbidden, "wrong_type_found": wrong_type,
            "heading_clauses": headings, "cuad": cuad, "questions": questions}


def summarize(docs: list[dict]) -> dict:
    exp = [e for d in docs for e in d["expected_clauses"]]
    qs = [q for d in docs for q in d["questions"]]
    cites = [q["cites_right_page"] for q in qs if q["cites_right_page"] is not None]
    return {
        "expected_clauses_found": f'{sum(e["found"] for e in exp)}/{len(exp)}',
        "forbidden_types_found": sum(len(d["forbidden_found"]) for d in docs),
        "known_wrong_type_clauses": sum(len(d["wrong_type_found"]) for d in docs),
        "hidden_by_type_check": sum(d["stats"].get("hidden_by_type_check", 0) for d in docs),
        "heading_clauses": sum(len(d["heading_clauses"]) for d in docs),
        "unverified_quotes": sum(d["stats"]["unverified"] for d in docs),
        "invalid_json_chunks": sum(d["stats"]["invalid_json_chunks"] for d in docs),
        "questions_correct": f'{sum(q["correct"] for q in qs)}/{len(qs)}',
        "citations_right_page": f"{sum(cites)}/{len(cites)}",
        "questions_self_corrected": sum(bool(q["self_check"] and q["self_check"]["corrected"]) for q in qs),
        "extract_seconds": round(sum(d["extract_seconds"] for d in docs), 1),
        "qa_seconds": round(sum(d["qa_seconds"] for d in docs), 1),
    }


def run(mode: str, cases: dict, llm) -> dict:
    docs = []
    for case in cases["documents"]:
        print(f"[{mode}] {case['id']} ...", flush=True)
        docs.append(evaluate(case, llm, self_correct=(mode == "after")))
        for q in docs[-1]["questions"]:
            mark = "OK " if q["correct"] else "BAD"
            print(f"   {mark} {q['q']}\n       -> {q['answer'][:220]!r}", flush=True)
    out = {"mode": mode, "summary": summarize(docs), "documents": docs}
    (ROOT / "results" / f"app_eval_{mode}.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["before", "after", "both"], default="both")
    p.add_argument("--cases", default=str(ROOT / "eval/app_cases.json"))
    args = p.parse_args()
    cases = json.load(open(args.cases))
    llm = LLM()
    if not llm.healthy():
        sys.exit("Model server is not running: start ./scripts/serve.sh first.")

    modes = ["before", "after"] if args.mode == "both" else [args.mode]
    results = {m: run(m, cases, llm) for m in modes}

    print("\n===== summary =====")
    keys = list(next(iter(results.values()))["summary"])
    print(f"{'metric':28s}" + "".join(f"{m:>12s}" for m in modes))
    for k in keys:
        print(f"{k:28s}" + "".join(f"{str(results[m]['summary'][k]):>12s}" for m in modes))


if __name__ == "__main__":
    main()
