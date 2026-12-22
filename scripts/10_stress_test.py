"""Stress test: find NEW kinds of mistakes on contracts nobody has labelled yet.

1. Fetch recent contracts from SEC EDGAR full-text search: one per contract type
   (first EX-10 exhibit that is a full agreement, not an amendment).
2. Turn each into a PDF (PyMuPDF renders the HTML), as a user would upload it.
3. Run the whole app: PDF cleaning, self-correcting extraction, index, standard questions.
4. Run health checks that need no answer key, and list anything suspicious:
   - PDF text:   lines that look broken mid-sentence after cleaning
   - extraction: invalid JSON, unverified quotes, many clauses doubted by the type check
   - Q&A:        answers with names missing from their sources, missing citations
   - consistency: the extractor found a clause type but Q&A says it is not in the contract
                 (or the reverse); Q&A party names vs extracted Parties
Each flag is something to look at, not proof of an error. New kinds of flags are how new
kinds of mistakes are found before users find them.

    python scripts/10_stress_test.py              # needs ./scripts/serve.sh running
Writes results/stress_report.json. Downloads go to data/raw/stress/ (not in git).
"""
import json
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from copilot.checks import CITATION, check_answer  # noqa: E402
from copilot.extract import extract_clauses  # noqa: E402
from copilot.llm import LLM  # noqa: E402
from copilot.pdf import END_OF_SENTENCE, load_pdf  # noqa: E402
from copilot.qa import answer_question  # noqa: E402
from copilot.rag import ContractIndex, MemoryStore  # noqa: E402

OUT = ROOT / "data/raw/stress"
HEADERS = {"User-Agent": "contract-risk-copilot research script admin@example.com"}   # SEC asks for a UA
CONTRACT_TYPES = ["license agreement", "supply agreement", "services agreement", "lease agreement",
                  "distribution agreement", "manufacturing agreement", "consulting agreement",
                  "collaboration agreement"]
PROBES = {   # question -> clause type that should hold the answer (None = no check)
    "Who are the parties?": "Parties",
    "Which law governs this agreement?": "Governing Law",
    "What is the liability cap?": "Cap On Liability",
    "Can either party terminate the agreement for convenience?": "Termination For Convenience",
}


def search(phrase: str) -> list[dict]:
    q = httpx.QueryParams({"q": f'"this {phrase}" "governing law"', "dateRange": "custom",
                           "startdt": "2025-01-01", "enddt": "2026-12-31", "forms": "8-K,10-Q,10-K"})
    r = httpx.get(f"https://efts.sec.gov/LATEST/search-index?{q}", headers=HEADERS, timeout=30)
    hits = r.json().get("hits", {}).get("hits", []) if r.status_code == 200 else []
    if not hits:
        print(f"  EDGAR search for {phrase!r} returned nothing (HTTP {r.status_code}); skipping")
    return [h for h in hits if h["_source"].get("file_type", "").startswith("EX-10")]


def fetch(hit: dict) -> tuple[str, str] | None:
    adsh, filename = hit["_id"].split(":")
    cik = hit["_source"]["ciks"][0].lstrip("0")
    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{adsh.replace('-', '')}/{filename}"
    time.sleep(0.3)                                              # stay far below SEC's 10 requests/s
    r = httpx.get(url, headers=HEADERS, timeout=60)
    return (url, r.text) if r.status_code == 200 else None


def plain(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).replace("&#160;", " ")


def is_full_agreement(html: str) -> bool:
    head = plain(html)[:3000].upper()
    return 30_000 <= len(plain(html)) <= 250_000 and "AGREEMENT" in head and not re.search(
        r"\b(AMENDMENT|ADDENDUM|AMENDED AND RESTATED)\b", head[:1500])


def to_pdf(html: str, path: Path) -> None:
    import pymupdf
    story = pymupdf.Story(html=html)
    writer = pymupdf.DocumentWriter(str(path))
    page = pymupdf.paper_rect("letter")
    more = 1
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(page + (54, 54, -54, -54))
        story.draw(device)
        writer.end_page()
    writer.close()


def saved() -> list[dict]:
    """Contracts already downloaded: reuse them so a rerun needs no network and tests the same files."""
    if (OUT / "sources.json").exists():
        docs = json.loads((OUT / "sources.json").read_text())
    else:   # downloaded before the manifest existed: the kind is the end of the file name
        docs = [{"kind": k, "url": None, "pdf": str(pdf), "company": pdf.stem.removesuffix("_" + k.replace(" ", "_"))}
                for pdf in sorted(OUT.glob("*.pdf")) for k in CONTRACT_TYPES if pdf.stem.endswith(k.replace(" ", "_"))]
    return [{**d, "pdf": Path(d["pdf"])} for d in docs if Path(d["pdf"]).exists()]


def collect(refresh: bool = False) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    if not refresh and (docs := saved()):
        return docs
    docs = []
    for kind in CONTRACT_TYPES:
        for hit in search(kind)[:15]:
            got = fetch(hit)
            if got and is_full_agreement(got[1]):
                name = re.sub(r"[^a-z0-9]+", "_", f"{hit['_source']['display_names'][0][:30]}_{kind}".lower())
                pdf = OUT / f"{name}.pdf"
                if not pdf.exists():
                    to_pdf(got[1], pdf)
                docs.append({"kind": kind, "url": got[0], "pdf": pdf, "company": hit["_source"]["display_names"][0]})
                break
    (OUT / "sources.json").write_text(json.dumps([{**d, "pdf": str(d["pdf"])} for d in docs], indent=1))
    return docs


def broken_lines(text: str) -> list[str]:
    """Lines that end mid-sentence while the next line continues it: a missed join."""
    lines = text.split("\n")
    out = []
    for a, b in zip(lines, lines[1:]):
        a, b = a.strip(), b.strip()
        if len(a) >= 60 and a[-1] not in END_OF_SENTENCE + ")]\u201d\"" and b and (b[0].islower() or a[-1] in ",-("):
            out.append(f"{a[-50:]} | {b[:40]}")
    return out


def check_document(doc_info: dict, llm) -> dict:
    doc = load_pdf(doc_info["pdf"].read_bytes(), doc_info["pdf"].name)
    clauses, stats = extract_clauses(doc, llm)
    found = {c.category for c in clauses}
    index = ContractIndex(doc_info["pdf"].stem, doc, MemoryStore())
    index.set_clauses(clauses)

    flags, probes = [], []
    if stats["invalid_json_chunks"]:
        flags.append(f"{stats['invalid_json_chunks']} chunk(s) still invalid JSON after retries")
    if stats["unverified"]:
        flags.append(f"{stats['unverified']} quote(s) not found in the PDF")
    checked = stats["clauses"] + stats["hidden_by_type_check"]
    if checked and stats["hidden_by_type_check"] / checked > 0.3:
        flags.append(f"type check hid {stats['hidden_by_type_check']}/{checked} clauses (unusual document?)")
    broken = broken_lines(doc.text)
    if len(broken) > 3:
        flags.append(f"{len(broken)} lines look broken mid-sentence, e.g. {broken[0]!r}")

    for question, clause_type in PROBES.items():
        out = answer_question(llm, index, question)
        c = check_answer(out["answer"], out["sources"])
        probes.append({"q": question, "answer": out["answer"], "corrected": out["self_check"]["corrected"],
                       "extracted": [c.text[:200] for c in clauses if c.category == clause_type][:3]})
        if "not found in the sources above" in out["answer"]:
            flags.append(f"{question!r}: answer still has unsupported words after self-correction")
        if not c["not_found"] and not CITATION.search(out["answer"]):
            flags.append(f"{question!r}: no page citation")
        if clause_type and clause_type in found and c["not_found"] and clause_type != "Cap On Liability":
            shown = "Review: the clause extractor" in out["answer"]
            flags.append(f"{question!r}: extractor found {clause_type} but Q&A says it is not stated"
                         + (" (the extractor's clause is shown for review)" if shown else ""))
        if clause_type and clause_type not in found and not c["not_found"] and clause_type == "Governing Law":
            flags.append(f"{question!r}: Q&A answered but the extractor found no {clause_type} clause")
        if clause_type == "Parties":
            names = {c.text for c in clauses if c.category == "Parties" and len(c.text) > 3
                     and re.search(r"\b(Inc|LLC|Ltd|Limited|Corporation|Corp|plc|GmbH|N\.V\.|B\.V\.|S\.A\.|AG|LP)\b", c.text)}
            missing = [n for n in names if n.lower().rstrip(".,") not in out["answer"].lower()]
            if missing:
                flags.append(f"Parties answer leaves out extracted part(ies): {missing[:3]}")

    return {"kind": doc_info["kind"], "company": doc_info["company"], "url": doc_info["url"],
            "pages": len(doc.page_starts),
            "stats": {k: v for k, v in stats.items() if k != "hidden"},
            "clause_types": sorted(found), "probes": probes, "flags": flags,
            "unverified": [{"category": c.category, "text": c.text[:300]} for c in clauses if not c.verified]}


def main():
    llm = LLM()
    if not llm.healthy():
        sys.exit("Model server is not running: start ./scripts/serve.sh first.")
    docs = collect(refresh="--refresh" in sys.argv)
    print(f"collected {len(docs)} contracts")
    report = []
    for d in docs:
        t0 = time.time()
        r = check_document(d, llm)
        r["seconds"] = round(time.time() - t0, 1)
        report.append(r)
        print(f"\n== {r['kind']}: {r['company'][:50]} ({r['pages']} pages, {r['seconds']} s)")
        print(f"   clauses {r['stats']['clauses']} | headings dropped {r['stats']['dropped_headings']} | "
              f"relabelled {r['stats']['relabelled_by_type_check']} | hidden {r['stats']['hidden_by_type_check']} | "
              f"unverified {r['stats']['unverified']}")
        for f in r["flags"] or ["no flags"]:
            print("   FLAG" if r["flags"] else "  ", f)
    (ROOT / "results/stress_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\n{sum(len(r['flags']) for r in report)} flags on {len(report)} contracts -> results/stress_report.json")


if __name__ == "__main__":
    main()
