from copilot.extract import extract_clauses, locate
from copilot.graph import build_graph
from copilot.pdf import Document, load_text
from copilot.risk import assess
from fakes import CONTRACT, FakeLLM


def test_extract_dedups_and_locates_pages():
    doc = Document(text=CONTRACT, page_starts=[0, len(CONTRACT) // 2])
    clauses, stats = extract_clauses(doc, FakeLLM(), workers=1)
    cats = {c.category for c in clauses}
    assert cats == {"Governing Law", "Renewal Term", "Non-Compete", "Cap On Liability"}
    assert len(clauses) == 4                        # repeated sentences collapse to one each
    assert all(c.verified and c.page == 1 for c in clauses)


def test_locate_is_whitespace_insensitive():
    text = "Intro.\nThis   Agreement shall\nbe governed by X."
    assert locate("This Agreement shall be governed by X.", text, 0, len(text)) is not None


def test_risk_flags():
    doc = load_text(CONTRACT)
    clauses, _ = extract_clauses(doc, FakeLLM(), workers=1)
    flags = {f["category"]: f for f in assess(clauses)}
    assert flags["Non-Compete"]["level"] == "high"
    assert flags["Renewal Term"]["level"] == "medium"
    assert "Cap On Liability" not in flags          # a cap exists, so no "missing cap" flag


def test_missing_cap_is_flagged():
    flags = assess([])
    assert flags[0]["category"] == "Cap On Liability" and flags[0]["level"] == "high"


def test_graph_routes_high_risk_to_review():
    queue = []
    out = build_graph(FakeLLM(), queue).invoke({"doc": load_text(CONTRACT, "msa.txt")})
    assert out["report"]["high_risk"] >= 1
    assert queue and all(item["document"] == "msa.txt" for item in queue)


def test_locate_accepts_straight_quotes_for_curly_ones():
    text = "Intro.\nLicensee shall pay [***] (the \u201cMilestone\u201d) to Licensor\u2019s account."
    i = locate('Licensee shall pay [***] (the "Milestone") to Licensor\'s account.', text, 0, len(text))
    assert i == text.index("Licensee")
    assert locate("Licensee shall pay nothing.", text, 0, len(text)) is None
