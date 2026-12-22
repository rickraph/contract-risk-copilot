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


def test_type_check_hides_doubtful_clauses_but_keeps_them_visible(monkeypatch):
    from copilot import verifier
    monkeypatch.setattr(verifier, "confidence", lambda cat, text: 0.01 if cat == "Non-Compete" else 0.9)
    monkeypatch.setattr(verifier, "threshold", lambda: 0.27)
    doc = Document(text=CONTRACT, page_starts=[0])
    clauses, stats = extract_clauses(doc, FakeLLM())
    assert "Non-Compete" not in {c.category for c in clauses}
    assert stats["hidden_by_type_check"] == 1
    assert stats["hidden"][0]["category"] == "Non-Compete" and stats["hidden"][0]["type_confidence"] == 0.01


def test_type_check_relabels_when_sure_of_another_type(monkeypatch):
    from copilot import verifier
    monkeypatch.setattr(verifier, "confidence", lambda cat, text: 0.05 if cat == "Non-Compete" else 0.9)
    monkeypatch.setattr(verifier, "threshold", lambda: 0.27)
    monkeypatch.setattr(verifier, "best_other_type", lambda cat, text: ("Exclusivity", 0.99))
    clauses, stats = extract_clauses(Document(text=CONTRACT, page_starts=[0]), FakeLLM())
    moved = [c for c in clauses if c.relabelled_from == "Non-Compete"]
    assert len(moved) == 1 and moved[0].category == "Exclusivity"
    assert stats["relabelled_by_type_check"] == 1 and stats["hidden_by_type_check"] == 0


def test_missing_dates_are_filled_from_the_preamble():
    text = ("SUPPLY AGREEMENT. This Agreement is entered into as of April 2, 2026, and made effective as of "
            "April 1, 2026 (Effective Date) between A Inc. and B Ltd. ") + CONTRACT
    clauses, stats = extract_clauses(Document(text=text, page_starts=[0]), FakeLLM())
    dates = {c.category: c.text for c in clauses if "Date" in c.category}
    assert dates == {"Agreement Date": "April 2, 2026", "Effective Date": "April 1, 2026"}
    assert stats["dates_filled_by_rule"] == 2
