from copilot.checks import check_answer, fix_citations, is_heading, snap_to_source

SOURCES = [
    {"text": "This Agreement is made by and between the Trustees of Princeton University (\u201cPrinceton\u201d) "
             "and BioNanomatrix LLC (\u201cBioNanomatrix\u201d).", "page": 6, "start": 0},
    {"text": "BioNanomatrix may terminate this Agreement at any time upon sixty (60) days written notice.",
     "page": 24, "start": 500},
]


def test_headings_are_detected_but_short_names_and_dates_are_not():
    assert is_heading("Audit Rights", "Books and Records; Audits")
    assert is_heading("Non-Compete", "2.3")
    assert not is_heading("Parties", "Princeton")
    assert not is_heading("Agreement Date", "January 7, 2004")
    assert not is_heading("Audit Rights", "Princeton may audit the books once in each calendar year.")


def test_snap_fixes_a_small_copying_mistake_only():
    text = "Intro. Joint Improvements shall be owned jointly by Princeton and BioNanomatrix and [***]. Next."
    s, e = snap_to_source("Joint Improvements shall be owned jointly by Princeton and Bionanomatrix and [***].",
                          text, 0, len(text))
    assert text[s:e] == "Joint Improvements shall be owned jointly by Princeton and BioNanomatrix and [***]."
    assert snap_to_source("Licensee shall pay all taxes on any amounts it receives under this.", text, 0,
                          len(text)) is None


def test_check_answer_flags_names_missing_from_sources():
    good = check_answer("The parties are Princeton University and BioNanomatrix LLC [p. 6].", SOURCES)
    assert good["ungrounded"] == [] and not good["not_found"] and good["cited_pages"] == [6]
    bad = check_answer("The licensor is Zai Lab Limited, with 30 days notice [p. 9].", SOURCES)
    assert set(bad["ungrounded"]) >= {"zai", "lab", "limited", "30"} and bad["bad_citations"] == [9]
    assert check_answer("The retrieved text does not state the liability cap.", SOURCES)["not_found"]


def test_fix_citations_drops_wrong_pages_and_adds_a_missing_one():
    text, changed = fix_citations("BioNanomatrix may terminate on sixty (60) days notice [p. 9].", SOURCES)
    assert changed and text == "BioNanomatrix may terminate on sixty (60) days notice. [p. 24]"
    text, changed = fix_citations("The parties are Princeton and BioNanomatrix [p. 6].", SOURCES)
    assert not changed


def test_short_names_snap_to_the_spelling_in_the_contract():
    text = "This Addendum is entered into by and between argenx BV, a Belgian company (\u201cLicensor\u201d)."
    s, e = snap_to_source("agenx BV", text, 0, len(text))
    assert text[s:e] == "argenx BV"
    assert snap_to_source("Acme Corp", text, 0, len(text)) is None


def test_citation_goes_to_the_passage_with_the_rare_words():
    sources = [{"text": "Each party shall keep Princeton and BioNanomatrix information confidential.", "page": 18},
               {"text": "Made between the Trustees of Princeton University and BioNanomatrix LLC.", "page": 6}]
    text, _ = fix_citations("The parties are Princeton University and BioNanomatrix LLC.", sources)
    assert text.endswith("[p. 6]")
