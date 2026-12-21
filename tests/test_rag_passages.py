from copilot.rag import passage_bounds, sentence_spans

PARTIES = ('This Addendum No. 4 is entered into by and between argenx BV, a Belgian company '
           '(\u201cLicensor\u201d), and Zai Auto Immune (Hong Kong) Limited (\u201cLicensee\u201d).')


def _text(n=40):
    return " ".join(f"Sentence number {i} says something about the contract terms." for i in range(n))


def test_sentences_split_on_full_stops_and_lines():
    text = "First clause. Second clause.\nHeading\n(a) Third (\u201cX\u201d). Fourth."
    assert [text[s:e] for s, e in sentence_spans(text)] == [
        "First clause.", "Second clause.", "Heading", "(a) Third (\u201cX\u201d).", "Fourth."]


def test_passages_start_and_end_on_sentence_boundaries():
    text = _text() + " " + PARTIES + " " + _text()
    for s, e in passage_bounds(text, size=300, overlap=80):
        assert e - s <= 300
        assert text[s] == "S" or text[s:].startswith("This Addendum")    # never mid-word
        assert text[e - 1] in ".\u201d)"
    assert any(PARTIES in text[s:e] for s, e in passage_bounds(text, size=300, overlap=80))


def test_passages_overlap_and_cover_everything():
    text = _text()
    b = passage_bounds(text, size=300, overlap=150)
    assert b[0][0] == 0 and b[-1][1] == len(text)
    for (s1, e1), (s2, e2) in zip(b, b[1:]):
        assert s1 < s2 < e1 <= e2        # each passage repeats the end of the previous one


def test_very_long_sentence_is_cut_at_spaces():
    text = "word " * 500
    b = passage_bounds(text.strip(), size=300, overlap=0)
    assert all(e - s <= 300 for s, e in b)
    assert all(text[s] == "w" for s, e in b)


def test_headings_stay_with_the_clause_below_them():
    body = ("The aggregate liability of either party under this Agreement shall not exceed the amounts "
            "paid by Distributor during the twelve months preceding the claim.")
    text = _text(10) + "\n11.3.\u00a0Liability Cap.\n" + body + " " + _text(10)
    passages = [text[s:e] for s, e in passage_bounds(text, size=300, overlap=80)]
    assert not any(p.strip() in ("11.3.", "Liability Cap.", "11.3.\u00a0Liability Cap.") for p in passages)
    assert any("Liability Cap." in p and body in p for p in passages)
