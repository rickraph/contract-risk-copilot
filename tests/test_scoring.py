from copilot.scoring import jaccard, match_passages, parse_answer, score_example, summarize


def test_parse_valid_drops_empty_lists():
    assert parse_answer('{"Parties": [], "Governing Law": ["laws of New York"]}') == {"Governing Law": ["laws of New York"]}


def test_parse_handles_fences_and_garbage():
    assert parse_answer('```json\n{}\n```') == {}
    assert parse_answer('{"A": ["unterminated') is None
    assert parse_answer("no json here") is None


def test_jaccard():
    assert jaccard("Intellectual Property Agreement", "Exhibit 10.2 INTELLECTUAL PROPERTY AGREEMENT") == 0.5
    assert jaccard("a b", "c d") == 0.0


def test_each_passage_counts_once():
    # repeating one correct passage must not earn extra true positives
    assert match_passages(["the laws of New York"], ["the laws of New York"] * 3) == (1, 2, 0)


def test_invalid_json_means_all_missed():
    r = score_example({"Parties": ["Acme"]}, None, "Acme Inc.")
    assert r["per_type"]["Parties"] == (0, 0, 1) and not r["valid_json"]


def test_summary_numbers():
    rs = [score_example({"Parties": ["Acme"]}, {"Parties": ["Acme", "Beta"]}, "Acme and Beta"),
          score_example({}, {}, "nothing")]
    m = summarize(rs, [{"Parties": ["Acme"]}, {}])
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 0)
    assert m["precision"] == 0.5 and m["recall"] == 1.0
    assert m["empty_correct"] == 1.0 and m["grounded"] == 1.0
