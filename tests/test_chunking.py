from copilot.chunking import chunk_bounds


def test_covers_whole_text_with_overlap():
    text = ("This is a sentence. " * 50 + "\n") * 20
    b = chunk_bounds(text)
    assert b[0][0] == 0 and b[-1][1] == len(text)
    for (s1, e1), (s2, e2) in zip(b, b[1:]):
        assert s2 == e1 - 500 and e1 - s1 <= 3000


def test_short_and_empty():
    assert chunk_bounds("hello") == [(0, 5)]
    assert chunk_bounds("") == []
