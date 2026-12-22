from copilot.qa import answer_question

PASSAGES = [
    {"text": "Cover page. Table of contents.", "page": 1, "start": 0, "end": 30},
    {"text": "This Agreement is entered into by and between argenx BV (\u201cLicensor\u201d) and "
             "Zai Auto Immune (Hong Kong) Limited (\u201cLicensee\u201d).", "page": 1, "start": 30, "end": 160},
    {"text": "Licensee shall pay the Additional Milestone Payment.", "page": 3, "start": 160, "end": 220},
]


class FakeIndex:
    """First search finds only the milestone passage; the clause hint finds the parties."""
    def __init__(self):
        self.queries = []

    def retrieve(self, query, preamble="detect"):
        self.queries.append(query)
        return [PASSAGES[2], PASSAGES[0]]

    def clause_types(self):
        return ["Parties", "Revenue/Profit Sharing"]

    def passages_for(self, categories, per_type=2):
        return [PASSAGES[1]] if "Parties" in categories else []


class ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def chat(self, messages, adapter_scale=0.0, max_tokens=512, temperature=0.0):
        self.prompts.append(messages[-1]["content"])
        return self.replies.pop(0)


def test_unsupported_answer_triggers_a_second_search_and_is_fixed():
    llm = ScriptedLLM([
        "The Licensor is Zai Lab Limited.",                                        # not in sources
        '{"query": "entered into by and between", "clause_types": ["Parties"]}',   # rewrite
        "The parties are argenx BV (Licensor) and Zai Auto Immune (Hong Kong) Limited (Licensee) [p. 1].",
    ])
    index = FakeIndex()
    out = answer_question(llm, index, "Who are the parties?")
    assert out["answer"].startswith("The parties are argenx BV")
    assert out["self_check"] == {"attempts": 2, "searches": ["Who are the parties?", "entered into by and between"],
                                 "corrected": True}
    assert index.queries == ["Who are the parties?", "entered into by and between"]


def test_supported_answer_is_accepted_first_time():
    llm = ScriptedLLM(["Licensee shall pay the Additional Milestone Payment [p. 3]."])
    out = answer_question(llm, FakeIndex(), "What must the licensee pay?")
    assert out["self_check"]["attempts"] == 1 and not out["self_check"]["corrected"]


def test_gives_up_honestly_after_max_attempts():
    llm = ScriptedLLM(["It is Acme Corp.", '{"query": "a"}', "It is Acme Corp.", '{"query": "b"}', "It is Acme Corp."])
    out = answer_question(llm, FakeIndex(), "Who is the guarantor?")
    assert out["self_check"]["attempts"] == 3
    assert 'not found in the sources above: "acme", "corp"' in out["answer"]


def test_single_pass_mode_does_not_check():
    llm = ScriptedLLM(["The Licensor is Zai Lab Limited."])
    out = answer_question(llm, FakeIndex(), "Who are the parties?", self_correct=False)
    assert out["answer"] == "The Licensor is Zai Lab Limited." and out["self_check"] is None


def test_stops_when_the_rewrite_repeats_an_earlier_search():
    llm = ScriptedLLM(["The retrieved text does not state the cap.", '{"query": "liability cap"}',
                       "The retrieved text does not state the cap.", '{"query": "liability cap"}'])
    out = answer_question(llm, FakeIndex(), "What is the liability cap?")
    assert out["self_check"]["searches"] == ["What is the liability cap?", "liability cap"]
    assert llm.replies == []


def test_question_naming_a_clause_type_gets_its_definition_and_clauses():
    llm = ScriptedLLM(["Licensee shall pay the Additional Milestone Payment [p. 3]."])
    index = FakeIndex()
    index.clause_types = lambda: ["Termination For Convenience"]
    index.passages_for = lambda cats, per_type=2: [PASSAGES[2]] if cats == ["Termination For Convenience"] else []
    out = answer_question(llm, index, "Can either party terminate for convenience?")
    assert "Termination For Convenience: Can a party terminate this contract without cause" in llm.prompts[0]
    assert out["sources"][0] == {"text": PASSAGES[2]["text"], "page": 3}      # the extractor's clause comes first


def test_not_stated_answer_shows_the_extractors_clause_for_review():
    not_stated = "The retrieved text does not state whether either party can terminate for convenience."
    llm = ScriptedLLM([not_stated, '{"query": "terminate without cause"}', not_stated,
                       '{"query": "terminate on notice"}', not_stated])
    index = FakeIndex()
    index.clauses_of = lambda t: ([{"text": "Either party may terminate this Agreement without cause upon 90 days' notice.",
                                    "page": 3}] if t == "Termination For Convenience" else [])
    out = answer_question(llm, index, "Can either party terminate for convenience?")
    assert out["answer"].endswith('tagged this as Termination For Convenience: "Either party may terminate this '
                                  "Agreement without cause upon 90 days' notice.\" [p. 3]. "
                                  "Check whether it answers the question.")
