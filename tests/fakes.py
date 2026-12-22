import json


class FakeLLM:
    """Pretends to be the fine-tuned model: 'finds' a few clause types by keyword."""
    RULES = {"governed by": "Governing Law", "shall not exceed": "Cap On Liability",
             "automatically renew": "Renewal Term", "shall not compete": "Non-Compete"}

    def __init__(self):
        self.calls = []

    def chat(self, messages, adapter_scale=1.0, max_tokens=1024, temperature=0.0):
        self.calls.append(adapter_scale)
        text = messages[-1]["content"]
        if adapter_scale == 0.0:                       # Q&A mode
            return "The contract is governed by the laws of Delaware [p. 1]."
        excerpt = text.split("Excerpt:\n", 1)[1]
        found = {}
        for sentence in excerpt.split(". "):
            for key, cat in self.RULES.items():
                if key in sentence:
                    found.setdefault(cat, []).append(sentence.strip().rstrip("."))
        return json.dumps(found)

    def healthy(self):
        return True


CONTRACT = (
    "MASTER SERVICES AGREEMENT. This Agreement shall be governed by the laws of Delaware. "
    "The term shall automatically renew for successive one-year periods. "
    "Supplier shall not compete with Customer in India during the term. "
    "In no event shall total liability shall not exceed the fees paid in the prior twelve months. "
) * 3
