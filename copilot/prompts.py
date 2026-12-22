"""Prompts. EXTRACTION prompt must stay identical to scripts/03c_build_sft_dataset.py,
because that is the exact text the model was fine-tuned on (tests/test_prompts.py checks this)."""

CATEGORIES = [
    "Document Name", "Parties", "Agreement Date", "Effective Date", "Expiration Date",
    "Renewal Term", "Notice Period To Terminate Renewal", "Governing Law", "Most Favored Nation",
    "Non-Compete", "Exclusivity", "No-Solicit Of Customers", "Competitive Restriction Exception",
    "No-Solicit Of Employees", "Non-Disparagement", "Termination For Convenience", "Rofr/Rofo/Rofn",
    "Change Of Control", "Anti-Assignment", "Revenue/Profit Sharing", "Price Restrictions",
    "Minimum Commitment", "Volume Restriction", "Ip Ownership Assignment", "Joint Ip Ownership",
    "License Grant", "Non-Transferable License", "Affiliate License-Licensor",
    "Affiliate License-Licensee", "Unlimited/All-You-Can-Eat-License",
    "Irrevocable Or Perpetual License", "Source Code Escrow", "Post-Termination Services",
    "Audit Rights", "Uncapped Liability", "Cap On Liability", "Liquidated Damages",
    "Warranty Duration", "Insurance", "Covenant Not To Sue", "Third Party Beneficiary",
]

SYSTEM = "You are a contract analyst. You extract clauses from commercial contracts exactly as written."

INSTRUCTION = (
    "Below is an excerpt from a commercial contract. "
    "Find every passage that belongs to one of these clause types:\n"
    + "\n".join(f"- {c}" for c in CATEGORIES)
    + "\n\nRules:\n"
    "- Copy each passage word for word from the excerpt. Do not paraphrase.\n"
    "- Answer with a JSON object mapping clause type to a list of passages.\n"
    "- Leave out clause types that are not present. If none are present, answer {}.\n\n"
    "Excerpt:\n"
)


def extraction_messages(excerpt: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": INSTRUCTION + excerpt}]


QA_SYSTEM = (
    "You answer questions about a contract using ONLY the excerpts provided. Rules:\n"
    "1. Use only facts written in the excerpts. Never guess or fill in missing details.\n"
    "2. Use names exactly as written. When the contract defines a role in quotes, such as "
    'Acme Inc. (\u201cLicensor\u201d), give the name together with the role: Acme Inc. (Licensor).\n'
    "3. Cite each fact with the page of its excerpt, like [p. 4].\n"
    "4. If the excerpts do not contain the answer, or only part of it, say what is missing: "
    "\"The retrieved text does not state ...\". Do not answer from general knowledge.\n"
    "5. Contracts use many wordings for the same legal idea. When a definition of a legal term is "
    "given, decide from the meaning, not the exact words: \"without cause\" or \"for any reason\" on "
    "notice is termination for convenience.\n"
    "6. Say which party holds each right or duty. Write \"either party\" only if the text gives it to both.\n"
    "Keep the answer short."
)


def qa_messages(question: str, passages: list[dict], terms: dict[str, str] | None = None) -> list[dict]:
    context = "\n\n".join(f"Excerpt {i + 1} (page {p['page']}):\n{p['text']}" for i, p in enumerate(passages))
    glossary = "".join(f"\n- {name}: {meaning}" for name, meaning in (terms or {}).items())
    glossary = f"\n\nLegal terms in the question (what lawyers mean by them):{glossary}" if glossary else ""
    return [{"role": "system", "content": QA_SYSTEM},
            {"role": "user", "content": f"Excerpts:\n{context}{glossary}\n\nQuestion: {question}"}]
