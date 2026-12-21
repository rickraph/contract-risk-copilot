"""Risk judgement. CUAD only tells us WHERE a clause type is discussed, not whether it is
risky, so this layer applies explicit, reviewable rules on top of extraction."""
import re

HIGH = {
    "Uncapped Liability": "Liability may be unlimited for at least one party.",
    "Liquidated Damages": "Fixed damages are payable on breach, regardless of actual loss.",
    "Non-Compete": "Restricts the business from competing.",
    "Exclusivity": "Exclusive dealing limits who else you can work with.",
    "Change Of Control": "Rights change (often termination) if a party is acquired.",
    "Most Favored Nation": "You must match better terms given to anyone else.",
    "Ip Ownership Assignment": "Intellectual property is transferred to the other party.",
    "Covenant Not To Sue": "A party gives up the right to sue on certain claims.",
}
MEDIUM = {
    "Renewal Term": "The contract renews; check whether renewal is automatic.",
    "Notice Period To Terminate Renewal": "A notice deadline applies to stop renewal.",
    "Termination For Convenience": "A party can terminate without cause.",
    "Minimum Commitment": "A minimum purchase or payment is required.",
    "Volume Restriction": "Usage or volume is capped.",
    "Price Restrictions": "Price changes are restricted.",
    "Anti-Assignment": "The contract cannot be transferred without consent.",
    "Rofr/Rofo/Rofn": "The other party has a right of first refusal/offer/negotiation.",
    "No-Solicit Of Customers": "Restricts approaching the other party's customers.",
    "No-Solicit Of Employees": "Restricts hiring the other party's employees.",
    "Non-Disparagement": "Restricts negative statements about the other party.",
    "Audit Rights": "The other party can audit your books or systems.",
    "Revenue/Profit Sharing": "Revenue or profit must be shared.",
    "Irrevocable Or Perpetual License": "A license cannot be revoked or never ends.",
    "Joint Ip Ownership": "IP is jointly owned, which complicates use and licensing.",
    "Third Party Beneficiary": "Someone outside the contract can enforce it.",
}
CAP_WORDS = re.compile(r"\b(limited to|shall not exceed|not to exceed|in no event|cap|maximum aggregate)\b", re.I)


def assess(clauses: list) -> list[dict]:
    by_cat: dict[str, list] = {}
    for c in clauses:
        by_cat.setdefault(c.category, []).append(c)

    flags = []
    for cat, items in by_cat.items():
        level = "high" if cat in HIGH else "medium" if cat in MEDIUM else None
        if level is None:
            continue
        reason = HIGH.get(cat) or MEDIUM[cat]
        needs_review = level == "high" or any(not c.verified for c in items)
        if cat == "Uncapped Liability" and all(CAP_WORDS.search(c.text) for c in items):
            # CUAD labels the liability passage, which often actually sets a cap.
            level, needs_review = "medium", True
            reason = "Flagged as uncapped liability, but the text mentions a limit; a lawyer should confirm."
        flags.append({
            "category": cat, "level": level, "reason": reason, "needs_review": needs_review,
            "evidence": [{"text": c.text, "page": c.page, "verified": c.verified} for c in items],
        })

    if "Cap On Liability" not in by_cat and "Uncapped Liability" not in by_cat:
        flags.append({"category": "Cap On Liability", "level": "high", "needs_review": True,
                      "reason": "No limitation-of-liability clause was found.", "evidence": []})

    order = {"high": 0, "medium": 1}
    flags.sort(key=lambda f: (order[f["level"]], f["category"]))
    return flags
