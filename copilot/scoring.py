"""Scoring helpers, shared by the baseline (Step 4b) and the fine-tuned model (Step 6).

How we decide if a predicted passage is "correct":
  same clause type AND at least 50% word overlap (Jaccard) with a correct passage.
"""
import json
import re

MATCH_THRESHOLD = 0.5


def parse_answer(text: str):
    """Turn the model's raw answer into {clause type: [passages]}.
    Returns None if the answer is not valid JSON."""
    text = text.strip()
    if text.startswith("```"):                          # remove ```json ... ``` wrappers
        text = text.strip("`").removeprefix("json").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    clean = {}
    for clause_type, passages in data.items():
        if isinstance(passages, str):                    # a single string -> list of one
            passages = [passages]
        if not isinstance(passages, list):
            continue
        passages = [p for p in passages if isinstance(p, str) and p.strip()]
        if passages:                                     # drop empty lists
            clean[clause_type] = passages
    return clean


def jaccard(a: str, b: str) -> float:
    """Word overlap between two texts: shared words / all words (0.0 to 1.0)."""
    wa = set(re.findall(r"\w+", a.lower()))
    wb = set(re.findall(r"\w+", b.lower()))
    if not wa and not wb:
        return 1.0
    return len(wa & wb) / len(wa | wb)


def match_passages(correct: list, predicted: list):
    """Pair up predicted and correct passages (best overlaps first, each used once).
    Returns (true positives, false positives, false negatives)."""
    pairs = sorted(
        ((jaccard(c, p), ci, pi) for ci, c in enumerate(correct) for pi, p in enumerate(predicted)),
        reverse=True,
    )
    used_c, used_p = set(), set()
    for overlap, ci, pi in pairs:
        if overlap < MATCH_THRESHOLD:
            break
        if ci in used_c or pi in used_p:
            continue
        used_c.add(ci)
        used_p.add(pi)
    tp = len(used_c)
    return tp, len(predicted) - tp, len(correct) - tp


def score_example(correct: dict, predicted, excerpt: str) -> dict:
    """Score one flashcard."""
    result = {"valid_json": predicted is not None, "per_type": {}, "n_pred": 0, "grounded": 0}
    if predicted is None:              # unreadable answer counts as "found nothing"
        predicted = {}
    for clause_type in set(correct) | set(predicted):
        result["per_type"][clause_type] = match_passages(
            correct.get(clause_type, []), predicted.get(clause_type, []))

    flat_excerpt = " ".join(excerpt.split())
    for passages in predicted.values():
        for p in passages:
            result["n_pred"] += 1
            result["grounded"] += " ".join(p.split()) in flat_excerpt   # copied word for word?
    return result


def summarize(results: list, corrects: list) -> dict:
    """Add up all flashcards into the final numbers."""
    tp = fp = fn = 0
    per_type = {}
    for r in results:
        for clause_type, (a, b, c) in r["per_type"].items():
            tp, fp, fn = tp + a, fp + b, fn + c
            counts = per_type.setdefault(clause_type, [0, 0, 0])
            counts[0] += a
            counts[1] += b
            counts[2] += c

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    empty = [r for r, c in zip(results, corrects) if not c]          # flashcards whose answer is {}
    empty_ok = sum(r["valid_json"] and r["n_pred"] == 0 for r in empty)
    n_pred = sum(r["n_pred"] for r in results)

    return {
        "examples": len(results),
        "json_valid": sum(r["valid_json"] for r in results) / len(results),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "fp": fp, "fn": fn,
        "empty_correct": empty_ok / len(empty) if empty else None,
        "grounded": sum(r["grounded"] for r in results) / n_pred if n_pred else None,
        "per_type": per_type,
    }