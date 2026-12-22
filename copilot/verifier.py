"""Clause-type verifier: a second model (TF-IDF + logistic regression, trained on CUAD's
lawyer-labelled clauses by scripts/09_train_clause_verifier.py) that scores how likely a
passage really is the clause type the LLM gave it.

The LLM and this model make different kinds of mistakes, so it can catch "right text, wrong
type" errors that quote checks cannot. Names, dates and titles are not scored.
If models/clause_verifier.joblib is missing, nothing is checked.
"""
import os
from functools import lru_cache
from pathlib import Path

from .checks import SHORT_ANSWER_TYPES

PATH = Path(os.environ.get("CLAUSE_VERIFIER", Path(__file__).resolve().parents[1] / "models/clause_verifier.joblib"))


@lru_cache(maxsize=1)
def _load():
    if not PATH.exists():
        return None
    import joblib
    bundle = joblib.load(PATH)
    bundle["index"] = {c: i for i, c in enumerate(bundle["classes"])}
    return bundle


def available() -> bool:
    return _load() is not None


def confidence(category: str, text: str) -> float | None:
    """Probability that `text` is a `category` clause, or None if this type is not checked."""
    m = _load()
    if m is None or category in SHORT_ANSWER_TYPES or category not in m["index"]:
        return None
    x = m["vectorizer"].transform([" ".join(text.split())])
    return float(m["classifier"].estimators_[m["index"][category]].predict_proba(x)[0, 1])


RELABEL_MIN = 0.95   # re-label only when another type is this likely (test set: 15 right, 7 wrong)


def best_other_type(category: str, text: str) -> tuple[str, float] | None:
    """The most likely clause type other than `category`, if it reaches RELABEL_MIN."""
    m = _load()
    if m is None:
        return None
    x = m["vectorizer"].transform([" ".join(text.split())])
    scores = {c: float(est.predict_proba(x)[0, 1]) for c, est in zip(m["classes"], m["classifier"].estimators_)}
    scores.pop(category, None)
    best = max(scores, key=scores.get)
    return (best, scores[best]) if scores[best] >= RELABEL_MIN else None


def threshold() -> float:
    m = _load()
    return m["threshold"] if m else 0.0
