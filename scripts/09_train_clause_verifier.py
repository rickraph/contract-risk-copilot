"""Train the clause-type verifier: a second, independent model that checks each clause the LLM
returns ("is this text really a <type> clause?").

Why: the fine-tuned LLM sometimes puts real contract text under the wrong type because of a
shared word ("exclusive contract terms" -> Exclusivity; "conflict between this Agreement and the
Quality Agreement" -> Governing Law). Quote checks cannot see that. A different kind of model,
trained on what lawyers actually labelled, has different blind spots.

Model: TF-IDF (words + word pairs) -> one logistic regression per clause type, trained on
  positives = every clause the lawyers labelled in the 408 TRAIN contracts
  negatives = other sentences of the same contracts that no lawyer labelled
Threshold: chosen on the VALIDATION predictions of the fine-tuned model (results/finetuned_*),
           judged once on the TEST predictions (results/test-served-q8-lora_*).
Names, dates and titles (checks.SHORT_ANSWER_TYPES) are not checked: too short to judge.

    python scripts/09_train_clause_verifier.py
Writes models/clause_verifier.joblib (not in git; rebuild with this script) and
eval/clause_verifier_report.json.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from copilot.checks import SHORT_ANSWER_TYPES  # noqa: E402
from copilot.prompts import CATEGORIES  # noqa: E402
from copilot.rag import sentence_spans  # noqa: E402
from copilot.scoring import MATCH_THRESHOLD, jaccard, parse_answer, score_example, summarize  # noqa: E402

SEED = 42
NEGATIVES_PER_CHUNK = 2
CHECKED = [c for c in CATEGORIES if c not in SHORT_ANSWER_TYPES]
MAX_TP_LOSS = 0.02          # the threshold may cost at most 2% of the model's correct answers on val


def flat(s: str) -> str:
    return " ".join(s.split())


def training_data():
    rng = random.Random(SEED)
    pos: dict[tuple, set] = defaultdict(set)      # (contract, start, end) -> types; one text, many labels
    texts: dict[tuple, str] = {}
    negs = []
    for line in open(ROOT / "data/processed/chunks_train.jsonl"):
        chunk = json.loads(line)
        for sp in chunk["spans"]:
            if sp["category"] in CHECKED:
                key = (chunk["contract"], chunk["char_start"] + sp["start"], chunk["char_start"] + sp["end"])
                pos[key].add(sp["category"])
                texts[key] = flat(sp["text"])
        labelled = [(sp["start"], sp["end"]) for sp in chunk["spans"]]
        sents = [(s, e) for s, e in sentence_spans(chunk["text"])
                 if 40 <= e - s <= 1500 and not any(s < le and ls < e for ls, le in labelled)]
        for s, e in rng.sample(sents, min(NEGATIVES_PER_CHUNK, len(sents))):
            negs.append(flat(chunk["text"][s:e]))
    X = [texts[k] for k in pos] + negs
    y = [sorted(pos[k]) for k in pos] + [[] for _ in negs]
    return X, y


def predicted_passages(path: Path):
    """Every passage the LLM returned for a checked type, with whether it matches a lawyer label."""
    rows = []
    for line in open(path):
        r = json.loads(line)
        gold = r.get("correct", r.get("gold"))
        pred = parse_answer(r["raw_answer"]) or {}
        for cat, passages in pred.items():
            if cat not in CHECKED or not isinstance(passages, list):
                continue
            for p in passages:
                if isinstance(p, str):
                    hit = any(jaccard(p, g) >= MATCH_THRESHOLD for g in gold.get(cat, []))
                    rows.append((cat, p, hit))
    return rows


def rescore(path: Path, keep) -> dict:
    """Official metric after dropping the passages `keep(cat, text)` rejects."""
    results, corrects = [], []
    for line in open(path):
        r = json.loads(line)
        gold = r.get("correct", r.get("gold"))
        pred = parse_answer(r["raw_answer"])
        if pred is not None:
            pred = {c: [p for p in ps if not isinstance(p, str) or c not in CHECKED or keep(c, p)]
                    for c, ps in pred.items() if isinstance(ps, list)}
            pred = {c: ps for c, ps in pred.items() if ps}
        results.append(score_example(gold, pred, excerpt=""))
        corrects.append(gold)
    return summarize(results, corrects)


def main():
    X, y = training_data()
    print(f"training: {sum(map(bool, y))} lawyer-labelled clauses, {sum(not t for t in y)} unlabelled sentences")
    mlb = MultiLabelBinarizer(classes=CHECKED)
    Y = mlb.fit_transform(y)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=300_000)
    clf = OneVsRestClassifier(LogisticRegression(C=4.0, solver="liblinear", class_weight="balanced"))
    clf.fit(vec.fit_transform(X), Y)
    index = {c: i for i, c in enumerate(mlb.classes_)}

    def prob(cat, text):
        return float(clf.estimators_[index[cat]].predict_proba(vec.transform([flat(text)]))[0, 1])

    val_path = ROOT / "results/finetuned_predictions.jsonl"
    test_path = ROOT / "results/test-served-q8-lora_predictions.jsonl"
    val_rows = [(c, p, hit, prob(c, p)) for c, p, hit in predicted_passages(val_path)]
    n_tp = sum(hit for _, _, hit, _ in val_rows)

    # Highest threshold that keeps at least 98% of the model's correct val answers.
    best = 0.0
    for t in np.arange(0.0, 0.951, 0.01):
        lost = sum(hit and pr < t for _, _, hit, pr in val_rows)
        if lost <= MAX_TP_LOSS * n_tp:
            best = float(t)
    print(f"threshold {best:.2f} (keeps >= {1 - MAX_TP_LOSS:.0%} of correct val answers)")

    report = {"threshold": round(best, 2), "trained_on": {"clauses": int(sum(map(bool, y))),
                                                          "unlabelled_sentences": int(sum(not t for t in y))}}
    for name, path in [("val", val_path), ("test", test_path)]:
        rows = [(c, p, hit, prob(c, p)) for c, p, hit in predicted_passages(path)]
        before = rescore(path, lambda c, p: True)
        after = rescore(path, lambda c, p: prob(c, p) >= best)
        report[name] = {
            "passages_checked": len(rows),
            "wrong_passages_removed": sum(not hit and pr < best for _, _, hit, pr in rows),
            "wrong_passages_total": sum(not hit for _, _, hit, _ in rows),
            "correct_passages_lost": sum(hit and pr < best for _, _, hit, pr in rows),
            "correct_passages_total": sum(hit for _, _, hit, _ in rows),
            "before": {k: round(before[k], 4) for k in ("precision", "recall", "f1")},
            "after": {k: round(after[k], 4) for k in ("precision", "recall", "f1")},
        }
        r = report[name]
        print(f"{name}: removed {r['wrong_passages_removed']}/{r['wrong_passages_total']} wrong passages, "
              f"lost {r['correct_passages_lost']}/{r['correct_passages_total']} correct; "
              f"F1 {before['f1']:.4f} -> {after['f1']:.4f} (P {before['precision']:.3f} -> {after['precision']:.3f}, "
              f"R {before['recall']:.3f} -> {after['recall']:.3f})")

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vec, "classifier": clf, "classes": list(mlb.classes_), "threshold": best},
                ROOT / "models/clause_verifier.joblib")
    (ROOT / "eval/clause_verifier_report.json").write_text(json.dumps(report, indent=2))
    print("saved models/clause_verifier.joblib and eval/clause_verifier_report.json")


if __name__ == "__main__":
    main()
