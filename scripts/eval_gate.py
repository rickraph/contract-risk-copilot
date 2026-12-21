"""Eval gate (runs in CI, no GPU needed).

Re-scores the committed prediction files with the CURRENT scoring code and fails
(exit code 1) if quality is below eval/thresholds.json or no better than the baseline.
So a regression in either the model's committed outputs or the scorer is caught on every push.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from copilot.scoring import parse_answer, score_example, summarize  # noqa: E402


def rescore(path: Path) -> dict:
    results, corrects = [], []
    for line in open(path):
        r = json.loads(line)
        correct = r.get("correct", r.get("gold"))
        results.append(score_example(correct, parse_answer(r["raw_answer"]), excerpt=""))
        corrects.append(correct)
    return summarize(results, corrects)


cfg = json.loads((ROOT / "eval/thresholds.json").read_text())
model = rescore(ROOT / cfg["predictions"])
base = rescore(ROOT / cfg["baseline"])

checks = [
    ("F1", model["f1"], ">=", cfg["min_f1"]),
    ("valid JSON", model["json_valid"], ">=", cfg["min_json_valid"]),
    ("F1 gain over baseline", model["f1"] - base["f1"], ">=", cfg["min_f1_gain_over_baseline"]),
]
print(f"baseline F1 {base['f1']:.3f} | model F1 {model['f1']:.3f} "
      f"(P {model['precision']:.3f}, R {model['recall']:.3f}, {model['examples']} examples)")
failed = False
for name, value, op, limit in checks:
    ok = value >= limit
    failed |= not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {value:.3f} {op} {limit:.3f}")
sys.exit(1 if failed else 0)
