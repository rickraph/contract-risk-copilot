"""Scoring helpers now live in copilot/scoring.py (shared by scripts, app and CI).
This file re-exports them so `from scoring import ...` in scripts keeps working."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from copilot.scoring import (MATCH_THRESHOLD, jaccard, match_passages, parse_answer,  # noqa: E402,F401
                             score_example, summarize)
