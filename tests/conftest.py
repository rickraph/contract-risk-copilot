import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import pytest  # noqa: E402

from copilot import verifier  # noqa: E402


@pytest.fixture(autouse=True)
def no_trained_verifier(monkeypatch):
    """Tests must not depend on models/clause_verifier.joblib (absent in CI)."""
    monkeypatch.setattr(verifier, "confidence", lambda category, text: None)
