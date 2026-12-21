"""The app's extraction prompt must be byte-identical to the one used to build training data."""
import ast
from pathlib import Path

from copilot import prompts

SRC = Path(__file__).resolve().parents[1] / "scripts/03c_build_sft_dataset.py"


def _constant(name):
    tree = ast.parse(SRC.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == name:
            return node.value
    raise KeyError(name)


def test_system_prompt_matches_training():
    assert ast.literal_eval(_constant("SYSTEM")) == prompts.SYSTEM


def test_instruction_matches_training():
    # rebuild 03c's INSTRUCTION expression with the app's CATEGORIES
    expr = ast.unparse(_constant("INSTRUCTION"))
    assert eval(expr, {"CATEGORIES": prompts.CATEGORIES}) == prompts.INSTRUCTION
    assert len(prompts.CATEGORIES) == 41
