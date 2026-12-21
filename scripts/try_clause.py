"""Try the model on your own contract text, with the adapter ON and OFF.

Needs ./scripts/serve.sh running.

    python scripts/try_clause.py "This Agreement shall be governed by the laws of India."
    python scripts/try_clause.py --file my_clause.txt
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.llm import LLM  # noqa: E402
from copilot.prompts import extraction_messages  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("text", nargs="?", help="contract text to analyse")
p.add_argument("--file", help="read the contract text from a file instead")
args = p.parse_args()
text = Path(args.file).read_text() if args.file else args.text
if not text:
    p.error("give some text or --file")

llm = LLM()
for label, scale in [("BASE model (adapter OFF)", 0.0), ("FINE-TUNED (adapter ON)", 1.0)]:
    t = time.time()
    answer = llm.chat(extraction_messages(text), adapter_scale=scale)
    print(f"\n=== {label}  ({time.time() - t:.1f}s) ===\n{answer}")
