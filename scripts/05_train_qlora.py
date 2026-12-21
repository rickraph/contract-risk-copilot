"""Step 5: QLoRA fine-tune of Qwen3-1.7B on the CUAD flashcards.

- The base model is loaded in 4-bit (QLoRA) and frozen.
- Small LoRA adapters are trained on every linear layer.
- Loss is computed on the answer (completion) only, not on the instruction.
- Flashcards longer than MAX_LEN tokens are skipped (~0.2%).
- Half of the "nothing here" ({}) flashcards are dropped to save time; the rest
  still teach the model to answer {}.

Usage:
  python scripts/05_train_qlora.py --smoke          # ~20 steps, to check memory/speed
  python scripts/05_train_qlora.py                  # full run (1 epoch)
"""
import argparse
import json
import random
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

PROJECT = Path(__file__).resolve().parents[1]
TRAIN = PROJECT / "data/processed/sft_train.jsonl"
VAL = PROJECT / "data/processed/sft_val.jsonl"

MODEL = "Qwen/Qwen3-1.7B"
MAX_LEN = 2048
KEEP_EMPTY_FRACTION = 0.5
SEED = 42

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true", help="tiny run to test memory and speed")
parser.add_argument("--output", default=str(PROJECT / "models/qwen3-1.7b-cuad-lora"))
parser.add_argument("--epochs", type=float, default=1.0)
parser.add_argument("--lr", type=float, default=2e-4)
args = parser.parse_args()

tok = AutoTokenizer.from_pretrained(MODEL)


def to_prompt_completion(ex: dict) -> dict:
    """Format one flashcard exactly the way the model will see it at inference time."""
    prompt = tok.apply_chat_template(ex["messages"][:2], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    completion = ex["messages"][2]["content"] + tok.eos_token   # eos = <|im_end|>
    return {"prompt": prompt, "completion": completion}


def load(path: Path, keep_empty: float) -> list[dict]:
    rng = random.Random(SEED)
    rows = []
    for line in open(path):
        ex = json.loads(line)
        if ex["n_tokens"] > MAX_LEN:
            continue
        if ex["messages"][2]["content"] == "{}" and rng.random() > keep_empty:
            continue
        rows.append(to_prompt_completion(ex))
    rng.shuffle(rows)
    return rows


train_rows = load(TRAIN, KEEP_EMPTY_FRACTION)
val_rows = load(VAL, 1.0)[:200]
n_empty = sum(r["completion"].startswith("{}") for r in train_rows)
print(f"train: {len(train_rows)} flashcards ({n_empty} empty) | val (for loss): {len(val_rows)}")

# ---------- model: 4-bit base (QLoRA) ----------
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.bfloat16)

lora = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

config = SFTConfig(
    output_dir=args.output,
    num_train_epochs=args.epochs,
    max_steps=20 if args.smoke else -1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,     # effective batch = 16 flashcards per update
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_steps=0.03,                  # a float = fraction of total steps
    bf16=True,
    gradient_checkpointing=True,
    max_length=MAX_LEN,
    completion_only_loss=True,          # learn the answer, not the instruction
    logging_steps=1 if args.smoke else 10,
    eval_strategy="no" if args.smoke else "steps",
    eval_steps=100,
    per_device_eval_batch_size=1,
    save_strategy="no" if args.smoke else "steps",
    save_steps=100,
    save_total_limit=2,
    report_to="none",
    seed=SEED,
)

trainer = SFTTrainer(
    model=model,
    args=config,
    train_dataset=Dataset.from_list(train_rows),
    eval_dataset=Dataset.from_list(val_rows),
    processing_class=tok,
    peft_config=lora,
)
trainer.model.print_trainable_parameters()

trainer.train()

print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
if not args.smoke:
    trainer.save_model(args.output)
    tok.save_pretrained(args.output)
    (Path(args.output) / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    print(f"saved adapter to {args.output}")
