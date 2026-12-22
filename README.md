# Contract-Risk Copilot

Reads a commercial contract, extracts 41 types of legal clauses, flags risky ones with page citations, and answers questions about the contract with cited sources. Everything runs on one 6 GB laptop GPU with a model fine-tuned for the task. No paid APIs, and no contract text leaves the machine.

**Stack:** Qwen3-1.7B · QLoRA (PEFT + TRL + bitsandbytes) · llama.cpp (GGUF, Q8_0/Q4_K_M) · FastAPI · LangGraph · pgvector + BM25 + cross-encoder reranking · Arize Phoenix (OpenTelemetry) · GitHub Actions eval gate

## Results

Clause extraction on CUAD. Contracts are split **by contract** (408 train / 51 val / 51 test, seed 42), so no test contract was seen in training. A predicted passage counts as correct when it has the right clause type and at least 50% word overlap (Jaccard) with a lawyer-labelled passage.

**Fine-tuning** (same 200 validation chunks, same scorer):

| Model | F1 | Precision | Recall | Valid JSON | Empty chunks correct | Verbatim quotes | s / chunk |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B, untrained | 4.4% | 2.8% | 10.7% | 93.0% | 40.4% | 81.6% | 5.5 |
| **Qwen3-1.7B + QLoRA (ours)** | **54.6%** | 54.7% | 54.5% | 98.0% | 83.5% | 97.5% | 2.6 |

**Quantization for serving** (llama.cpp, same 200 validation chunks):

| Served as | F1 | Empty chunks correct | s / chunk |
|---|---|---|---|
| bf16 + adapter (Hugging Face) | 54.6% | 83.5% | 2.62 |
| **Q8_0 base + adapter (default)** | **54.1%** | 84.4% | **1.41** |
| Q4_K_M, adapter merged first | 51.8% | 79.8% | 0.90 |
| Q4_K_M base + separate adapter | 47.8% | 62.4% | 1.42 |

If you compress to 4-bit, merge the adapter first: putting an adapter on an already-compressed 4-bit base loses much more quality. The app uses Q8_0 + adapter because it switches the adapter off per request for Q&A.

**Held-out test set** (all 1,213 chunks of the 51 test contracts, scored once, served config):

| Model | F1 | Precision | Recall | Valid JSON | Empty chunks correct |
|---|---|---|---|---|---|
| Q8_0 + adapter | **52.3%** | 50.0% | 54.7% | 98.6% | 81.5% |

**End-to-end demo** (32-page distributor agreement from the test split): 37 chunks analysed in 50 s; 94 clauses found, 90 of them verified verbatim in the PDF; 9 of the 13 clause types the lawyers labelled were found. Cited Q&A answered governing law (p. 19), the liability cap (p. 18) and termination (p. 15) correctly. The report is in `results/demo/accuray_report.json`.

**Self-correction on real PDFs.** Four SEC-filed documents (the distributor agreement above, a 2026 licence addendum, a 2004 university licence with a 5-page table of contents, and a letter that is not a full contract) with 14 expected clauses and 17 questions whose answers were written by reading each document (`eval/app_cases.json`, run with `scripts/08_eval_app.py --mode both`):

| | Single pass | Self-correcting |
|---|---|---|
| Expected clauses found (verified quote) | 13/14 | **14/14** |
| Clause types that are not in the contract | 1 | **0** |
| Headings / table-of-contents lines returned as clauses | 20 | **0** |
| Unverified quotes | 1 | **0** |
| Questions answered correctly | 16/17 | 16/17 |
| Answers citing the right page | 7/14 | **12/14** |
| Time: extraction / 17 questions | 71 s / 23 s | 66 s / 24 s |

What corrects itself, and how it is checked without trusting the model:

- **Extraction:** invalid JSON is asked again at a low temperature; a "clause" under 6 words is dropped unless it is a name, date or title (in CUAD, 0-6% of lawyer answers for the other types are that short); a quote that is not word for word in the contract is snapped to the real text when it is at least 85% similar (e.g. "agenx BV" → "argenx BV").
- **Q&A, a LangGraph loop:** `retrieve → answer → check`. If the answer says it found nothing, or names something that appears in none of its sources, the model rewrites the search and picks relevant clause types from those the extractor found; their passages are added and it answers again (at most 2 more rounds; it stops early if a search would repeat). Citations to pages that were not among the sources are removed, and an uncited answer gets the page of its best-matching source.

On CUAD's own text the heading filter changes almost nothing (test F1 52.27% → 52.23%; validation 54.6% → 55.0%); it matters on real PDFs. The one remaining wrong answer (termination of the distributor agreement: cites p. 15 and omits the 30-day cure period) is supported by its sources, just incomplete. Checks like these cannot catch that. That is what the human review queue is for.

## How it works

```
PDF ─► text + page map ─► 3,000-char chunks (500 overlap)
                              │
                              ▼  llama.cpp server: Qwen3-1.7B Q8_0 + CUAD LoRA (adapter ON)
                    JSON clauses per chunk ─► verify each quote in the PDF ─► page numbers
                              │
          LangGraph:  extract ─► assess_risk ─► needs a human? ─► review queue ─► report
                              │
Question ─► hybrid retrieval: bge-small vectors (pgvector) + BM25 ─► RRF ─► cross-encoder rerank
          + the preamble passage (parties) + passages of the matching extracted clauses
                              ▼  same server, adapter OFF (plain Qwen3)
                    answer with [p. N] citations ─► check against sources ─► rewrite search and retry if unsupported
All model calls ─► OpenTelemetry ─► Arize Phoenix (prompts, outputs, latency, token counts)
```

One model sits in GPU memory. Each request picks the LoRA scale: 1.0 for clause extraction, 0.0 for general Q&A.

**Risk judgement is a separate layer.** CUAD labels *where* a clause type is discussed, not whether it is risky. For example, many passages labelled "Uncapped Liability" actually set a cap. `copilot/risk.py` applies explicit rules: high, medium, or "no liability cap found". A passage labelled uncapped that mentions a limit is downgraded and sent for human review.

## Repository

| Path | What |
|---|---|
| `scripts/02_explore_cuad.py` | Dataset statistics |
| `scripts/03a_split_contracts.py` | Train/val/test split by contract → `data/splits.json` |
| `scripts/03b_chunk_contracts.py` | Overlapping chunks with clause labels |
| `scripts/03c_build_sft_dataset.py` | Chat-format SFT data with exact Qwen3 token counts |
| `scripts/04b_score_baseline.py` | Baseline on 200 val chunks |
| `scripts/05_train_qlora.py` | QLoRA fine-tune (r=16, α=32, all linear layers, completion-only loss) |
| `scripts/06_score_model.py` | Score any model: HF + adapter, or an OpenAI-compatible server |
| `scripts/07_export_gguf.sh` | Adapter → GGUF, merged model → Q4_K_M |
| `scripts/serve.sh` | llama.cpp server, adapter switchable per request |
| `scripts/eval_gate.py` | CI gate: re-scores committed predictions against `eval/thresholds.json` |
| `scripts/08_eval_app.py` | End-to-end test on real PDFs (`eval/app_cases.json`), single-pass vs self-correcting |
| `copilot/` | App: PDF, chunking, extraction, risk rules, hybrid RAG, LangGraph graphs, FastAPI, tracing |
| `copilot/checks.py`, `copilot/qa.py` | Output checks and repairs; the self-correcting Q&A loop |
| `tests/` | 37 tests with a fake LLM (no GPU) |
| `results/` | All metrics and raw model outputs behind the tables above |

## Run it

Needs Linux, an NVIDIA GPU with 6 GB or more, and Python 3.11.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# data + training (about 1.5 h on an RTX 4050 laptop GPU)
python -c "from huggingface_hub import snapshot_download as d; d('theatticusproject/cuad', repo_type='dataset', local_dir='data/raw/cuad', allow_patterns=['CUAD_v1/CUAD_v1.json'])"
python scripts/02_explore_cuad.py
python scripts/03a_split_contracts.py && python scripts/03b_chunk_contracts.py && python scripts/03c_build_sft_dataset.py
python scripts/05_train_qlora.py
python scripts/06_score_model.py --name finetuned --adapter models/qwen3-1.7b-cuad-lora

# serving: download the llama.cpp CUDA build (b13559) into tools/llama.cpp, the source into tools/llama.cpp-src
./scripts/07_export_gguf.sh
./scripts/serve.sh                       # http://127.0.0.1:8080/v1 (OpenAI-compatible)

# app
./scripts/phoenix.sh                     # optional tracing UI at http://127.0.0.1:6006
PHOENIX_COLLECTOR_ENDPOINT=http://127.0.0.1:6006/v1/traces \
DATABASE_URL=postgresql:///contracts \
uvicorn copilot.api:app --port 8000      # open http://127.0.0.1:8000
```

One-time pgvector setup (Ubuntu, Postgres 18):

```bash
sudo apt install -y postgresql-18-pgvector
sudo -u postgres createuser $USER
sudo -u postgres createdb -O $USER contracts
sudo -u postgres psql -d contracts -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

`/health` reports `"vector_store": "pgvector"` when it is connected. Without `DATABASE_URL`, or if pgvector is missing, retrieval falls back to an in-memory vector store.

Tests and the eval gate run without a GPU: `pytest -q && python scripts/eval_gate.py`.

## Limitations and next steps

- **Overfitting after half an epoch.** Validation loss was lowest at step 200 of 438 (0.125, vs 0.163 at the end). Training for about 0.5 epoch, or keeping the best checkpoint, should help.
- **Rare clause types are unreliable.** Six types have fewer than 3 test contracts (e.g. Source Code Escrow, Price Restrictions), so they are not reported separately.
- **Weak types on the test set.** Uncapped Liability (0 of 19 found), No-Solicit Of Customers (0 of 9) and Post-Termination Services (7 of 37) are mostly missed. The strong types are Governing Law (53 of 55), Anti-Assignment (54 of 68) and Irrevocable Or Perpetual License (15 of 18). The model also invents a few category names that are not in CUAD (e.g. "Best Efforts"); these always count as false positives.
- **PDF layout.** PDFs are cleaned before analysis: page headers/footers (including a browser's date, URL and page counter) are removed and wrapped lines are re-joined into paragraphs. Quotes are matched ignoring curly vs straight quotes. On the demo contract this raised clause-type coverage from 9 to 10 of 13 and removed all unverified quotes. Scanned PDFs (images, no text layer) are not supported.
- **Q&A passages.** Retrieval passages are built from whole sentences (about 1,000 chars, about 200 chars of overlap); short headings stay with the clause below them; the contract's opening passage (parties, date, title) is always included. The Q&A prompt tells the model to use names exactly as written and to say when the retrieved text does not contain the answer. On 8 checked questions over two contracts (parties, governing law, payments, liability cap, termination), all 8 answers were correct, including "not stated" for an addendum without a liability cap.
- **Label noise.** CUAD labels are not exhaustive within a chunk. Some "false positives" are real clauses the annotators marked elsewhere.
- **Chunk boundaries.** Clauses longer than the 500-char overlap that straddle a boundary are dropped from the training labels (0.7%). Overlap chunks can start mid-word.
- **The risk layer is rule-based.** It is explicit and auditable, but not learned. A next step is a small risk classifier trained on lawyer feedback from the review queue.
- **Only the 1.7B model was trained.** A Qwen3-4B run on Kaggle's free T4 GPUs is the obvious next comparison.
- **No container images yet.** Docker was not available on the development machine.

## Licences

CUAD: CC BY 4.0 (The Atticus Project). Qwen3: Apache 2.0. llama.cpp: MIT. Arize Phoenix: Elastic License 2.0 (free to self-host).
