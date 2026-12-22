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

**Self-correction on real PDFs.** Five SEC-filed documents (the distributor agreement above, a 2026 licence addendum, a 2004 university licence with a 5-page table of contents, a letter that is not a full contract, and a 2026 supply agreement) with 21 expected clauses, 24 questions whose answers were written by reading each document, and known wrong extractions that must not come back (`eval/app_cases.json`, run with `scripts/08_eval_app.py --mode both`):

| | Single pass | Self-correcting |
|---|---|---|
| Expected clauses found (verified quote) | 21/21 | 21/21 |
| Known wrong-type clauses (e.g. a price clause tagged "Cap On Liability") | 5 | **0** |
| Clause types that are not in the contract | 1 | 1 |
| Headings / table-of-contents lines returned as clauses | 10 | **0** |
| Unverified quotes | 0 | 0 |
| Questions answered correctly | 23/24 | **24/24** |
| Answers citing the right page | 7/21 | **18/21** |
| Time: extraction / 24 questions | 96 s / 29 s | 97 s / 41 s |

What corrects itself, and how it is checked without trusting the model:

- **Extraction:** invalid JSON is asked again at a low temperature; a "clause" under 6 words is dropped unless it is a name, date or title (in CUAD, 0-6% of lawyer answers for the other types are that short), and a name or date with no capital letter or digit ("or", "means") is dropped too; a quote that is not word for word in the contract is snapped to the real text when it is at least 85% similar (e.g. "agenx BV" → "argenx BV", or "will" for "shall" in the first words).
- **Clause-type check, a second model:** a TF-IDF + logistic-regression classifier (`scripts/09_train_clause_verifier.py`, trained in seconds on CPU) learned from CUAD's training contracts what each clause type looks like, and what ordinary sentences look like. A clause it scores below 0.27 for its type is hidden (still listed under "Hidden by type check" in the UI); if it is at least 95% sure of another type, the clause is relabelled instead. The threshold was chosen on validation to keep 98% of correct clauses. On the held-out test contracts it removed 266 of 539 wrong passages and lost 24 of 506 correct ones: **F1 52.3% → 56.4%** (precision 50.0% → 60.3%, recall 54.7% → 53.0%).
- **Dates:** if no Agreement Date or Effective Date clause contains an actual date, the opening paragraph is searched for the usual wording ("entered into as of April 2, 2026", "effective as of …").
- **Q&A, a LangGraph loop:** `retrieve → answer → check`. If the answer says it found nothing, or names something that appears in none of its sources, the model rewrites the search and picks relevant clause types from those the extractor found; their passages are added and it answers again (at most 2 more rounds; it stops early if a search would repeat). A question that names a clause type ("terminate for convenience", "liability cap") gets that type's clauses and CUAD's definition of the term from the start. Citations to pages that were not among the sources are removed, and an uncited answer gets the page of its best-matching source.
- **When the two models disagree:** if Q&A answers "not stated" but the extractor found a clause of the type the question names, the answer shows that clause and its page for a person to check, instead of a bare "not stated".

On CUAD's own text the heading filter changes almost nothing (test F1 52.27% → 52.23%; validation 54.6% → 55.0%); it matters on real PDFs. The remaining type error is an "Exclusivity" clause in the supply agreement that is about the agreement's *terms* being exclusive, not exclusive dealing; the type check scores it 0.60, so it stays.

**Stress test on unseen contracts** (`scripts/10_stress_test.py`). There are no answers to compare with, so it looks for symptoms: quotes not in the PDF, sentences broken across lines, answers with unsupported words or no citation, and the extractor and Q&A disagreeing. It runs on 8 recent EDGAR contracts of different kinds (licence, supply, services, lease, distribution, manufacturing, consulting, collaboration; 14 to 109 pages). It found mistakes the 5-document set did not have, each fixed in general rather than for that contract:

| Found | General fix | Result on the 8 contracts |
|---|---|---|
| Typeset ligatures ("conﬂict" is one character for "fl") stopped quotes and searches from matching | spell them out when reading the PDF | unverified quotes 5 → 2 |
| A changed word in the first words of a quote defeated snapping | snap from either end | (included above) |
| Fragments such as "or", "means", "Parties" returned as party names | names and dates must contain a capital letter or a digit | dropped by the rule (unit-tested) |
| "Terminate without cause on 90 days' notice" answered "not stated" for "terminate for convenience" | CUAD's definition in the prompt; show the extractor's clause when the two disagree | of 7 "not stated" answers where the extractor had a clause (6 termination, 1 governing law), 6 now show that clause; in 2 of those the extractor's clause is itself wrong (termination for breach), which the reviewer sees |

The 2 remaining unverified quotes are joined from two separate places in the contract, or a one-word role quoted from the wrong chunk. They are correctly marked unverified. The test re-uses the downloaded PDFs (`data/raw/stress/`); `--refresh` downloads new ones.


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
| `scripts/09_train_clause_verifier.py` | Train the clause-type checker → `models/clause_verifier.joblib`, report in `eval/clause_verifier_report.json` |
| `scripts/10_stress_test.py` | Label-free stress test on fresh EDGAR contracts → `results/stress_report.json` |
| `copilot/verifier.py` | Second opinion on each clause's type: keep, relabel or hide |
| `copilot/definitions.py` | CUAD's definition of each clause type, used by Q&A |
| `copilot/` | App: PDF, chunking, extraction, risk rules, hybrid RAG, LangGraph graphs, FastAPI, tracing |
| `copilot/checks.py`, `copilot/qa.py` | Output checks and repairs; the self-correcting Q&A loop |
| `tests/` | 48 tests with a fake LLM (no GPU) |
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
python scripts/09_train_clause_verifier.py   # clause-type check (CPU, under a minute); the app runs without it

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
- **PDF layout.** PDFs are cleaned before analysis: page headers/footers (including a browser's date, URL and page counter) are removed; wrapped lines are re-joined into paragraphs, using where each line ends on the page (so ALL-CAPS disclaimers and ragged-right text join too); ligatures are spelled out. Quotes are matched ignoring curly vs straight quotes. On the demo contract this raised clause-type coverage from 9 to 10 of 13 and removed all unverified quotes. Scanned PDFs (images, no text layer) are not supported.
- **Q&A passages.** Retrieval passages are built from whole sentences (about 1,000 chars, about 200 chars of overlap); short headings stay with the clause below them; the contract's opening passage (parties, date, title) is always included. The Q&A prompt tells the model to use names exactly as written and to say when the retrieved text does not contain the answer. On 8 checked questions over two contracts (parties, governing law, payments, liability cap, termination), all 8 answers were correct, including "not stated" for an addendum without a liability cap.
- **The Q&A model is small.** Q&A uses the 1.7B base model (adapter off). It still misses some answers worded differently from the question, and it can leave out a third party. The disagreement note and the review queue are the safety net, not a fix. A bigger model, or fine-tuning Q&A on CUAD's questions, is the next step.
- **The type check hides some real clauses.** It loses about 5% of correct clauses on the test set (24 of 506), e.g. a covenant not to sue in the 2004 licence. Hidden clauses stay visible in the UI.
- **Label noise.** CUAD labels are not exhaustive within a chunk. Some "false positives" are real clauses the annotators marked elsewhere.
- **Chunk boundaries.** Clauses longer than the 500-char overlap that straddle a boundary are dropped from the training labels (0.7%). Overlap chunks can start mid-word.
- **The risk layer is rule-based.** It is explicit and auditable, but not learned. A next step is a small risk classifier trained on lawyer feedback from the review queue.
- **Only the 1.7B model was trained.** A Qwen3-4B run on Kaggle's free T4 GPUs is the obvious next comparison.
- **No container images yet.** Docker was not available on the development machine.

## Licences

CUAD: CC BY 4.0 (The Atticus Project). Qwen3: Apache 2.0. llama.cpp: MIT. Arize Phoenix: Elastic License 2.0 (free to self-host).
