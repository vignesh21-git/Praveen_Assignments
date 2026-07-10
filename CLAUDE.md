# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An AI/ML system that extracts 6 metadata fields (Agreement Value, Start/End Date, Renewal Notice Days, Party One/Two) from rental-agreement documents (`.docx` or scanned `.png`), regardless of template. See `README.md` for the full solution write-up and approach rationale.

**Hard constraint carried over from the assignment brief: no regex/rule-based/static-condition extraction logic.** Field identification must remain model-driven (currently: a local LLM via Ollama). If you're asked to "fix" or "improve" extraction accuracy, don't reach for pattern matching on dates/amounts/names — improve the prompt, few-shot examples, or model instead. Post-hoc output hygiene (whitespace trimming) is fine; extracting-the-field-via-pattern is not.

## Commands

```bash
source .venv/bin/activate               # venv already has all deps installed

# Generate predictions for a split -> outputs/<split>_predictions.csv
python scripts/run_predictions.py --split train --model mistral
python scripts/run_predictions.py --split test  --model mistral

# Score predictions against data/<split>.csv -> prints per-field recall,
# writes outputs/<split>_metrics.json with full per-file match detail
python scripts/run_eval.py --split train
python scripts/run_eval.py --split test

# Optional REST API
uvicorn api.main:app --reload --port 8000
```

Requires a local [Ollama](https://ollama.com) daemon running with the model pulled (`ollama pull mistral`) and the system `tesseract` binary on `PATH` for the OCR path. There is no lint/test suite in this repo — verification is done via `run_eval.py`'s recall numbers.

## Architecture

Two-stage pipeline, deliberately separated so the "no rule-based extraction" constraint is easy to audit — stage 1 never looks at field semantics, stage 2 never touches raw parsing:

1. **`src/extractors/text_extractor.py`** — format-specific text extraction only (`.docx` via `python-docx` paragraphs+tables, `.png` via Tesseract OCR through `pytesseract`). Returns a plain string; has no concept of the 6 target fields.
2. **`src/llm/`** — all field identification happens here, via prompting a local Ollama model:
   - `prompts.py` — field definitions, extraction rules (date word-to-digit conversion, end-date-from-duration inference, party name cleanup), and 3 hand-picked few-shot examples anchored to real training documents.
   - `ollama_client.py` — HTTP wrapper around Ollama's `/api/chat`, using `format: "json"` to constrain output to valid JSON (avoids brittle string-searching for the payload).
   - `extractor.py` — glues prompt + model call together; the only post-processing is whitespace-trimming string values.
3. **`src/pipeline.py`** — runs the above over every file in a `data/<split>/` folder.
4. **`src/evaluate.py`** — per-field exact-match recall (whitespace/casing-normalized comparison) against a ground-truth CSV.
5. **`scripts/run_predictions.py`** / **`scripts/run_eval.py`** — CLI entry points around 3-4.
6. **`api/main.py`** — optional FastAPI wrapper (`POST /extract`, multipart file + model form field) around the same pipeline for single-document use.

## Dataset (`data/`) — known quirks

These affect achievable recall independent of extraction quality; see the "Known dataset issues" section in `README.md` for full detail:

- Column headers in the CSVs use the literal spelling **"Aggrement"**, not "Agreement".
- `train.csv`'s row for `54770958-Rental-Agreement` is cross-swapped with `54945838-Rental-Agreement.png`'s row (verified by OCR — the label and the file content don't match for either).
- `train.csv` references `24158401-Rental-Agreement`, but that file only physically exists in `data/test/`.
- `data/train/46239065-...docx` has no label row in `train.csv` (unlabeled).
- Several ground-truth `Agreement End Date` values are internally invalid calendar dates (e.g. `31.11.2009`) that don't appear anywhere in the source text — they look like they come from a fixed template (day=31, month=start_month−1, year=start_year+1) applied to "11-month lease" documents rather than from the document itself. A correct, genuinely-computed end date will not exact-match these.
- Some test files have a double extension (`*.pdf.docx`) but are real `.docx` zip archives — `Path.suffix` handles this fine since it just takes the last extension.

## Submission Requirements (from the assignment brief)

- Structured codebase with a README explaining the approach and how to reproduce predictions.
- Predictions for every file in `data/test/`.
- Per-field recall score reported in the README.
- Optional: REST API wrapper with usage instructions.
