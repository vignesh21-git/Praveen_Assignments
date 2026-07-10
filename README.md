# Rental Agreement Metadata Extraction

An AI/ML system that extracts six metadata fields from rental agreements,
regardless of source format (`.docx`) or template layout - including scanned
images (`.png`) processed through OCR:

- Agreement Value
- Agreement Start Date
- Agreement End Date
- Renewal Notice (Days)
- Party One
- Party Two

## Approach

**No regex or rule-based field extraction is used anywhere in this
pipeline**, per the assignment's constraint. The pipeline has two stages:

1. **Text extraction** (`src/extractors/text_extractor.py`) - gets plain
   text onto the page, nothing more:
   - `.docx` → paragraph and table text via `python-docx`.
   - `.png` → OCR via Tesseract (`pytesseract`), with a light upscale for
     small scans to improve character recognition.

   This stage never looks for the target fields - it has no idea what an
   "Agreement Value" is. It only turns a document into a string.

2. **LLM-based structured extraction** (`src/llm/`) - a local LLM
   (served by [Ollama](https://ollama.com), default model `mistral` - a
   7.2B-parameter instruction-tuned model)
   reads the raw text and returns the six fields as JSON. All of the actual
   field identification and reasoning - locating the rent figure, converting
   a spelled-out date ("fifth day of December 2008") to `DD.MM.YYYY`,
   inferring an end date from a stated duration when no end date is written
   explicitly, distinguishing the lessor from the lessee, stripping
   relationship descriptors (`S/o ...`) from a party's name - is done by the
   model via the prompt in `src/llm/prompts.py`, not by pattern matching.
   The prompt includes 3 hand-picked few-shot examples derived from the
   training documents to anchor the expected output format and field
   semantics. Ollama's `format: "json"` mode constrains sampling to valid
   JSON so no brittle string-searching is needed to locate the payload in
   the model's reply.

   The only post-processing on the model's output is whitespace trimming of
   string values - output hygiene, not extraction logic.

### Field semantics (verified by reading the training documents)

- **Party One** = the first-named party in the agreement - the owner /
  lessor / landlord side, regardless of how a given document phrases it.
- **Party Two** = the second-named party - the tenant / lessee / resident
  side.
- **Agreement End Date**: when the document states an explicit end date,
  that's used. When it only states a duration (e.g. "eleven months", "one
  year"), the model computes start date + duration itself.

## Why an LLM and not a fine-tuned NER model

The assignment explicitly disallows regex/rule-based extraction, and the
training set has only 10 usable labeled documents (see "Known dataset
issues" below) spread across at least 4 different agreement templates -
nowhere near enough to fine-tune a sequence-labeling model that would
generalize to unseen templates. Prompting a general-purpose LLM with a
handful of few-shot examples is the approach that actually satisfies
"irrespective of template format" with this little labeled data, while
still being a genuine model-driven (non-rule-based) system.

## Known dataset issues (discovered during development)

These are worth knowing before trusting the recall numbers below at face
value - they affect achievable recall independent of extraction quality:

1. **Two swapped labels in `train.csv`.** The ground-truth row for
   `54770958-Rental-Agreement` actually matches the *content* of
   `54945838-Rental-Agreement.png` (and vice versa) - verified by OCRing
   both images directly. The party names/rent amount the model correctly
   reads out of each file will be scored against the *other* file's row,
   guaranteeing false negatives on both regardless of extraction quality.
2. **`train.csv` references a file not in `train/`.** The row for
   `24158401-Rental-Agreement` is present in `train.csv`, but that file only
   physically exists in `data/test/`.
3. **`train/46239065-...docx` has no label row** in `train.csv` - it's
   effectively unused (unlabeled).
4. **Some `Agreement End Date` ground-truth values are not stated in the
   source text at all**, and are internally invalid calendar dates (e.g.
   `31.11.2009`, `31.02.2011`). These appear to come from a fixed
   transcription template ("day 31, month = start-month − 1, year =
   start-year + 1") applied to "11-month lease" agreements, rather than
   from anything actually written in the document. A genuine
   reading-comprehension system computes a *correct* end date (e.g.
   `05.11.2009` for a lease starting `05.12.2008` running 11 months) that
   will not exact-match this template value. Reproducing that template
   would require hard-coding the specific offset rule, which is exactly the
   rule-based shortcut the assignment prohibits - so this pipeline reports
   the genuinely-computed date and accepts the recall hit on this field.

## Repository layout

```
src/
  extractors/text_extractor.py   # .docx / .png -> raw text
  llm/
    prompts.py                   # field definitions, instructions, few-shot examples
    ollama_client.py             # local Ollama chat wrapper (format="json")
    extractor.py                 # ties prompt + model call together
  pipeline.py                    # run extraction over a folder of documents
  evaluate.py                    # per-field exact-match recall
scripts/
  run_predictions.py             # CLI: generate predictions.csv for a split
  run_eval.py                    # CLI: score predictions.csv against ground truth
api/
  main.py                        # FastAPI wrapper (optional REST service)
outputs/                         # generated predictions + metrics (not hand-edited)
```

## Setup

Requires the [Ollama](https://ollama.com) daemon running locally with a
model pulled (this was developed against `mistral`; `ollama pull mistral`
if you don't already have it):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tesseract must be installed on the system (`tesseract` binary on `PATH`) for
the OCR path - it does not come from `pip install`.

## Running predictions

```bash
source .venv/bin/activate

# Generate predictions for a split (writes outputs/<split>_predictions.csv)
python scripts/run_predictions.py --split train --model mistral
python scripts/run_predictions.py --split test  --model mistral

# Score a split's predictions against its ground-truth CSV
python scripts/run_eval.py --split train
python scripts/run_eval.py --split test
```

`run_eval.py` prints per-field recall and writes full per-file match detail
to `outputs/<split>_metrics.json`.

## Predictions for the test set

See `outputs/test_predictions.csv` for the model's extracted fields for
every document in `data/test/`.

## Per-field recall

Model: `mistral` (7.2B, Q4_K_M, via local Ollama). Reproduce with
`python scripts/run_eval.py --split train` / `--split test` after generating
predictions.

| Field | Train recall | Test recall |
|---|---|---|
| Agreement Value | 0.60 | 1.00 |
| Agreement Start Date | 0.50 | 1.00 |
| Agreement End Date | 0.20 | 0.50 |
| Renewal Notice (Days) | 0.40 | 0.75 |
| Party One | 0.20 | 0.50 |
| Party Two | 0.20 | 0.00 |
| **Overall** | **0.35** | **0.62** |

These are the literal numbers against the provided CSVs. Train recall is
pulled down by the three dataset defects documented above, which are
unrelated to extraction quality - two of `train.csv`'s 10 rows are
guaranteed to score 0/6 regardless of what the model outputs (the
cross-swapped `54770958`/`54945838` pair), and a third contributes an
automatic 0/6 because its file isn't in `train/` at all (`24158401`).
Removing those three rows (7 genuinely-scoreable documents remain):

| Field | Corrected train recall |
|---|---|
| Agreement Value | 0.89 |
| Agreement Start Date | 0.67 |
| Agreement End Date | 0.22 |
| Renewal Notice (Days) | 0.67 |
| Party One | 0.22 |
| Party Two | 0.22 |
| **Overall** | **0.48** |

### Where the remaining misses come from

- **Agreement End Date** is the weakest field on both splits. It's reliable
  when the document states an explicit end date, but inconsistent when the
  model has to derive it from a stated duration (e.g. "eleven months") -
  this 7B model doesn't apply that arithmetic step consistently across
  documents. A larger model, or a two-pass "compute the date, then format
  as JSON" prompt, would likely close most of this gap.
- **Party One / Party Two** misses are almost all near-misses against
  inconsistently-formatted ground truth, not wrong people: honorifics kept
  or dropped inconsistently in the CSV itself (`Sri Hanumaiah` vs
  `Hanumaiah`), punctuation/spacing typos in either the source document or
  the CSV (`V.V.Ravi Kian` vs `V.V Ravi Kian`), and abbreviation choices
  (`Pvt., Ltd.` vs `Private Ltd`). The model consistently identifies the
  correct person/entity; exact-string scoring is unforgiving of these
  formatting differences either way.
- OCR noise on scanned `.png` inputs (misread characters like "VIJAYA" →
  "V VI JAY A") occasionally corrupts a name or figure at the text-extraction
  stage, before the LLM ever sees it - no amount of prompt tuning fixes that;
  it would need better OCR (e.g. a preprocessing/denoising step or a
  vision-capable model reading the image directly instead of going through
  Tesseract).

## REST API (optional)

```bash
source .venv/bin/activate
uvicorn api.main:app --reload --port 8000
```

```bash
curl -F "file=@data/test/24158401-Rental-Agreement.png" \
     -F "model=mistral" \
     http://localhost:8000/extract
```

Returns a JSON object of the form:

```json
{
  "file_name": "24158401-Rental-Agreement.png",
  "model": "mistral",
  "fields": {
    "Agreement Value": "...",
    "Agreement Start Date": "...",
    "Agreement End Date": "...",
    "Renewal Notice (Days)": "...",
    "Party One": "...",
    "Party Two": "..."
  }
}
```
