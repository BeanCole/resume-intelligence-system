# Resume Intelligence System

Extracts structured data from resumes (text PDF, scanned PDF, JPG/PNG) and answers questions about the candidates
with citations. When the resumes do not contain the answer, it says so.

Submission for the Golden Owl AI Intern assignment 01.
Analysis and failure cases: [REPORT.md](REPORT.md). How AI tools were used: [AI_USAGE.md](AI_USAGE.md).

## Quick start

`eval` on the included data needs **no API key**: every model response it uses is stored in `cache/`.
A key is needed only for new resumes or new questions.

```bash
cp .env.example .env        # then put your key in GEMINI_API_KEY (free: https://aistudio.google.com/apikey)
```

### Docker

```bash
docker compose build
docker compose run --rm app eval --labels labels/ --output metrics.json
```

The project folder is mounted into the container, so results appear in this folder.
Put `docker compose run --rm app` in front of any command below, in place of `python run.py`.

### Python 3.13

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The first run downloads the embedding model (about 65 MB). On Debian/Ubuntu, the local OCR fallback also needs
`apt-get install libgl1 libglib2.0-0`; the Docker image already has both.

## Commands

```bash
# 1. one JSON per resume, valid against resume.schema.json
python run.py extract --input data/resumes --output outputs/extracted

# 2. build the search index, from extracted JSON or directly from resume files
python run.py index --input outputs/extracted

# 3. answer questions
python run.py ask --questions questions.jsonl --output answers.jsonl

# 4. recompute every metric
python run.py eval --labels labels/ --output metrics.json
```

`questions.jsonl` has one question per line:

```json
{"id": "1", "question": "What is the email address of Linh Do?"}
```

and `answers.jsonl` one answer per line:

```json
{"id": "1", "answer": "Linh Do's email address is linh.do.qa@example.com.", "citations": [{"resume_id": "t07_linh_do", "page": 1, "quote": "linh.do.qa@example.com"}], "answerable": true}
```

`resume_id` is the file name without its extension. If two files share a name, the extension is added (`cv.pdf` and `cv.png`
become `cv_pdf` and `cv_png`).

## How it works

```
resume file ──► page text ──► structured JSON ──► chunks ──► index
                                                              │
question ──► which candidates? ──► retrieve chunks ──► LLM ──► check citations ──► answer
```

| Step | What it does | Code |
|---|---|---|
| Read | Text layer with PyMuPDF. Pages with under 40 characters, and images, are transcribed by the vision model; local OCR takes over if it returns nothing. | `src/loaders.py`, `src/ocr.py` |
| Extract | One LLM call per resume, then dates are normalised and the result is validated against the schema. | `src/extract.py`, `src/normalize.py` |
| Index | Splits pages at section headings. Each chunk keeps its resume and page. | `src/chunking.py`, `src/index.py` |
| Retrieve | BM25 and embeddings (`bge-small-en-v1.5`, local), merged with Reciprocal Rank Fusion. | `src/retrieve.py` |
| Answer | One named candidate: search only that resume. Two to four: send those resumes in full. "Who/which" questions: two chunks from every candidate plus a short table of all profiles. The job description is added when the question is about fit. | `src/qa.py` |
| Check citations | A quote must exist in the resume. If the model named the wrong chunk, the quote is looked up in the rest of the same resume; if it is nowhere, the citation is dropped. | `src/qa.py` |
| Evaluate | Extraction, retrieval and answer metrics, plus a check of the LLM judge against human verdicts. | `src/evaluation/` |

The model is `gemini-3.5-flash-lite` at temperature 0. Settings are in `src/config.py` and can be overridden with
environment variables.

## Results

24 resumes: 8 text PDFs, 9 scanned PDFs, 7 images. 13 have extraction labels. 35 questions, 7 of them unanswerable.
All numbers come from [metrics.json](metrics.json).

| | Metric | Value |
|---|---|---|
| Extraction | Micro F1 / macro F1 | 0.965 / 0.985 |
| | Weakest fields: education F1, skills F1 | 0.933, 0.948 |
| | F1 on text PDF / scanned PDF / image | 1.000 / 0.971 / 0.851 |
| Retrieval | Recall@1 / @3 / @5 | 0.667 / 0.906 / 0.937 |
| | MRR | 0.935 |
| Answers | Correct, by LLM judge | 27 of 28 (26 in two repeat runs without the cache) |
| | Correct refusals | 7 of 7 |
| | Citations on a labelled source page | 52 of 52 |
| LLM judge | Agreement with human verdicts | 14 of 14 |

These sets are small and I tuned on the same questions I report, so read the scores as optimistic.
[REPORT.md](REPORT.md) covers the limits and the experiments behind the final settings.

**Cost.** Extracting 30 resumes costs about **USD 0.11** at paid prices (limit: USD 2). The full evaluation costs about
USD 0.16. Both are estimated from recorded token counts; development ran on the free tier.

## Reproducibility

- `cache/` stores each model response under a hash of the model, prompt and input, so repeated runs give the same
  numbers. I compared Windows and Docker (offline, no key): metrics and answers were identical.
- To call the model again instead, point the cache at an empty folder: set `CACHE_DIR=cache_new`. Wording, and possibly
  scores, can then differ slightly.
- If a response is not cached and no key is set, the run stops with an error.
- Free-tier limits can make uncached runs slow. Failed calls are retried with increasing waits.

## Data sources

- **8 text PDFs** (`t01`–`t08`) are generated from invented personas in `data/synthetic/`.
- **16 scans and images** come from [Resume Dataset PDF](https://www.kaggle.com/datasets/hadikp/resume-data-pdf) by Hadi K P on Kaggle (MIT licence). 7 of them
  were converted to PNG and renamed. The dataset page says they were converted from another
  public set of resume images, but not whether the people are real. I looked through all 16 and
  they appear to be sample resumes with invented people: resume-builder layouts and watermarks, `example.com` addresses,
  placeholder employers ("Employer A", "ABC Company") and phone numbers that cannot exist.

## Files

| Path | Content |
|---|---|
| `data/resumes/` | The 24 resumes, see [Data sources](#data-sources) |
| `data/synthetic/` | Personas and templates behind the 8 text PDFs |
| `labels/ie_gold.json` | Extraction labels, 13 resumes |
| `labels/qa_gold.jsonl` | 35 questions with reference answers and sources |
| `labels/judge_manual.jsonl` | 14 answers graded by a human, used to check the LLM judge |
| `labels/LABELING_GUIDE.md` | Labelling rules |
| `job_description.md` | The fictional job used in "best fit" questions |
| `experiments/` | Metrics, answers and per-item details of each experiment |
| `scripts/` | Helpers for making data, checking labels, comparing runs and repeating the questions without the cache |

Compare two experiments with:

```bash
python scripts/compare_runs.py experiments/baseline experiments/final_A2_B
```
