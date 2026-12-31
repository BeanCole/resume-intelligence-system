# Report: Resume Intelligence System

## 1. Summary

The system extracts resume fields with a micro F1 of **0.965** on 13 labelled resumes. It answers **27 of 28** answerable
questions correctly and refuses **7 of 7** unanswerable ones. Extracting 30 resumes costs about **USD 0.11** (limit: USD 2).

These scores are probably optimistic. In two repeat runs without the cache, correct answers fell to **26 of 28**, so 27 is the
best of three runs. The test sets are small and were drafted with an AI assistant ([AI_USAGE.md](AI_USAGE.md)), and I tuned the
system on the same questions. The weakest areas are images (F1 0.851) and "which candidates" questions, where the model
skips or adds people.

## 2. Approach

- **Reading.** Text PDFs use their text layer. `gemini-3.5-flash-lite` transcribes scans and images, with local OCR as a
  fallback because the model sometimes returned nothing.
- **Extraction.** One call per resume, then date normalisation and schema validation. Skills come only from skills-type
  sections, never from job descriptions, which keeps precision high and labels consistent.
- **Retrieval.** Pages are split at section headings (155 chunks). BM25 catches exact names and tools, a small local embedding
  model catches paraphrases, and Reciprocal Rank Fusion merges the two rankings.
- **Answering.** Code decides which resumes to search from the names in the question. Questions about all candidates also get a
  short table of every profile, because top-K search alone would miss people.
- **Citations.** Every quote is checked against the resume text before it is returned.

## 3. Evaluation

**Data.** 24 resumes: 8 text PDFs generated from invented personas, and 16 scans or images from a public
[Kaggle dataset](https://www.kaggle.com/datasets/hadikp/resume-data-pdf) (MIT licence).
Extraction labels cover the 8 generated resumes, taken from their personas, and 5 scans/images, checked field by field against
the original. Labels record what is printed, typos included (`labels/LABELING_GUIDE.md`). The 35 questions are 14 single-candidate, 10
multi-candidate, 4 comparison and 7 unanswerable. I added the last 10 after the first version scored 25 of 25, which
was too easy to reveal anything.

**How each metric is computed**

| Metric | Definition |
|---|---|
| Extraction P, R, F1 | Counts are summed over resumes. Name, email and phone must be equal after normalising; a wrong value is both a false positive and a false negative. List items are paired by text similarity (0–100): skills ≥ 90, school and company ≥ 85, job title, project and certificate ≥ 80. |
| Recall@K, MRR | Recall@K: share of labelled resume pages among the first K pages found. MRR: mean of 1 / rank of the first labelled page. Search covers all resumes. |
| Evidence recall | Share of hand-marked evidence phrases that appear in the text sent to the model. |
| Correct answers | A Gemini judge checks that every key fact of the reference is present and nothing contradicts it. A refusal is wrong. |
| Citation accuracy | Share of citations that point to a labelled resume page. |
| Correct refusals | Share of unanswerable questions returned with `answerable: false`. |

**Extraction**

| Field | P | R | F1 | | File type | F1 |
|---|---|---|---|---|---|---|
| name, email, phone | 1.000 | 1.000 | 1.000 | | Text PDF (8) | 1.000 |
| experience, projects, certifications | 1.000 | 1.000 | 1.000 | | Scanned PDF | 0.971 |
| education | 0.933 | 0.933 | 0.933 | | Image | 0.851 |
| skills | 0.980 | 0.918 | 0.948 | | **All (micro)** | **0.965** |

Job highlights, descriptions and locations are not scored.

**Retrieval** (28 questions): Recall@1 0.667, @3 0.906, @5 0.937, @10 0.963; MRR 0.935. Many questions have several correct
sources, so Recall@1 cannot reach 1. These scores only check the page, so I added **evidence recall**, which is 0.951.

**Answers.** Correct 27/28, correct refusals 7/7, wrong refusals 0/28. All 52 citations point to a labelled source page.

**LLM judge.** I graded 14 answers by hand: 8 real ones and 6 with planted errors. Final agreement is 14 of 14 (kappa 1.0), but my
first pass agreed on only 12 (kappa 0.71). I had accepted two wrong numbers and changed them after the AI assistant pointed out
the mismatch, so 14 of 14 is not fully independent.

## 4. Task 2: improving the weakest part

Images have the lowest extraction score, but 9 of the 10 missed items come from one resume where the label itself is debatable.
I chose **answering over several candidates**, because its errors reach the user: the model received only 88% of the evidence it
needed, one comparison question was wrongly refused, and 5 of 47 citations were replaced by a merely similar line or lost.

Each change was tested alone against the same baseline. `eval` reproduces any column with these environment variables:
`PER_CANDIDATE_K` = 3 (baseline), 6 (A) or 100 (A2), and `CITATION_FIX` = `nearest_line` (baseline) or `relocate` (B).

| | Baseline | A: 6 chunks per named candidate | A2: whole resume per named candidate | B: repair citations | **Final: A2 + B** |
|---|---|---|---|---|---|
| Correct answers | 26/28 | 26/28 | 27/28 | 26/28 | **27/28** |
| Wrong refusals | 1 | 0 | 0 | 1 | **0** |
| Correct refusals | 7/7 | 7/7 | 7/7 | 7/7 | **7/7** |
| Evidence recall | 0.880 | 0.924 | 0.951 | 0.880 | **0.951** |
| Answers citing a correct source | 26/27 | 28/28 | 28/28 | 27/27 | **28/28** |
| Citations replaced or lost | 5/47 | 3/50 | 3/52 | 0/47 | **0/52** |
| Full evaluation cost (USD) | 0.1595 | 0.1607 | 0.1613 | 0.1595 | **0.1613** |
| Model time per question | 2.14 s | 2.17 s | 2.37 s | 2.14 s | **2.37 s** |

- **A** did not help: the system stopped refusing but still answered wrongly, because search found the number for only one of the
  two candidates.
- **A2** fixed that question. The full resumes of two to four people are small enough to send, for 1% more cost.
- **B** finds a misplaced quote elsewhere in the same resume, or drops it. No answer becomes more correct, but on top of A2 it
  replaces 3 irrelevant quotes with the right ones. The main metrics miss this because they only check the page.

**Does the gain hold up?** I repeated the final system twice with an empty cache (`scripts/repeat_qa.py`, answers in
`experiments/repeat_*`). Both runs gave 26/28 correct answers and 7/7 correct refusals. One answer changed in each, and both changes
were errors (failure 2). This variation is as large as A2's gain. The question A2 fixed stayed correct in all runs, but I did not
repeat the baseline, so the improvement is not proven. Model time also doubled to 5.0–5.5 s with the same settings, so the time
differences in the table are mostly service load.

I kept both: A2 gives the model more of the evidence, and B gives the reader the right quote for free.

## 5. Failure examples

| # | Input | What happened | Cause and status |
|---|---|---|---|
| 1 | "Which candidates have worked on a chatbot?" | Taylor Foster is missing. | The model was given the right text (a hackathon award mentioning a chatbot) but skipped it. **Not fixed.** Same in all three runs. |
| 2 | "Which candidates have blockchain development experience?" and "Who holds a postgraduate degree?" (repeat runs) | One extra person each: Taylor Foster, whose resume never mentions blockchain, and Trisha Stamm, whose cited quote says "BS in Statistics". | The model adds unsupported names to a list. A quote is not required for each person. **Not fixed.** |
| 3 | "Who achieved the larger percentage cut in database query time, Sarah Nguyen or Vernice Gibson?" | Baseline refused. | With 3 chunks each, search missed both numbers (35% and 40%). Fixed by A2. |
| 4 | "Which candidates state a GPA…?" | Right answer, but Laura Pham's quote was "Digital marketing specialist with 4 years of experience…" | The model took the GPA from the profile table, which has no chunk IDs, and guessed one. Fixed by B. |
| 5 | Resume `14`, Bachelor entry | Extracted "Cornell University". The resume prints no school there. | The model copied the school from the Master's entry. **Not fixed.** |
| 6 | Resume `780`, skills written as sentences; scan `Image_83` | 9 and 4 labelled skills missed, such as "problem solving" and "verbal communication". | The model returns long phrases ("complex cloud network") and skips soft skills. **Not fixed.** |

## 6. Limitations

- **Small, self-made test data.** Text PDFs score 1.000 partly because I generated them in clean layouts.
- **Labels may lean towards the system.** The 5 scan/image labels began as model drafts; the AI assistant corrected them and I
  checked them against the originals.
- **Citation accuracy checks the page**, not whether the quote supports the claim.
- **Questions about all candidates** get two chunks per person. Four still miss some evidence, and this would not scale to hundreds
  of resumes.
- **Unsupported details slip through.** One answer calls Daniel Le "he", although the resume states no gender.
- **English only** has been tested.

## 7. Next steps

1. Test on new questions and real-world layouts not used for tuning, and average several runs.
2. For "which candidates" questions, check each candidate separately and keep only names backed by a quote (failures 1 and 2).
3. Give the profile table its own source IDs, so the model no longer guesses them (failure 4).
