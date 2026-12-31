# Report: Resume Intelligence System

## 1. Summary

The system extracts resume fields with a micro F1 of **0.965** on 13 labelled resumes. It answers **27 of 28**
answerable questions correctly (26 in two repeat runs) and refuses **7 of 7** unanswerable ones. Extracting 30 resumes costs about
**USD 0.11**, against a limit of USD 2.

The scores are probably optimistic. The test sets are small, they were drafted with an AI assistant (see
[AI_USAGE.md](AI_USAGE.md)), and I tuned the system on the same 35 questions I report. The Task 2 gain in correct answers comes from a single question. Extraction is weakest on images
(F1 0.851). Every wrong answer from the final system is to a "which candidates" question, where the model skips or adds a
person.

I also asked all 35 questions twice more without the cache. Both runs scored **26 of 28**, with 7 of 7 correct refusals, so
the reported 27 is the best of three runs.

## 2. Approach

- **Reading.** Text PDFs use their text layer. Scans and images are transcribed by `gemini-3.5-flash-lite`, with local OCR
  as a fallback because the model sometimes returned an empty response.
- **Extraction.** One call per resume, then date normalisation and schema validation. Skills come only from skills-type
  sections and are never inferred from job descriptions, which keeps precision high and labels consistent.
- **Retrieval.** Pages are split at section headings (155 chunks). BM25 and a small local embedding model are combined with
  Reciprocal Rank Fusion: BM25 catches exact names and tools, embeddings catch paraphrases.
- **Answering.** Code, not a model, decides which resumes to search, based on the names in the question. Questions about all
  candidates also get a short table of every profile, because top-K search alone would miss people.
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
| Extraction P, R, F1 | Counts are summed over resumes. Name, email and phone must be equal after normalising case, accents and phone format; a wrong value counts as both a false positive and a false negative. List items are paired one to one by text similarity (0–100): skills ≥ 90, school ≥ 85, company ≥ 85 and job title ≥ 80, project and certificate names ≥ 80. |
| Recall@K, MRR | A hit is a labelled resume page. Recall@K is the share of labelled pages among the first K pages found, averaged over questions. MRR averages 1 / rank of the first hit. Search covers all resumes, without using the names in the question. |
| Evidence recall | Share of hand-marked evidence phrases that appear in the text sent to the model. |
| Correct answers | An LLM judge (Gemini) compares each answer with the reference: every key fact must be there and nothing may contradict it. A refusal counts as wrong. |
| Citation accuracy | Share of citations that point to a labelled resume page. |
| Correct refusals | Share of unanswerable questions where the system returns `answerable: false`. |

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

**LLM judge.** I graded 14 answers by hand: 8 real ones and 6 with deliberately planted errors. The final agreement is 14 of 14
(kappa 1.0). My first pass agreed on only 12 of 14 (kappa 0.71): I had accepted two answers with a wrong number, and changed
them after the AI assistant pointed out the mismatch. So 14 of 14 is not a fully independent result, and the altered answers
were fairly easy to spot.

## 4. Task 2: improving the weakest part

Images have the lowest extraction score, but 9 of the 10 missed items there come from one resume whose skills are written as
sentences, where the label itself is debatable. I chose **answering over several candidates**, because its errors reach the user:

- The model received only 88% of the evidence it needed, and one comparison question was refused although both numbers are
  in the resumes.
- Of 47 citations written by the model, 6 did not match the chunk they named. The code then replaced 3 with a merely similar
  line and dropped 2, leaving one answer with no citation.

Each change was tested alone against the same baseline. `eval` reproduces any column when these environment variables are set:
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

- **A** (3 to 6 chunks) did not fix the refused question, although I expected it to. The system stopped refusing but still
  answered wrongly, because search found the number for only one of the two candidates.
- **A2** fixed it. When a question names two to four people, their full resumes are small enough to send, at 1% more cost.
- **B** looks for a misplaced quote in the rest of the same resume and drops it if it is nowhere. It does not make any answer
  more correct. On top of A2 it replaces 3 irrelevant quotes with the right ones, which the main metrics cannot see
  because they only check the page.

**Does the gain hold up?** Metrics come from cached responses, so I repeated the questions on the final system with an empty
cache (`scripts/repeat_qa.py`; answers are saved in `experiments/repeat_1` and `repeat_2`):

| Final system | Reported run | Repeat 1 | Repeat 2 |
|---|---|---|---|
| Correct answers | 27/28 | 26/28 | 26/28 |
| Correct refusals | 7/7 | 7/7 | 7/7 |
| Citations on a labelled page | 52/52 | 53/54 | 53/53 |
| Model time per question | 2.4 s | 5.0 s | 5.5 s |

- Even at temperature 0, one answer changed in each repeat, and both changes were errors (failure 2 below).
- The run-to-run difference is as large as A2's gain. The question A2 fixed was correct in all three runs, but I did not repeat
  the baseline, so I cannot claim a proven improvement in correct answers.
- Response time doubled with the same settings. The time differences between variants above are therefore mostly service
  load, not an effect of the changes.

I kept both changes: A2 gives the model more of the evidence for 1% more cost, and B gives the reader the right quote for free.

## 5. Failure examples

| # | Input | What happened | Cause and status |
|---|---|---|---|
| 1 | "Which candidates have worked on a chatbot?" | Taylor Foster is missing. | The model was given the right text (a hackathon award mentioning a chatbot) but skipped it. **Not fixed.** Same in all three runs. |
| 2 | "Which candidates have blockchain development experience?" and "Who holds a postgraduate degree?" (repeat runs) | One extra person each: Taylor Foster, whose resume never mentions blockchain, and Trisha Stamm, whose cited quote says "BS in Statistics". | The model adds unsupported names to a list. A quote is not required for each person. **Not fixed.** |
| 3 | "Who achieved the larger percentage cut in database query time, Sarah Nguyen or Vernice Gibson?" | Baseline refused. | With 3 chunks each, search missed both numbers (35% and 40%). Fixed by A2. |
| 4 | "Which candidates state a GPA…?" | Right answer, but Laura Pham's quote was "Digital marketing specialist with 4 years of experience…" | The model took the GPA from the profile table, which has no chunk IDs, and guessed one. Fixed by B. |
| 5 | Resume `14`, Bachelor entry | Extracted "Cornell University". The resume prints no school there. | The model copied the school from the Master's entry. **Not fixed.** |
| 6 | Resume `780`, skills written as sentences; scan `Image_83` | 9 and 4 labelled skills missed, such as "problem solving" and "verbal communication". | The model returns long phrases ("complex cloud network") and skips soft skills. **Not fixed.** |
| 7 | "Who is the best fit for the AI Engineer role…?" | Correct choice, but Daniel Le is called "he". | The resume states no gender. No metric catches this. **Not fixed.** |
| 8 | Evaluation in Docker without a key | Micro F1 fell to 0.70 and correct answers to 8/28, with no error. | Linux compresses PNGs differently, so cached scans were not found, and a missing key counted as an empty resume. Fixed: the cache now uses pixels, and a missing key stops the run. |

## 6. Limitations

- **Small and self-made test data.** Text PDFs score 1.000 partly because I generated them in clean layouts.
- **Labels may lean towards the system.** The 5 scan/image labels began as model drafts. The AI assistant corrected them and
  I checked them against the originals.
- **Some metrics flatter the system.** Quotes are checked by code before scoring, so quote validity (1.0) is guaranteed by
  design. Citation precision checks the page, not whether the quote supports the claim.
- **Questions about all candidates** get only two chunks per person. Four of them still miss some evidence, and the approach would
  not scale to hundreds of resumes.
- **Extraction loses detail**, such as project bullet points and award descriptions. Questions can still use the page text.
- **English only** has been tested.

## 7. Next steps

1. Test on new questions and real-world layouts not used for tuning.
2. For "which candidates" questions, ask about each candidate separately and keep only names backed by a quote. This targets
   failures 1 and 2.
3. Give the profile table its own source IDs, so the model no longer has to guess them. This targets failure 4 at its source.
4. Repeat every experiment several times and report averages, and score whether each quote supports the answer.
