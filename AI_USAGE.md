# AI usage

## Tools

| Tool | Used for |
|---|---|
| Claude Code (Claude Opus 5.5 and 5.6) | Planning, almost all code, drafts of the labels and questions, running experiments, drafts of the documents |
| Claude (web) | A second review of the finished repository |
| Gemini `gemini-3.5-flash-lite` | Part of the system itself: transcribes scans, extracts fields, answers questions, and judges answers |

## Who did what

The AI assistant wrote nearly all of the code. We worked in small steps: it explained each step, and I approved it before the
next one.

**What I did**

- Selected the 16 scans and images from a public Kaggle dataset, converted 7 of them to PNG, and set up the API key and Docker.
- Decided the scope and labelling rules: IT-focused resumes in English; long skill sentences become keywords; spoken languages are not
  skills, and language certificates count as certifications; a school that is not printed stays null.
- Checked the 5 scan/image label drafts against the original files and approved them.
- Graded the 14 answers used to validate the LLM judge.
- Chose which experiments to run and which changes to keep.

**What the AI did that needs to be known when reading the scores**

- It invented the 8 personas and drafted the 35 questions, their reference answers and the job description. I approved them.
- It planted the errors in 6 of the 14 answers I graded. After my first pass it pointed out two wrong numbers I had missed, and I
  changed those verdicts. Both passes are saved in `labels/judge_manual.jsonl`.

## Key prompts

My prompts were in Vietnamese; these are translations.

| Prompt | Result |
|---|---|
| "Read the assignment and break the work down, then we will do it together." | The plan and the order of work |
| "Some resumes have skills written as long sentences. Can we filter keywords out of them?" | A new extraction rule; one resume with its skills written as sentences went from 0 to 12 extracted skills |
| "Try searching 6 passages per person", then "try taking all the passages" | Two experiments on questions that compare candidates. Six passages per person did not fix the wrong answer; giving the model each full resume did, so that is the final setting (Task 2 in [REPORT.md](REPORT.md)). |
| "The answers are exactly the same every time. Is that OK? It looks like it knows the answers in advance." | Two repeat runs without the cache, which showed that the reported 27/28 was the best of three runs |

The prompts used inside the system are in the code: `EXTRACT_SYSTEM` in `src/extract.py`, `TRANSCRIBE_SYSTEM` in
`src/loaders.py`, `QA_SYSTEM` in `src/qa.py` and `JUDGE_SYSTEM` in `src/evaluation/judge.py`.

## A case where the AI was wrong

**What it said.** Resume `780.png` lists the skill "AW". The assistant told me this was a reading error: the vision model had dropped
the "S" from "AWS", so I should correct the label to "AWS".

**How I found out.** I compared the draft with the original image. The resume itself prints "AW". The vision model had copied it
correctly, and the assistant had explained the "error" without looking at the image.

**What changed.** The label stays "AW". We also wrote down a rule: labels record what is printed, typos included. Correcting it
would have marked the system wrong for reading the page correctly.

**Other mistakes**

- The assistant predicted that giving the model 6 passages per candidate instead of 3 would fix a question it had wrongly refused. The
  experiment showed it did not.
- Its first version ran correctly on Windows, but in Docker without a key it scored 8 of 28 without reporting an error. Linux
  compresses PNG images differently, so the cached scans were not found and counted as empty resumes. We found this only by running
  the container and comparing the numbers. The cache now compares pixels, and a missing key stops the run.
- It read the "8" in "Who has 8 years of experience?" as resume `8.png` and searched only that file. I found this by asking a second
  AI assistant (Claude on the web) to review the repository.

What I take from this: check the AI's explanation against the source, not only its result.
