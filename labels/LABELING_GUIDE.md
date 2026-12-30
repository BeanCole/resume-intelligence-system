# Labeling guide (ie_gold.json)

Ground truth = what is **written on the resume**, not what the system extracted.
Drafts in `labels/drafts/` are pre-filled by the system to save typing; every field must be checked
against the original file and corrected. When a draft is done, set `"_reviewed": true` and run
`python scripts/build_ie_gold.py`.

## Conventions

| Field | Rule |
|---|---|
| `name` | As written (case does not matter for scoring). |
| `email`, `phone` | Candidate's own contact only. Not on the resume → `null`. Phone as written. |
| `education` | One item per degree/school. `institution` required; `degree`, `field_of_study`, `gpa` if written. |
| `experience` | Jobs / internships only (not personal projects). `company` + `title` required. |
| `skills` | Only from skills-type sections (Skills, Tools, Expertise, Technologies, Core Qualifications...). One item per skill; split "Python, SQL". Sentences → short keyword phrases (1–4 words). **Spoken languages are not skills.** Soft-skill "strengths" sections with paragraphs are not skills. |
| `projects` | Personal / academic / side projects that are not a job. |
| `certifications` | Certificates, licenses, language test results (IELTS, TOEIC, JLPT). |
| dates | `YYYY-MM` if month is known, `YYYY` if only the year, `Present` for ongoing, `null` if absent. |

Missing scalar → `null`; missing list → `[]`. Never add information that is not on the page.

## How each field is scored
See `src/evaluation/ie_metrics.py`: scalars exact after normalization; list items matched one-to-one
with fuzzy matching (skills ratio ≥ 90; education by institution; experience by company + title;
projects / certifications by name). `highlights`, `location`, `description` are **not** scored.
