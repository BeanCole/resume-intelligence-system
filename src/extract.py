"""Information extraction: document text -> Gemini (JSON) -> normalize -> validate against resume.schema.json."""
from __future__ import annotations

import json
import time
from pathlib import Path

import jsonschema

from . import config, llm
from .loaders import Document, assign_ids, file_digest, list_resumes, load_document
from .normalize import normalize_resume

EXTRACT_SYSTEM = """You extract structured data from a resume. Return ONE JSON object, no prose.
Rules:
- Use ONLY information written in the resume. Never guess or invent. Missing scalar -> null, missing list -> [].
- Copy names, companies, schools, titles, skills exactly as written (keep original language and accents).
- email: the candidate's e-mail; phone: the candidate's phone number as written.
- Dates: "YYYY-MM" when month is known, "YYYY" when only the year is known, "Present" for ongoing.
- experience = jobs / internships / work positions (NOT personal or school projects).
- projects = personal, academic or side projects (incl. hackathons) that are not a job.
- skills = flat list of individual skills/tools/languages (split "Python, SQL" into two items). Take them only from
  skills-type sections (Skills, Tools, Expertise, Technologies, Core Qualifications, Competencies...).
  Spoken/human languages (English, Spanish, Japanese...) are NOT skills: leave them out. A language test result
  or certificate (IELTS 7.0, TOEIC 850, JLPT N3) goes to certifications. Do not infer
  skills from job descriptions. If such a section is written as sentences, extract the concrete skills, tools and
  competencies those sentences mention as short keyword phrases of 1-4 words (e.g. "Proficient with Unix/Linux
  including SSH" -> "Unix/Linux", "SSH"); never copy whole sentences.
- certifications = certificates, licenses, awards-with-certificate (e.g. "AWS Certified Cloud Practitioner", "IELTS 7.0").
- The text may come from OCR and multi-column layouts can be interleaved: reconstruct which lines belong together.
JSON shape:
{"name": str|null, "email": str|null, "phone": str|null, "location": str|null, "links": [str], "summary": str|null,
 "education": [{"institution": str, "degree": str|null, "field_of_study": str|null, "start_date": str|null, "end_date": str|null, "gpa": str|null}],
 "experience": [{"company": str|null, "title": str|null, "location": str|null, "start_date": str|null, "end_date": str|null, "highlights": [str]}],
 "skills": [str],
 "projects": [{"name": str, "description": str|null, "technologies": [str], "start_date": str|null, "end_date": str|null}],
 "certifications": [{"name": str, "issuer": str|null, "date": str|null}]}"""

_SCHEMA = None


def schema() -> dict:
    global _SCHEMA
    if _SCHEMA is None:
        _SCHEMA = json.loads(config.SCHEMA_PATH.read_text(encoding="utf-8"))
    return _SCHEMA


def extract_document(doc: Document) -> dict:
    warnings = []
    text = doc.full_text
    if len(text.strip()) < 50:
        warnings.append("very little text recovered from document")
    try:
        raw = llm.parse_json(llm.generate("extract", EXTRACT_SYSTEM, [f"RESUME TEXT:\n{text}"]))
    except Exception as e:  # noqa: BLE001 - keep going on one bad file, report it
        warnings.append(f"extraction failed: {type(e).__name__}: {str(e)[:200]}")
        raw = {}
    if isinstance(raw, list):
        raw = raw[0] if raw and isinstance(raw[0], dict) else {}
    result = {"resume_id": doc.resume_id, **normalize_resume(raw)}
    result["meta"] = {
        "source_file": Path(doc.path).name,
        "source_sha256": file_digest(doc.path),
        "file_type": doc.file_type,
        "num_pages": len(doc.pages),
        "pages": [{"page": p.num, "text": p.text, "source": p.source} for p in doc.pages],
        "warnings": warnings,
    }
    jsonschema.validate(result, schema())
    return result


def run_extract(input_dir: Path, output_dir: Path, scan_source: str | None = None) -> list[dict]:
    files = list_resumes(input_dir)
    if not files:
        raise SystemExit(f"No resumes (.pdf/.png/.jpg) found in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    ids = assign_ids(files)
    results = []
    for i, f in enumerate(files, 1):
        t0 = time.time()
        try:
            doc = load_document(f, scan_source, ids[f])
            res = extract_document(doc)
        except Exception as e:  # noqa: BLE001 - one unreadable file must not stop the batch
            print(f"[{i}/{len(files)}] {f.name}: FAILED {type(e).__name__}: {e}")
            res = {"resume_id": ids[f], **normalize_resume({}),
                   "meta": {"source_file": f.name, "num_pages": 0, "pages": [],
                            "warnings": [f"load failed: {type(e).__name__}: {str(e)[:200]}"]}}
        (output_dir / f"{res['resume_id']}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(res)
        print(f"[{i}/{len(files)}] {f.name} ({res['meta'].get('file_type', '?')}) -> {res['name']!r} "
              f"exp={len(res['experience'])} skills={len(res['skills'])} ({time.time() - t0:.1f}s)")
    failed = [r["resume_id"] for r in results if any("failed" in w for w in r["meta"].get("warnings", []))]
    if failed:
        print(f"WARNING: extraction failed for {len(failed)} resume(s): {failed}. "
              f"Failures are not cached - re-run the same command to retry them.")
    return results
