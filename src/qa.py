"""Grounded QA over the index with citations and refusal.

Routing (deterministic, no extra LLM call):
  * question names 1 candidate                -> retrieve only inside that resume
  * names >=2 candidates or is a "who/which/compare/rank/most relevant" question
                                               -> per-candidate retrieval + compact candidate roster
  * otherwise                                  -> global top-K retrieval
The LLM may only cite chunk ids shown in the context; quotes are verified against the chunk text
in code (see config.CITATION_FIX for what happens when a quote is not there), so every returned
quote is real source text.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from rapidfuzz import fuzz

from . import config, llm
from .index import Index
from .normalize import norm_text
from .retrieve import Hit, retrieve

REFUSAL = "I could not find this information in the provided resumes."

QA_SYSTEM = """You answer questions about job candidates using ONLY the resume excerpts in the context.
Each excerpt starts with [chunk_id] and the candidate name. A CANDIDATE ROSTER (structured data extracted from the
same resumes) and a JOB DESCRIPTION may also be given.
Rules:
- If the context does not contain the information needed, set "answerable": false and answer exactly
  "I could not find this information in the provided resumes." Do not use outside knowledge, do not guess.
- Otherwise answer concisely and specifically (names, numbers, dates as written). For questions over several
  candidates, consider every candidate in the context/roster and name each relevant one.
- Support every claim with citations: chunk_id of an excerpt that contains the evidence, and "quote" = a short
  span (<= 25 words) copied VERBATIM from that excerpt.
- For "most relevant / best fit" questions, compare candidates against the job description requirements and
  justify briefly with evidence.
Return JSON: {"answerable": true|false, "answer": "...", "citations": [{"chunk_id": "...", "quote": "..."}]}"""

MULTI_PAT = re.compile(
    r"\b(which|who|whom|compare|comparison|versus|vs\.?|rank|ranking|most|best|least|all candidates|"
    r"how many candidates|any candidate|anyone|each candidate|every candidate|both|either|more|fewer|longest|"
    r"shortest|highest|lowest|relevant|suitable|fit)\b", re.I)
JD_PAT = re.compile(r"\b(job description|jd|role|position|relevant|suitable|fit|hire|hiring|match)\b", re.I)


def _name_tokens(name: str) -> list[str]:
    return [t for t in norm_text(name).split() if len(t) >= 2]


def _id_in_question(rid: str, question: str) -> bool:
    """Does the question refer to this resume by its ID (= file name)?

    File names can be ordinary numbers or words ("8.pdf", "python.pdf"), and "8 years of experience" must not select
    resume 8. Such IDs count only in "resume 8", "CVs 8 and 14" or "8.pdf". IDs with letters and a digit or
    underscore ("Image_37") are distinctive enough on their own.
    """
    q, r = question.lower(), re.escape(rid.lower())
    if re.search(r"[a-z]", rid.lower()) and re.search(r"[\d_]", rid):
        if re.search(r"\d", rid):
            r = r.replace("_", "[_ ]")          # "Image 37"
        return bool(re.search(rf"(?<!\w){r}(?!\w)", q))
    if re.search(rf"(?<!\w){r}\.(pdf|png|jpe?g)\b", q):
        return True
    earlier = r"(?:#?\d+\s*(?:,|&|and|or|vs\.?|with)\s*)*"      # "resumes 8, 25 and 14"
    return bool(re.search(rf"\b(?:resumes?|cvs?|files?|(?:resume[_ ])?ids?)\s*:?\s*{earlier}[#'\"]?{r}(?!\w)", q))


def mentioned_candidates(question: str, profiles: list[dict]) -> list[str]:
    q = f" {norm_text(question)} "
    found = []
    for p in profiles:
        name = p.get("name") or ""
        toks = _name_tokens(name)
        if not toks:
            continue
        full = " ".join(toks)
        hit = f" {full} " in q or _id_in_question(p["resume_id"], question)
        if not hit and len(toks) >= 2:
            # "Minh Anh" for "Nguyen Thi Minh Anh", or "John Smith" without middle name
            hit = f" {' '.join(toks[-2:])} " in q or f" {toks[0]} {toks[-1]} " in q
        if not hit and fuzz.partial_ratio(full, q) >= 92 and len(full) >= 8:
            hit = True
        if hit:
            found.append(p["resume_id"])
    return found


def _roster(profiles: list[dict]) -> str:
    rows = []
    for p in profiles:
        rows.append(json.dumps({
            "resume_id": p["resume_id"], "name": p.get("name"),
            "skills": p.get("skills", [])[:40],
            "experience": [{k: e.get(k) for k in ("title", "company", "start_date", "end_date")} for e in p.get("experience", [])],
            "education": [{k: e.get(k) for k in ("degree", "field_of_study", "institution", "end_date", "gpa")} for e in p.get("education", [])],
            "projects": [x.get("name") for x in p.get("projects", [])],
            "certifications": [x.get("name") for x in p.get("certifications", [])],
        }, ensure_ascii=False))
    return "\n".join(rows)


def build_context(ix: Index, question: str) -> tuple[list[Hit], str, str]:
    """Return (hits, context_text, route)."""
    names = {p["resume_id"]: p.get("name") for p in ix.profiles}
    mentioned = mentioned_candidates(question, ix.profiles)
    multi = bool(MULTI_PAT.search(question)) or len(mentioned) >= 2
    if len(mentioned) == 1:
        route = "single"
        hits = retrieve(ix, question, k=config.TOP_K, resume_ids=set(mentioned))
        multi = False
    elif multi:
        route = "multi"
        pool = mentioned if len(mentioned) >= 2 else list(names)
        per = config.PER_CANDIDATE_K if len(pool) <= 4 else 2
        hits = []
        for rid in pool:
            hits.extend(retrieve(ix, question, k=per, resume_ids={rid}))
        hits.sort(key=lambda h: -h.score)
    else:
        route = "global"
        hits = retrieve(ix, question, k=config.TOP_K)

    parts = []
    if route == "multi":
        pool_profiles = [p for p in ix.profiles if p["resume_id"] in {h.chunk.resume_id for h in hits}] or ix.profiles
        parts.append("CANDIDATE ROSTER (one JSON per candidate):\n" + _roster(pool_profiles))
    if JD_PAT.search(question) and config.JD_PATH.exists():
        parts.append("JOB DESCRIPTION:\n" + config.JD_PATH.read_text(encoding="utf-8"))
    ex = []
    for h in hits:
        c = h.chunk
        ex.append(f"[{c.chunk_id}] candidate={names.get(c.resume_id) or c.resume_id} resume_id={c.resume_id} "
                  f"page={c.page} section={c.section}\n{c.text}")
    parts.append("RESUME EXCERPTS:\n" + "\n\n".join(ex))
    return hits, "\n\n".join(parts), route


def _verify_quote(quote: str, chunk_text: str) -> str:
    """Return a span that really exists in chunk_text: the quote itself if present, otherwise the best line."""
    q = (quote or "").strip().strip('"').strip()
    if q and q in chunk_text:
        return q
    if q:
        nq = norm_text(q)
        for line in chunk_text.splitlines():
            if nq and nq in norm_text(line):
                return line.strip()
    lines = [l.strip() for l in chunk_text.splitlines() if l.strip()]
    if not lines:
        return chunk_text[:200]
    best = max(lines, key=lambda l: fuzz.partial_ratio(norm_text(q), norm_text(l)) if q else 0)
    return best[:300]


def _find_quote(quote: str, chunk_text: str, max_lines: int = 6) -> str | None:
    """Return the span of chunk_text that holds the quote, or None.

    PDF text wraps lines and models reorder them, so the quote counts as found when every line of it occurs
    inside one short window of consecutive source lines; the smallest such window is returned, verbatim.
    """
    q = (quote or "").strip().strip('"').strip()
    parts = [p for p in (norm_text(l) for l in q.splitlines()) if p]
    if not parts:
        return None
    if q in chunk_text:
        return q
    lines = [l.strip() for l in chunk_text.splitlines() if l.strip()]
    for size in range(1, max_lines + 1):
        for i in range(len(lines) - size + 1):
            window = norm_text(" ".join(lines[i:i + size]))
            if all(p in window for p in parts):
                return "\n".join(lines[i:i + size])
    return None


def _resolve_citation(ix: Index, given: dict, chunk_id: str, quote: str):
    """Turn a raw model citation into (chunk, real quote, status); chunk is None when it is dropped."""
    ch = given.get(chunk_id)
    if config.CITATION_FIX == "relocate":
        rid = ch.resume_id if ch else chunk_id.split(":")[0]
        # named chunk first, then the rest of the SAME resume: a quote is never moved to another candidate
        for c in ([ch] if ch else []) + [c for c in ix.chunks if c.resume_id == rid and c is not ch]:
            found = _find_quote(quote, c.text)
            if found:
                return c, found, "kept" if c is ch else "relocated"
        return None, None, "dropped"
    if ch is None:
        return None, None, "dropped"
    return ch, _verify_quote(quote, ch.text), "kept" if _find_quote(quote, ch.text) else "substituted"


def answer_question(ix: Index, qid: str, question: str) -> dict:
    hits, context, route = build_context(ix, question)
    prompt = f"{context}\n\nQUESTION: {question}"
    try:
        out = llm.parse_json(llm.generate("qa", QA_SYSTEM, [prompt]))
        if isinstance(out, list):
            out = out[0] if out else {}
    except Exception as e:  # noqa: BLE001
        out = {"answerable": False, "answer": REFUSAL, "citations": [], "_error": str(e)[:200]}
    answerable = bool(out.get("answerable", True))
    answer = str(out.get("answer") or "").strip()
    if not answerable or not answer:
        return {"id": qid, "answer": REFUSAL, "citations": [], "answerable": False,
                "_debug": {"route": route, "retrieved": [h.chunk.chunk_id for h in hits], "error": out.get("_error")}}
    citations, seen = [], set()
    valid = {h.chunk.chunk_id: h.chunk for h in hits}
    raw = [{"chunk_id": str(c.get("chunk_id", "")).strip("[] "), "quote": str(c.get("quote", ""))}
           for c in out.get("citations") or [] if isinstance(c, dict)]
    for c in raw:
        ch, quote, c["status"] = _resolve_citation(ix, valid, c["chunk_id"], c["quote"])
        if ch is None:
            continue
        key = (ch.resume_id, ch.page, quote)
        if key in seen:
            continue
        seen.add(key)
        citations.append({"resume_id": ch.resume_id, "page": ch.page, "quote": quote})
    return {"id": qid, "answer": answer, "citations": citations, "answerable": True,
            "_debug": {"route": route, "retrieved": [h.chunk.chunk_id for h in hits], "raw_citations": raw}}


def read_questions(path: Path) -> list[dict]:
    qs = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        qid = str(d.get("id", f"q{i}"))
        q = d.get("question") or d.get("q") or d.get("text")
        if not q:
            raise SystemExit(f"{path}:{i}: no 'question' field")
        qs.append({"id": qid, "question": q})
    return qs


def run_ask(questions_path: Path, output_path: Path, index_dir: Path | None = None, keep_debug: bool = False) -> list[dict]:
    ix = Index(index_dir)
    qs = read_questions(questions_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    answers = []
    with open(output_path, "w", encoding="utf-8") as f:
        for i, q in enumerate(qs, 1):
            a = answer_question(ix, q["id"], q["question"])
            answers.append(a)
            row = a if keep_debug else {k: v for k, v in a.items() if not k.startswith("_")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(qs)}] {q['id']} ({a['_debug']['route']}) answerable={a['answerable']} "
                  f"cites={len(a['citations'])}: {a['answer']}")
    failed = [a["id"] for a in answers if a["_debug"].get("error")]
    if failed:
        print(f"WARNING: {len(failed)} question(s) were answered with a refusal because the LLM call failed: {failed}. "
              f"Failures are not cached - re-run the same command to retry them.")
    return answers
