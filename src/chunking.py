"""Split page texts into retrievable chunks. Every chunk keeps resume_id + page for citations.

section (baseline): split at detected section headings (Experience, Education, Skills, ...).
token  (variant)  : fixed windows of ~N words with overlap, ignoring structure.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .normalize import norm_text

HEADINGS = {
    "summary": ["summary", "profile", "about me", "about", "objective", "career objective", "professional summary",
                "muc tieu", "gioi thieu", "tom tat"],
    "experience": ["experience", "work experience", "professional experience", "employment", "work history",
                   "internship", "internships", "kinh nghiem", "kinh nghiem lam viec"],
    "education": ["education", "academic background", "hoc van", "trinh do hoc van"],
    "skills": ["skills", "technical skills", "skill", "core skills", "competencies", "tech stack", "ky nang",
               "languages", "tools", "technologies"],
    "projects": ["projects", "personal projects", "academic projects", "project", "du an"],
    "certifications": ["certifications", "certificates", "certification", "licenses", "awards",
                       "honors", "achievements", "chung chi", "giai thuong", "awards certifications"],
    "contact": ["contact", "contact information", "lien he", "thong tin lien he"],
    "activities": ["activities", "extracurricular activities", "volunteer", "volunteering", "hoat dong",
                   "interests", "hobbies", "so thich", "references", "publications"],
}
_HEAD_LOOKUP = {h: sec for sec, hs in HEADINGS.items() for h in hs}


@dataclass
class Chunk:
    chunk_id: str
    resume_id: str
    page: int
    section: str
    text: str
    candidate: str | None = None

    def search_text(self) -> str:
        """Text used for indexing: the candidate name and section are prepended so that
        'what did <name> do at ...' style questions also match on the name."""
        return f"Candidate: {self.candidate or self.resume_id} | Section: {self.section}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def detect_heading(line: str) -> str | None:
    s = norm_text(line).replace("&", " ").strip(" :")
    s = re.sub(r"\s+", " ", s)
    if not s or len(s) > 40:
        return None
    if s in _HEAD_LOOKUP:
        return _HEAD_LOOKUP[s]
    # tolerate e.g. "work experience:" / "skills & tools" / "projects (selected)"
    for h, sec in _HEAD_LOOKUP.items():
        if len(h) > 4 and s.startswith(h) and len(s) - len(h) <= 12:
            return sec
    return None


def section_chunks(resume_id: str, page: int, text: str, candidate: str | None,
                   max_words: int = 220) -> list[Chunk]:
    blocks, cur_sec, cur = [], "header" if page == 1 else "continued", []
    for line in text.splitlines():
        sec = detect_heading(line)
        if sec:
            if any(l.strip() for l in cur):
                blocks.append((cur_sec, cur))
            cur_sec, cur = sec, [line]
        else:
            cur.append(line)
    if any(l.strip() for l in cur):
        blocks.append((cur_sec, cur))
    chunks = []
    for sec, lines in blocks:
        # long sections (e.g. 4 jobs) are split on blank lines / at max_words to keep chunks focused
        buf, n = [], 0
        for line in lines:
            w = len(line.split())
            if buf and n + w > max_words:
                chunks.append((sec, "\n".join(buf)))
                buf, n = [], 0
            buf.append(line)
            n += w
        if buf:
            chunks.append((sec, "\n".join(buf)))
    return [Chunk(f"{resume_id}:p{page}:c{i}", resume_id, page, sec, t.strip(), candidate)
            for i, (sec, t) in enumerate(chunks) if t.strip()]


def token_chunks(resume_id: str, page: int, text: str, candidate: str | None,
                 size: int = 120, overlap: int = 30) -> list[Chunk]:
    lines = [l for l in text.splitlines() if l.strip()]
    words_per_line = [(l, len(l.split())) for l in lines]
    chunks, start = [], 0
    # windows over lines (keeps quotes as contiguous source text)
    i = 0
    while i < len(words_per_line):
        buf, n, j = [], 0, i
        while j < len(words_per_line) and (n < size or not buf):
            buf.append(words_per_line[j][0])
            n += words_per_line[j][1]
            j += 1
        chunks.append("\n".join(buf))
        if j >= len(words_per_line):
            break
        # step back so that ~overlap words are shared
        back, k = 0, j
        while k > i + 1 and back < overlap:
            k -= 1
            back += words_per_line[k][1]
        i = k
    return [Chunk(f"{resume_id}:p{page}:t{n}", resume_id, page, "window", t, candidate)
            for n, t in enumerate(chunks)]


def chunk_resume(resume: dict, strategy: str = "section") -> list[Chunk]:
    rid, name = resume["resume_id"], resume.get("name")
    fn = section_chunks if strategy == "section" else token_chunks
    out = []
    for p in resume.get("meta", {}).get("pages", []):
        out.extend(fn(rid, p["page"], p["text"], name))
    return out
