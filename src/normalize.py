"""Deterministic post-processing of LLM output, shared by extraction and evaluation."""
from __future__ import annotations

import re
import unicodedata

LIST_FIELDS = ["education", "experience", "skills", "projects", "certifications"]
SCALAR_FIELDS = ["name", "email", "phone"]

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_PRESENT = {"present", "current", "now", "today", "hiện tại", "nay", "ongoing"}


def strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def norm_text(s) -> str:
    """Lower-case, accent-free, punctuation-free, single-spaced text used for matching."""
    if s is None:
        return ""
    s = strip_accents(str(s)).lower()
    s = re.sub(r"[^a-z0-9+#.@ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip(" .")


def norm_email(s):
    if not s:
        return None
    s = str(s).strip().lower().replace("mailto:", "")
    s = re.sub(r"\s+", "", s)
    m = re.search(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", s)
    return m.group(0) if m else s


def phone_digits(s) -> str:
    """Digits only, with a leading country code 84 mapped to 0 (so +84 912 ... == 0912 ...)."""
    if not s:
        return ""
    d = re.sub(r"\D", "", str(s))
    if d.startswith("84") and len(d) >= 11:
        d = "0" + d[2:]
    return d


def norm_date(s):
    """Map free-form dates to YYYY / YYYY-MM / 'Present'. Unknown formats are returned unchanged."""
    if s is None:
        return None
    raw = str(s).strip()
    if not raw:
        return None
    low = strip_accents(raw).lower()
    if low in _PRESENT or any(p in low for p in ("present", "current")):
        return "Present"
    m = re.match(r"^(\d{4})[-/.](\d{1,2})", low)                    # 2021-03
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}"
    m = re.match(r"^(\d{1,2})[-/.](\d{4})$", low)                   # 03/2021
    if m:
        return f"{m.group(2)}-{int(m.group(1)):02d}"
    m = re.match(r"^([a-z]{3})[a-z]*\.?\s+(\d{4})$", low)           # Mar 2021 / March 2021
    if m and m.group(1) in _MONTHS:
        return f"{m.group(2)}-{_MONTHS[m.group(1)]:02d}"
    m = re.match(r"^(\d{4})$", low)
    if m:
        return m.group(1)
    return raw


def _clean_str(v):
    if v is None:
        return None
    if isinstance(v, (list, dict)):
        v = ", ".join(map(str, v)) if isinstance(v, list) else str(v)
    v = re.sub(r"\s+", " ", str(v)).strip()
    return v if v and v.lower() not in {"null", "none", "n/a", "na", "-", "unknown"} else None


def _clean_list_of_str(v) -> list[str]:
    if not v:
        return []
    if isinstance(v, str):
        v = re.split(r"[,;\n•|]", v)
    out, seen = [], set()
    for x in v:
        x = _clean_str(x)
        if x and norm_text(x) not in seen:
            seen.add(norm_text(x))
            out.append(x)
    return out


ITEM_FIELDS = {
    "education": (["institution", "degree", "field_of_study", "start_date", "end_date", "gpa"], []),
    "experience": (["company", "title", "location", "start_date", "end_date"], ["highlights"]),
    "projects": (["name", "description", "start_date", "end_date"], ["technologies"]),
    "certifications": (["name", "issuer", "date"], []),
}


def normalize_resume(data: dict) -> dict:
    """Coerce an LLM dict into the schema: types, nulls, dates, dedupe."""
    out = {
        "name": _clean_str(data.get("name")),
        "email": norm_email(_clean_str(data.get("email"))),
        "phone": _clean_str(data.get("phone")),
        "location": _clean_str(data.get("location")),
        "links": _clean_list_of_str(data.get("links")),
        "summary": _clean_str(data.get("summary")),
        "skills": _clean_list_of_str(data.get("skills")),
    }
    for fld, (scalars, lists) in ITEM_FIELDS.items():
        items = data.get(fld) or []
        if isinstance(items, dict):
            items = [items]
        clean = []
        for it in items:
            if isinstance(it, str):
                it = {scalars[0]: it}
            if not isinstance(it, dict):
                continue
            c = {k: _clean_str(it.get(k)) for k in scalars}
            for k in c:
                if k.endswith("date"):
                    c[k] = norm_date(c[k])
            for k in lists:
                c[k] = _clean_list_of_str(it.get(k))
            if any(c[k] for k in scalars[:2]):
                clean.append(c)
        out[fld] = clean
    return out
