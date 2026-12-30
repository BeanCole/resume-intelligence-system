"""Field-level precision / recall / F1 for information extraction.

Scalars (name, email, phone): one value per resume, compared after normalization
  name  -> accent-free, lower-case, whitespace-collapsed exact match
  email -> lower-case exact match
  phone -> digits only (+84 -> 0) exact match
  TP: pred == gold (both non-null). A wrong non-null prediction counts as FP *and* FN.
  pred null & gold null -> ignored (nothing to find).

Lists: items are matched one-to-one (greedy, highest similarity first) on a key:
  skills          -> the skill string            (rapidfuzz ratio >= 90 on normalized text)
  education       -> institution                 (token_set_ratio >= 85)
  experience      -> company AND title           (company >= 85 and title >= 80;
                                                  title only when neither side has a company)
  projects        -> name                        (token_set_ratio >= 80)
  certifications  -> name                        (token_set_ratio >= 80)
  TP = matched pairs, FP = unmatched predictions, FN = unmatched gold items.
Counts are summed over resumes (micro average) per field. For matched experience/education items we
also report date accuracy (start_date and end_date both equal after date normalization).

skills_lenient (reported next to the strict score, never replacing it): a skill also matches when one
normalized phrase contains the other as whole words ("ITIL support framework" ~ "ITIL"), because the
same skill can be cut into keywords at different granularity.
"""
from __future__ import annotations

from rapidfuzz import fuzz

from ..normalize import norm_date, norm_email, norm_text, phone_digits

SCALAR_NORM = {
    "name": lambda v: norm_text(v) or None,
    "email": lambda v: norm_email(v) or None,
    "phone": lambda v: phone_digits(v) or None,
}


def _sim(a, b, scorer=fuzz.token_set_ratio) -> float:
    a, b = norm_text(a), norm_text(b)
    if not a or not b:
        return 0.0
    return scorer(a, b)


def _contains_words(a: str, b: str) -> bool:
    """True if the shorter phrase appears inside the longer one as whole words."""
    a, b = norm_text(a), norm_text(b)
    if not a or not b:
        return False
    short, long_ = sorted((a, b), key=len)
    return f" {short} " in f" {long_} "


def _item_score(field: str, p, g) -> float:
    """Similarity in [0, 100] or -1 if the pair must not be matched."""
    if field == "skills_lenient":
        s = _sim(p, g, fuzz.ratio)
        if s >= 90:
            return s
        return 50.0 if _contains_words(p, g) else -1
    if field == "skills":
        s = _sim(p, g, fuzz.ratio)
        return s if s >= 90 else -1
    if field == "education":
        s = _sim(p.get("institution"), g.get("institution"))
        return s if s >= 85 else -1
    if field == "experience":
        st = _sim(p.get("title"), g.get("title"))
        if not norm_text(p.get("company")) and not norm_text(g.get("company")):
            # some resumes list positions without a company name: match on title alone
            return st if st >= 80 else -1
        sc = _sim(p.get("company"), g.get("company"))
        return (sc + st) / 2 if sc >= 85 and st >= 80 else -1
    s = _sim(p.get("name"), g.get("name"))
    return s if s >= 80 else -1


def match_items(field: str, pred: list, gold: list) -> list[tuple[int, int]]:
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            s = _item_score(field, p, g)
            if s >= 0:
                pairs.append((s, i, j))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_p, used_g, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            out.append((i, j))
    return out


def _prf(tp, fp, fn) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if (p is not None and r is not None) else None)
    return {"precision": _r(p), "recall": _r(r), "f1": _r(f), "tp": tp, "fp": fp, "fn": fn}


def _r(x):
    return None if x is None else round(x, 4)


def evaluate_ie(preds: dict[str, dict], gold: dict[str, dict]) -> tuple[dict, list[dict]]:
    """preds/gold: resume_id -> resume dict. Returns (metrics, per-item error records)."""
    counts = {f: [0, 0, 0] for f in list(SCALAR_NORM) + ["education", "experience", "skills", "projects", "certifications"]}
    date_ok = {"education": [0, 0], "experience": [0, 0]}
    by_type: dict[str, list[int]] = {}
    errors = []
    missing = [rid for rid in gold if rid not in preds]
    for rid, g in gold.items():
        p = preds.get(rid, {})
        ftype = p.get("meta", {}).get("file_type", "missing")
        bt = by_type.setdefault(ftype, [0, 0, 0])
        for f, normf in SCALAR_NORM.items():
            pv, gv = normf(p.get(f)), normf(g.get(f))
            if gv and pv == gv:
                d = (1, 0, 0)
            else:
                d = (0, int(bool(pv)), int(bool(gv)))
                if pv or gv:
                    errors.append({"resume_id": rid, "file_type": ftype, "field": f, "pred": p.get(f), "gold": g.get(f)})
            for k in range(3):
                counts[f][k] += d[k]
                bt[k] += d[k]
        for f in ["education", "experience", "skills", "projects", "certifications"]:
            pl, gl = p.get(f) or [], g.get(f) or []
            m = match_items(f, pl, gl)
            tp, fp, fn = len(m), len(pl) - len(m), len(gl) - len(m)
            for k, v in enumerate((tp, fp, fn)):
                counts[f][k] += v
                bt[k] += v
            mi, mj = {i for i, _ in m}, {j for _, j in m}
            for i, it in enumerate(pl):
                if i not in mi:
                    errors.append({"resume_id": rid, "file_type": ftype, "field": f, "type": "FP", "pred": it})
            for j, it in enumerate(gl):
                if j not in mj:
                    errors.append({"resume_id": rid, "file_type": ftype, "field": f, "type": "FN", "gold": it})
            if f in date_ok:
                for i, j in m:
                    ok = all(norm_date(pl[i].get(k)) == norm_date(gl[j].get(k)) for k in ("start_date", "end_date"))
                    date_ok[f][0] += int(ok)
                    date_ok[f][1] += 1
                    if not ok:
                        errors.append({"resume_id": rid, "file_type": ftype, "field": f"{f}.dates",
                                       "pred": [pl[i].get("start_date"), pl[i].get("end_date")],
                                       "gold": [gl[j].get("start_date"), gl[j].get("end_date")]})
    per_field = {f: _prf(*c) for f, c in counts.items()}
    # lenient skills: reported separately, not part of micro/macro averages
    lt = [0, 0, 0]
    for rid, g in gold.items():
        pl, gl = preds.get(rid, {}).get("skills") or [], g.get("skills") or []
        n = len(match_items("skills_lenient", pl, gl))
        lt[0] += n; lt[1] += len(pl) - n; lt[2] += len(gl) - n
    tot = [sum(c[k] for c in counts.values()) for k in range(3)]
    f1s = [v["f1"] for v in per_field.values() if v["f1"] is not None]
    metrics = {
        "n_resumes": len(gold),
        "missing_predictions": missing,
        "per_field": per_field,
        "micro": _prf(*tot),
        "macro_f1": _r(sum(f1s) / len(f1s)) if f1s else None,
        "skills_lenient": _prf(*lt),
        "by_file_type": {t: _prf(*c) for t, c in sorted(by_type.items())},
        "date_accuracy_of_matched_items": {f: _r(a / n) if n else None for f, (a, n) in date_ok.items()},
    }
    return metrics, errors
