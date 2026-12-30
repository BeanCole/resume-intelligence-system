"""LLM-as-judge for answer correctness + its validation against human verdicts."""
from __future__ import annotations

import json
from pathlib import Path

from .. import llm

JUDGE_SYSTEM = """You grade answers of a resume question-answering system against a reference answer.
Verdict "correct" if the system answer contains all key facts of the reference (names, numbers, dates, entities)
and does not state anything that contradicts it. Extra correct detail is fine. Wording and order do not matter.
For list questions every item of the reference must be present and no clearly wrong item added.
Verdict "incorrect" otherwise (missing key fact, wrong fact, wrong candidate, or a refusal).
Return JSON: {"verdict": "correct"|"incorrect", "reason": "<one sentence>"}"""


def judge(question: str, reference: str, answer: str) -> dict:
    prompt = f"QUESTION: {question}\nREFERENCE ANSWER: {reference}\nSYSTEM ANSWER: {answer}"
    try:
        out = llm.parse_json(llm.generate("judge", JUDGE_SYSTEM, [prompt], max_output_tokens=512))
        v = str(out.get("verdict", "")).lower()
        return {"verdict": "correct" if v == "correct" else "incorrect", "reason": out.get("reason", "")}
    except Exception as e:  # noqa: BLE001
        return {"verdict": "incorrect", "reason": f"judge error: {e}"[:200]}


def validate_judge(path: Path) -> dict | None:
    """labels/judge_manual.jsonl lines: {id, question, reference, system_answer, human_verdict: correct|incorrect}.
    The triples are frozen in the file, so agreement does not drift when the system changes."""
    path = Path(path)
    if not path.exists():
        return None
    items = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = [i for i in items if i.get("human_verdict") in ("correct", "incorrect")]
    if not items:
        return None
    tp = tn = fp = fn = 0
    disagreements = []
    for it in items:
        j = judge(it["question"], it["reference"], it["system_answer"])["verdict"]
        h = it["human_verdict"]
        tp += j == h == "correct"
        tn += j == h == "incorrect"
        fp += j == "correct" and h == "incorrect"
        fn += j == "incorrect" and h == "correct"
        if j != h:
            disagreements.append({"id": it["id"], "human": h, "judge": j})
    n = len(items)
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return {"n_items": n, "agreement": round(po, 4), "cohen_kappa": round(kappa, 4),
            "judge_correct_human_incorrect": fp, "judge_incorrect_human_correct": fn,
            "disagreements": disagreements}
