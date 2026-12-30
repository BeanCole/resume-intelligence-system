"""Compare two saved eval runs (folders with metrics.json, details.json, answers.jsonl).

    python scripts/compare_runs.py experiments/baseline experiments/A2_per_candidate_all
"""
import json
import sys
from pathlib import Path


def load(folder):
    p = Path(folder)
    js = lambda f: json.loads((p / f).read_text(encoding="utf-8"))
    ans = {}
    for line in (p / "answers.jsonl").read_text(encoding="utf-8").splitlines():
        a = json.loads(line)
        ans[a["id"]] = a
    d = js("details.json")
    return js("metrics.json"), {r["id"]: r for r in d["qa"]}, {r["id"]: r for r in d["retrieval"]}, ans


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    (mb, qb, rb, ab), (ma, qa, ra, aa) = load(sys.argv[1]), load(sys.argv[2])
    print("config:", {k: (mb["config"].get(k), v) for k, v in ma["config"].items() if mb["config"].get(k) != v})
    for s in ("information_extraction", "retrieval", "qa"):
        for k in ma[s]:
            if mb[s].get(k) != ma[s][k]:
                print(f"{s}.{k}: {mb[s].get(k)} -> {ma[s][k]}")
    for name, m in (("before", mb), ("after", ma)):
        print(name, "qa:", m["cost_latency"]["llm"]["by_tag"]["qa"], "total $", m["cost_latency"]["llm"]["estimated_paid_cost_usd"])
    for q in aa:
        b, a = ab[q], aa[q]
        if (b["answer"], b["citations"], b["answerable"]) == (a["answer"], a["citations"], a["answerable"]) and qb[q]["verdict"] == qa[q]["verdict"]:
            continue
        print(f"\n{q}: {qb[q]['verdict']} -> {qa[q]['verdict']} | evidence {rb.get(q, {}).get('evidence_recall')} -> {ra.get(q, {}).get('evidence_recall')}"
              f" | chunks {len(b['_debug']['retrieved'])} -> {len(a['_debug']['retrieved'])}")
        print("  before:", b["answer"])
        print("  after :", a["answer"])
        print("  cites :", [(c["resume_id"], c["page"], c["quote"][:90]) for c in a["citations"]])
        print("  invalid raw citations:", qa[q].get("invalid_raw_citations"), "| missed evidence:", ra.get(q, {}).get("evidence_missed"))


if __name__ == "__main__":
    main()
