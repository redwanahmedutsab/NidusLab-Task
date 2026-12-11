"""Run tests/questions.json.
  python scripts/evaluate.py retrieval          -> no LLM needed: is the right page/table/figure among the top-k chunks?
  python scripts/evaluate.py full               -> calls your LLM through the real pipeline; checks keywords + sources.
  python scripts/evaluate.py full --write-report [--sleep 2]
        -> also saves every answer to tests/results_full.json and fills the RESULTS block of TEST_REPORT.md
           (--sleep N waits N seconds between questions, useful on free API tiers).
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")
from app.llm import LLMError
from app.main import get_store
from app.qa import IDK, MIN_SIM, TOP_K, answer_question

ap = argparse.ArgumentParser()
ap.add_argument("mode", nargs="?", default="retrieval", choices=["retrieval", "full"])
ap.add_argument("--write-report", action="store_true")
ap.add_argument("--sleep", type=float, default=0.0)
args = ap.parse_args()

store = get_store()
Q = json.loads((ROOT / "tests" / "questions.json").read_text())
res = defaultdict(lambda: [0, 0])
rows, saved = [], []


def hit_rank(hits, q):
    return next((i + 1 for i, h in enumerate(hits)
                 if h[0]["page"] == q["expected_page"] and (not q["expected_label"] or h[0]["label"] == q["expected_label"])), None)


for q in Q:
    full_answer = None
    if args.mode == "retrieval":
        hits = store.search(q["question"], TOP_K)
        if q["group"] == "notinbook":
            ok, note = None, f"top sim {hits[0][2]:.2f}"          # retrieval alone cannot refuse
        else:
            rank = hit_rank(hits, q)
            ok, note = rank is not None, f"rank {rank}"
    else:
        try:
            r = answer_question(store, q["question"])
        except LLMError as e:
            r, note = None, f"LLM ERROR: {e}"
            ok = False
        if r is not None:
            a = r["answer"].lower()
            if q["group"] == "notinbook":
                ok = r["answer"] == IDK and r["sources"] == []
            else:
                kw_ok = all(any(k.lower() in a for k in alts) for alts in q["keywords"])
                src_ok = any(s["page"] == q["expected_page"] for s in r["sources"])
                ok = kw_ok and src_ok
            note = r["answer"][:90].replace("\n", " ")
            full_answer = r
        if args.sleep:
            time.sleep(args.sleep)
    rows.append((q["id"], q["group"], ok, note, q["question"][:60]))
    saved.append({"id": q["id"], "group": q["group"], "question": q["question"], "pass": ok,
                  "expected_answer": q["expected_answer"], "expected_page": q["expected_page"], "got": full_answer})
    if ok is not None:
        res[q["group"]][0] += int(ok)
        res[q["group"]][1] += 1

for r in rows:
    print(f"{r[0]:5} {r[1]:13} {'PASS' if r[2] else ('n/a ' if r[2] is None else 'FAIL')} {r[3]:40} {r[4]}")
tot = sum(v[0] for v in res.values()), sum(v[1] for v in res.values())
print("\n" + ", ".join(f"{g}: {a}/{b}" for g, (a, b) in res.items()), f"| total {tot[0]}/{tot[1]}")

if args.write_report:
    if args.mode != "full":
        sys.exit("--write-report only makes sense with 'full'")
    (ROOT / "tests" / "results_full.json").write_text(json.dumps(saved, indent=1, ensure_ascii=False))
    n = {g: sum(1 for q in Q if q["group"] == g) for g in res}
    lines = [f"Run on {time.strftime('%Y-%m-%d %H:%M')} with LLM_PROVIDER={__import__('os').getenv('LLM_PROVIDER', 'gemini')}, "
             f"retrieval = {store.description}.", "",
             "| Group | Correct | Questions |", "|---|---|---|"]
    for g, (a, b) in res.items():
        lines.append(f"| {g} | {a}/{b} | {n[g]} |")
    lines += [f"| **Total** | **{tot[0]}/{tot[1]}** | {len(Q)} |", "", "Failed questions (raw answers in `tests/results_full.json`):", ""]
    fails = [s for s in saved if s["pass"] is False]
    if not fails:
        lines.append("- none")
    for s in fails:
        got = (s["got"] or {}).get("answer", "LLM error")[:200].replace("\n", " ")
        lines.append(f"- **{s['id']}** ({s['group']}): {s['question']}  \n  expected: {s['expected_answer']}  \n  got: {got}")
    block = "\n".join(lines)
    rp = ROOT / "TEST_REPORT.md"
    t = rp.read_text()
    a, b = t.index("<!-- RESULTS:START -->"), t.index("<!-- RESULTS:END -->")
    rp.write_text(t[:a] + "<!-- RESULTS:START -->\n" + block + "\n" + t[b:])
    print("TEST_REPORT.md updated")
