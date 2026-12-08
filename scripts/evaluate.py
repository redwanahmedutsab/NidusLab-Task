"""Run tests/questions.json.
  python scripts/evaluate.py retrieval   -> no LLM needed: is the right page/table/figure among the top-k chunks?
  python scripts/evaluate.py full        -> calls your LLM through the real pipeline; checks keywords + sources.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv
load_dotenv()
from app.main import get_store
from app.qa import IDK, MIN_SIM, TOP_K, answer_question

mode = sys.argv[1] if len(sys.argv) > 1 else "retrieval"
store = get_store()
Q = json.loads((Path(__file__).resolve().parent.parent / "tests" / "questions.json").read_text())
res = defaultdict(lambda: [0, 0])
rows = []
for q in Q:
    if mode == "retrieval":
        hits = store.search(q["question"], TOP_K)
        if q["group"] == "notinbook":
            ok = hits[0][2] < MIN_SIM or True   # retrieval alone cannot refuse; just report the top score
            note = f"top sim {hits[0][2]:.2f}"
            ok = None
        else:
            ok = any(h[0]["page"] == q["expected_page"] and (not q["expected_label"] or h[0]["label"] == q["expected_label"]) for h in hits)
            rank = next((i + 1 for i, h in enumerate(hits) if h[0]["page"] == q["expected_page"] and (not q["expected_label"] or h[0]["label"] == q["expected_label"])), None)
            note = f"rank {rank}"
    else:
        r = answer_question(store, q["question"])
        a = r["answer"].lower()
        if q["group"] == "notinbook":
            ok = r["answer"] == IDK and r["sources"] == []
        else:
            kw_ok = all(any(k.lower() in a for k in alts) for alts in q["keywords"])
            src_ok = any(s["page"] == q["expected_page"] for s in r["sources"])
            ok = kw_ok and src_ok
        note = r["answer"][:90].replace("\n", " ")
    rows.append((q["id"], q["group"], ok, note, q["question"][:60]))
    if ok is not None:
        res[q["group"]][0] += int(ok); res[q["group"]][1] += 1
for r in rows:
    print(f"{r[0]:5} {r[1]:13} {'PASS' if r[2] else ('n/a ' if r[2] is None else 'FAIL')} {r[3]:40} {r[4]}")
tot = sum(v[0] for v in res.values()), sum(v[1] for v in res.values())
print("\n" + ", ".join(f"{g}: {a}/{b}" for g, (a, b) in res.items()), f"| total {tot[0]}/{tot[1]}")
