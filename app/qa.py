"""Stage 4-6: retrieve -> ask the LLM (grounded) -> do the maths in Python -> sources (+ evidence, timings)."""
import json
import os
import re
import time

from . import llm as llm_mod
from .calc import CalcError, fmt, safe_eval

IDK = ("I don't know. The book 'Machine Learning Essentials' does not contain an answer to this question, "
       "and I only answer from the book.")
MIN_SIM = 0.05          # below this the question shares almost no words with the book -> don't even ask the LLM
TOP_K = 8

SYSTEM = """You answer questions about ONE book, 'Machine Learning Essentials', using ONLY the numbered context blocks you are given.
Rules:
1. Never use outside knowledge. If the blocks do not contain the answer, set "answerable": false.
2. Tables are given as markdown: read the correct row AND column. Figures are given as a description plus the text found in the drawing: use them as facts. Follow decision trees step by step.
3. If the question has a false premise or the 'obvious' answer contradicts the book, say what the book actually says (answerable true).
4. Arithmetic: do NOT compute yourself. Put the formula from the book with the question's numbers into "expression" (python syntax, numbers only, e.g. "40 + 2.1*70 - 1.5*5"; exp(), log(), sqrt() allowed) and write "{result}" in the answer where the number goes. For several values use a list of expressions and write {result1}, {result2}... Show the working in the answer text (formula, substitution). Use "expression": null when no calculation is needed.
5. Be concise (2-5 sentences). Mention the table/figure/section you used.
6. If an earlier conversation is shown, use it ONLY to understand what words like "it" or "that" refer to. Facts must still come from the context blocks.
Return ONLY JSON: {"answerable": bool, "answer": str, "expression": str|[str]|null, "unit": str, "used": ["C1", ...]}"""


def _context(hits):
    parts = []
    for i, (c, _, _) in enumerate(hits, 1):
        tag = f"{c['type']}" + (f" {c['label']}" if c["label"] else "")
        parts.append(f"[C{i}] ({tag}; section {c['section']}; PDF page {c['page']})\n{c['text']}")
    return "\n\n".join(parts)


def source_of(c):
    return {"section": c["section"], "page": c["page"], "type": c["type"], "label": c["label"]}


def evidence_of(c):
    """What the web page shows next to the answer: the real table rows, or the figure + its page image."""
    ev = {**source_of(c), "caption": c.get("caption", ""), "id": c["id"]}
    if c["type"] == "table":
        rows = [[x.strip() for x in l.strip().strip("|").split("|")]
                for l in c["text"].splitlines() if l.startswith("|") and not set(l) <= set("|-")]
        ev["rows"] = rows
        ev["image_url"] = f"/page/{c['page']}.png"
    elif c["type"] == "figure":
        m = re.search(r"Description: (.*?)\nText labels", c["text"], re.S)
        ev["description"] = m.group(1) if m else c["text"]
        ev["image_url"] = f"/page/{c['page']}.png"
    else:
        ev["text"] = c["text"]
    return ev


def _tokens(s):                                   # rough estimate: ~4 characters per token
    return max(1, len(s) // 4)


def _cost(pt, ct):
    return (pt * float(os.getenv("PRICE_IN_PER_M", "0")) + ct * float(os.getenv("PRICE_OUT_PER_M", "0"))) / 1e6


def run(store, question, history=None, llm=None):
    """Returns (result, meta). result is exactly {"answer","sources"}; meta holds the bonus information."""
    llm = llm or llm_mod.call_llm
    t0 = time.perf_counter()
    history = history or []
    query = question
    if history and len(question.split()) < 6:         # short follow-up ("and for ridge?"): add the last question
        query = history[-1]["q"] + " " + question
    hits = store.search(query, TOP_K)
    t1 = time.perf_counter()
    meta = {"retrieval_ms": round((t1 - t0) * 1000, 1), "llm_ms": 0.0, "llm_called": False,
            "prompt_tokens_est": 0, "completion_tokens_est": 0, "cost_usd_est": 0.0, "evidence": []}

    def done(result, used_chunks=()):
        meta["evidence"] = [evidence_of(c) for c in used_chunks]
        meta["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return result, meta

    if not hits or (hits[0][2] < MIN_SIM and hits[0][1] < MIN_SIM):
        return done({"answer": IDK, "sources": []})
    convo = ""
    if history:
        convo = "Earlier conversation (for reference only):\n" + "\n".join(
            f"Q: {h['q']}\nA: {h['a'][:300]}" for h in history[-3:]) + "\n\n"
    unknown = store.unknown_terms(question) if hasattr(store, "unknown_terms") else []
    note = (f"Note: these terms from the question do not appear anywhere in the book: {', '.join(unknown)}. "
            "If the question depends on them, the book cannot answer it.\n\n") if unknown else ""
    user = f"{convo}Context blocks:\n\n{_context(hits)}\n\n{note}Question: {question}"
    meta["llm_called"] = True
    t2 = time.perf_counter()
    try:
        data = llm(SYSTEM, user)
    finally:
        meta["llm_ms"] = round((time.perf_counter() - t2) * 1000, 1)
    meta["prompt_tokens_est"] = _tokens(SYSTEM + user)
    meta["completion_tokens_est"] = _tokens(json.dumps(data))
    meta["cost_usd_est"] = round(_cost(meta["prompt_tokens_est"], meta["completion_tokens_est"]), 6)
    if not data.get("answerable", False):
        return done({"answer": IDK, "sources": []})
    text = str(data.get("answer", "")).strip()
    exprs = data.get("expression")
    exprs = [exprs] if isinstance(exprs, str) else [e for e in (exprs or []) if isinstance(e, str)]
    if exprs:
        try:
            vals = [safe_eval(e) for e in exprs]
        except CalcError as e:
            return done({"answer": f"I could not compute this safely ({e}).", "sources": []})
        unit = f" {data['unit']}" if data.get("unit") else ""
        for i, v in enumerate(vals, 1):
            text = text.replace(f"{{result{i}}}", fmt(v) + unit)
        text = text.replace("{result}", fmt(vals[0]) + unit)
        text += " (Calculated in Python: " + "; ".join(f"{e} = {fmt(v)}" for e, v in zip(exprs, vals)) + ")"
    text = text.replace("{result}", "")
    used, used_chunks = [], []
    for tag in data.get("used", []):
        m = re.fullmatch(r"C(\d+)", str(tag).strip())
        if m and 1 <= int(m.group(1)) <= len(hits):
            c = hits[int(m.group(1)) - 1][0]
            s = source_of(c)
            if s not in used:
                used.append(s); used_chunks.append(c)
    if not used:                                           # model forgot: fall back to the best hit
        used, used_chunks = [source_of(hits[0][0])], [hits[0][0]]
    return done({"answer": text, "sources": used}, used_chunks)


def answer_question(store, question, llm=None):
    return run(store, question, None, llm)[0]
