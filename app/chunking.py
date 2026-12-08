"""Stage 2: turn extracted pages into chunks (text, table, figure, formula).

Chunking rules (why these sizes):
* The book is written as short, self-contained units: a numbered Definition, a "Term."
  paragraph, a Worked Example, a Key Idea box. Each is 250-900 characters (~60-220 tokens).
  That is a good size for retrieval: big enough to hold a whole idea, small enough that the
  embedding is not diluted. So the unit of the book itself is the chunk.
* Units shorter than ~220 characters are merged with their neighbours (same section) up to
  1,100 characters, so tiny fragments do not get lost.
* Never split: a table (one chunk, rows kept), a figure (caption + description), a formula
  with its Definition, a Worked Example (title and body stay together).
"""
import json
import re
from pathlib import Path

import pymupdf

from .extract import CAPTION_RE, _clean, extract_pdf, table_to_markdown

HEAD_RE = re.compile(r"^(\d+\.\d+|[A-Z]\.\d+)\s+\S")
EQ_NUM_RE = re.compile(r"\((\d+\.\d+\.\d+)\)\s*\.?\s*$")
MAX_CHARS, MIN_CHARS = 1100, 220
# The PDF flattens fractions ("a b" instead of a over b). For the four numbered equations we append the
# same formula in unambiguous plain text, copied from the book's own equation.
CLEAN_FORMULAS = {
    "(2.2.1)": "Equation 2.2.1 in plain text: P(hypothesis | evidence) = [ P(evidence | hypothesis) x P(hypothesis) ] / P(evidence).",
    "(2.3.1)": "Equation 2.3.1 in plain text: new weights = old weights - learning rate x gradient.",
    "(3.1.1)": "Equation 3.1.1 in plain text: predicted value = intercept + weight x feature.",
    "(4.1.1)": "Equation 4.1.1 in plain text: sigmoid(z) = 1 / (1 + e^(-z)).",
}


def _first_font(page_dict_block):
    return page_dict_block["lines"][0]["spans"][0]["font"] if page_dict_block.get("lines") else ""


def _blocks(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0 or not b.get("lines"):
            continue
        text = "\n".join("".join(s["text"] for s in l["spans"]) for l in b["lines"])
        text = re.sub(r"-\n(?=[a-z])", "", text)           # re-join hyphenated line breaks
        text = _clean(text)
        out.append({"bbox": b["bbox"], "text": text, "bold": "Bold" in _first_font(b),
                    "lines": [ "".join(s["text"] for s in l["spans"]) for l in b["lines"]]})
    return out


def _in_table(bbox, tbboxes):
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return any(t[0] - 2 <= cx <= t[2] + 2 and t[1] - 2 <= cy <= t[3] + 2 for t in tbboxes)


def build_chunks(pdf_path, overrides_path=None, figure_desc_path=None):
    pages, tables = extract_pdf(pdf_path, overrides_path)
    fig_desc = json.loads(Path(figure_desc_path).read_text()) if figure_desc_path and Path(figure_desc_path).exists() else {}
    doc = pymupdf.open(pdf_path)
    chunks, units = [], []
    table_section, figures = {}, []
    section, chapter_no, pending_chapter = "Cover", None, False

    def flush_unit(u):
        if u and u["text"].strip():
            units.append(u)

    cur = None
    for pno, page in enumerate(doc, start=1):
        pg = pages[pno - 1]
        if pno <= 4:                                      # cover, preface, contents
            name = {1: "Cover", 2: "Preface", 3: "Contents", 4: "Contents"}[pno]
            text = re.sub(r"(\s?\.){3,}", " ... ", page.get_text("text"))
            text = re.sub(r"[ \t]*\n[ \t]*", "\n", text).strip()
            paras = [p.replace("\n", " ") for p in text.split("\n\n")] if pno == 2 else [text.replace("\n", " | ")]
            if pno == 2:                                  # one paragraph per chunk-ish
                paras = [_clean(re.sub(r"\n", " ", p)) for p in re.split(r"\n(?=[A-Z][a-z ]+\. |Machine learning is)", text)]
            for p in paras:
                if p:
                    units.append({"text": p, "page": pno, "section": name, "kind": "text"})
            continue
        blocks = _blocks(page)
        tb = pg["table_bboxes"]
        consumed = set()
        # figure text = short blocks sitting immediately before a "Figure x.y.z." caption
        for i, b in enumerate(blocks):
            m = CAPTION_RE.match(b["text"])
            if m and m.group(1) == "Figure":
                label = "Figure " + m.group(2)
                ftext = []
                j = i - 1
                while j >= 0 and len(blocks[j]["text"]) < 70 and blocks[j]["bbox"][1] > 40 \
                        and not HEAD_RE.match(blocks[j]["text"]):
                    ftext.append(blocks[j]["text"]); consumed.add(j); j -= 1
                consumed.add(i)
                figures.append({"label": label, "page": pno, "caption": _clean(m.group(3)),
                                "figure_text": list(reversed(ftext)), "section": None, "_i": (pno, i)})
        for i, b in enumerate(blocks):
            x0, y0, x1, y1 = b["bbox"]
            t = b["text"]
            if y1 < 40 or y0 > 690:                       # running header / page number
                continue
            m = CAPTION_RE.match(t)
            if m and m.group(1) == "Table":
                table_section["Table " + m.group(2)] = section
                continue
            if i in consumed:
                for f in figures:
                    if f["_i"] == (pno, i) and f["section"] is None:
                        f["section"] = section
                continue
            if _in_table((x0, y0, x1, y1), tb):
                continue
            lines = b["lines"]
            # chapter opener: a bold chapter number ("7" or "A") then the title, either as one
            # block (several lines) or as two blocks one after the other
            if b["bold"] and y0 < 70 and re.fullmatch(r"\d+|A", lines[0].strip()):
                chapter_no = lines[0].strip()
                if len(lines) > 1:
                    section = f"{chapter_no} {_clean(' '.join(lines[1:]))}"
                    flush_unit(cur); cur = {"text": "", "page": pno, "section": section, "kind": "text"}
                else:
                    pending_chapter = True
                continue
            if pending_chapter and b["bold"] and y0 < 140:
                pending_chapter = False
                section = f"{chapter_no} {t}"
                flush_unit(cur); cur = {"text": "", "page": pno, "section": section, "kind": "text"}
                continue
            in_exercises = section.endswith("Exercises")
            if b["bold"] and len(t) < 80 and HEAD_RE.match(t) and not in_exercises:
                flush_unit(cur); section = t
                cur = {"text": "", "page": pno, "section": section, "kind": "text"}
                continue
            if b["bold"] and t in ("Chapter Summary", "Exercises"):
                flush_unit(cur); section = f"Chapter {chapter_no} {'Summary' if t.startswith('Chapter') else 'Exercises'}"
                cur = {"text": "", "page": pno, "section": section, "kind": "text"}
                continue
            starts_new = (
                t.startswith(("Definition", "Key Idea", "Worked Example", "Avoid data leakage"))
                or (b["bold"] and len(t) > 40 and not re.match(r"^\d+\.\d+\s", t) and not section.endswith(("Exercises", "Summary")))
                or (cur is not None and cur["text"] and re.match(r"^[A-Z]", t) and len(t.split()) >= 8
                    and cur["text"].rstrip()[-1:] in ".?!" and not t.startswith("P(")
                    and not cur.get("_we_title"))
            )
            if cur is None or starts_new or not cur["text"]:
                if cur is not None and cur["text"] and starts_new:
                    flush_unit(cur)
                    cur = {"text": "", "page": pno, "section": section, "kind": "text"}
                if cur is None:
                    cur = {"text": "", "page": pno, "section": section, "kind": "text"}
            if not cur["text"]:
                cur["page"], cur["section"] = pno, section
            cur["_we_title"] = t.startswith("Worked Example") and len(t) < 70
            cur["text"] = (cur["text"] + " " + t).strip()
    flush_unit(cur)

    # tidy units: formula detection, merge small neighbours
    merged = []
    for u in units:
        u.pop("_we_title", None)
        if EQ_NUM_RE.search(u["text"]) or re.search(r"\(\d+\.\d+\.\d+\)\.?\s", u["text"]) and "=" in u["text"]:
            u["kind"] = "formula"
            for tag, clean in CLEAN_FORMULAS.items():
                if tag in u["text"]:
                    u["text"] += " " + clean
        standalone = u["text"].startswith(("Definition", "Worked Example", "Key Idea")) or u["kind"] == "formula"
        if merged and not standalone and not merged[-1].get("_standalone") \
                and len(u["text"]) < MIN_CHARS and merged[-1]["section"] == u["section"] \
                and len(merged[-1]["text"]) + len(u["text"]) < MAX_CHARS:
            merged[-1]["text"] += " " + u["text"]
        elif merged and len(merged[-1]["text"]) < MIN_CHARS and not standalone and not merged[-1].get("_standalone") \
                and merged[-1]["section"] == u["section"] and len(merged[-1]["text"]) + len(u["text"]) < MAX_CHARS:
            merged[-1]["text"] += " " + u["text"]
            merged[-1]["kind"] = u["kind"]
        else:
            u["_standalone"] = standalone
            merged.append(u)
    for u in merged:
        u.pop("_standalone", None)
        chunks.append({"type": u["kind"], "section": u["section"], "page": u["page"],
                       "label": "", "caption": "", "text": u["text"]})

    for t in tables:
        md = table_to_markdown(t["rows"])
        header = t["rows"][0]
        sents = []
        for r in t["rows"][1:]:
            if len(r) == len(header):
                sents.append(f"{r[0] or 'Row'}: " + "; ".join(f"{h}: {c}" for h, c in zip(header[1:], r[1:])) + ".")
        chunks.append({"type": "table", "section": table_section.get(t["label"], ""), "page": t["page"],
                       "label": t["label"], "caption": t["caption"],
                       "text": f"{t['label']}. {t['caption']}\n{md}\nRow by row:\n" + "\n".join(sents)})
    for f in figures:
        d = fig_desc.get(f["label"], {})
        desc = d.get("description", "(no description available)")
        chunks.append({"type": "figure", "section": f["section"] or "", "page": f["page"],
                       "label": f["label"], "caption": f["caption"],
                       "text": f"{f['label']}. {f['caption']}\nDescription: {desc}\nText labels found in the drawing: "
                               + " | ".join(f["figure_text"][:60])})
    chunks.sort(key=lambda c: (c["page"], c["type"] != "text"))
    for i, c in enumerate(chunks):
        c["id"] = f"c{i:03d}"
    return chunks


if __name__ == "__main__":
    import sys
    ch = build_chunks(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    print(len(ch), "chunks")
    for c in ch:
        print(f"[{c['id']}] p{c['page']} {c['type']:7} {c['label']:12} {c['section'][:38]:38} {len(c['text']):5} | {c['text'][:70]!r}")
