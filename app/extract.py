"""Stage 1: read the PDF page by page and pull out text, tables, figure captions and formulas.

Tables are found with PyMuPDF's table finder (text strategy, because the book uses
rule-less "booktabs" tables). Wrapped cells are merged back into one row so the rows and
columns stay together. Anything the automatic step gets wrong can be fixed in
data/table_overrides.json (see README).
"""
import json
import re
from pathlib import Path

import pymupdf

CAPTION_RE = re.compile(r"^(Table|Figure)\s+([A-Z0-9]+\.\d+\.\d+)\.\s*(.*)", re.S)


def _clean(cell):
    return re.sub(r"\s+", " ", (cell or "")).strip()


def merge_rows(rows):
    """Re-join cells that the PDF wrapped onto several lines.

    A line continues the previous row when its first cell is empty or the previous first
    cell ended in a hyphen (a hyphenated line break). The header is merged the same way.
    """
    merged = []
    for r in rows:
        r = [_clean(c) for c in r]
        if not any(r):
            continue
        if merged and (r[0] == "" or merged[-1][0].endswith("-")):
            prev = merged[-1]
            for i, c in enumerate(r):
                if not c:
                    continue
                if prev[i].endswith("-"):
                    prev[i] = prev[i][:-1] + c
                else:
                    prev[i] = (prev[i] + " " + c).strip()
        else:
            merged.append(r)
    return merged


def table_to_markdown(rows):
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def extract_pdf(pdf_path, overrides_path=None):
    overrides = {}
    if overrides_path and Path(overrides_path).exists():
        overrides = json.loads(Path(overrides_path).read_text())
    doc = pymupdf.open(pdf_path)
    pages, tables = [], []
    for pno, page in enumerate(doc, start=1):
        text = page.get_text("text")
        captions = {}
        for block in page.get_text("blocks"):
            m = CAPTION_RE.match(block[4].strip())
            if m:
                captions[m.group(1) + " " + m.group(2)] = _clean(m.group(3))
        found = page.find_tables(strategy="text").tables
        table_caps = [k for k in captions if k.startswith("Table")]
        for t, label in zip(found, table_caps):
            rows = merge_rows(t.extract())
            if label in overrides:
                rows = overrides[label]
            tables.append({"label": label, "caption": captions[label], "page": pno,
                           "rows": rows, "bbox": list(t.bbox)})
        pages.append({"page": pno, "text": text, "captions": captions,
                      "table_bboxes": [list(t.bbox) for t in found]})
    return pages, tables


if __name__ == "__main__":
    import sys
    pages, tables = extract_pdf(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(len(pages), "pages;", len(tables), "tables")
    for t in tables:
        print("\n==", t["label"], "p", t["page"], "-", t["caption"])
        print(table_to_markdown(t["rows"]))
