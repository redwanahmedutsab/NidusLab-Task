"""Rebuild data/chunks.json from the PDF:  python scripts/build_index.py path/to/book.pdf"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.retrieval import build_or_load

root = Path(__file__).resolve().parent.parent
pdf = sys.argv[1] if len(sys.argv) > 1 else root / "data" / "Machine_Learning_Essentials.pdf"
store = build_or_load(root / "data" / "chunks.json", pdf, root / "data" / "table_overrides.json",
                      root / "data" / "figure_descriptions.json", rebuild=True)
from collections import Counter
print(len(store.chunks), "chunks", dict(Counter(c["type"] for c in store.chunks)))
