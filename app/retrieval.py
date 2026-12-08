"""Stage 3: embeddings + a small vector store + search.

Two embedders:
* "tfidf"  - word/bigram TF-IDF (scikit-learn). No download, works offline.
* "st"     - sentence-transformers dense embeddings (set EMBEDDER=st; model from EMBED_MODEL).
Search = cosine similarity on the chosen embedding, with a small boost when the question
names a table, figure, section or page ("Table 3.5.1", "Figure 7.1.1", "page 16").
The store is a numpy matrix saved next to chunks.json (data/index/).
"""
import json
import os
import re
from pathlib import Path

import numpy as np

LABEL_RE = re.compile(r"\b(table|figure|fig\.?)\s+([A-Z0-9]+\.\d+\.\d+)", re.I)
PAGE_RE = re.compile(r"\b(?:pdf\s+)?p(?:age|\.)\s*(\d{1,2})\b", re.I)


def chunk_embed_text(c):
    return f"{c['section']} | {c['label']} | {c['text']}"


class Embedder:
    def __init__(self, kind=None):
        self.kind = kind or os.getenv("EMBEDDER", "tfidf")
        self.model = None
        self.vec = None

    def fit_transform(self, texts):
        if self.kind == "st":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
            return self.model.encode(texts, normalize_embeddings=True)
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                                   token_pattern=r"(?u)\b[\w\-’']{2,}\b")
        return self.vec.fit_transform(texts)

    def transform(self, texts):
        if self.kind == "st":
            return self.model.encode(texts, normalize_embeddings=True)
        return self.vec.transform(texts)


class VectorStore:
    def __init__(self, chunks, embedder):
        self.chunks, self.emb = chunks, embedder
        self.matrix = embedder.fit_transform([chunk_embed_text(c) for c in chunks])

    def search(self, question, k=6):
        q = self.emb.transform([question])
        sims = (self.matrix @ q.T)
        sims = np.asarray(sims.todense()).ravel() if hasattr(sims, "todense") else np.asarray(sims).ravel()
        if self.emb.kind == "tfidf":                      # tf-idf rows are l2-normalised already
            pass
        boost = np.zeros(len(self.chunks))
        wanted = {f"{m.group(1).lower()[:3]}:{m.group(2)}" for m in LABEL_RE.finditer(question)}
        pages = {int(m.group(1)) for m in PAGE_RE.finditer(question)}
        for i, c in enumerate(self.chunks):
            if c["label"] and f"{c['label'].split()[0].lower()[:3]}:{c['label'].split()[1]}" in wanted:
                boost[i] += 1.0
            if c["page"] in pages:
                boost[i] += 0.15
        ql = question.lower()
        for i, c in enumerate(self.chunks):               # mild type hint
            if c["type"] == "table" and re.search(r"\btable|compare|which algorithms|versus|vs\b", ql):
                boost[i] += 0.03
            if c["type"] == "figure" and re.search(r"\bfigure|plot|diagram|tree|graph|curve|illustrat|shown|network", ql):
                boost[i] += 0.03
        score = sims + boost
        order = np.argsort(-score)[:k]
        return [(self.chunks[i], float(score[i]), float(sims[i])) for i in order]


def build_or_load(chunks_path, pdf_path, overrides_path, figures_path, rebuild=False):
    from .chunking import build_chunks
    p = Path(chunks_path)
    if rebuild or not p.exists():
        chunks = build_chunks(pdf_path, overrides_path, figures_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(chunks, indent=1, ensure_ascii=False))
    chunks = json.loads(p.read_text())
    return VectorStore(chunks, Embedder())
