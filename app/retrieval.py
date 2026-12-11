"""Stage 3: embeddings + vector store (ChromaDB) + hybrid search.

Every chunk gets two representations:
* lexical : TF-IDF (word + bigram) - exact words, numbers and labels ("Table 3.5.1", "40k").
* dense   : an embedding vector stored in a ChromaDB collection (cosine distance).
            EMBEDDER=auto (default) uses sentence-transformers (all-MiniLM-L6-v2) when it is installed
            and its model can be loaded, otherwise LSA (TruncatedSVD of the TF-IDF matrix, 128 dims),
            which needs no download.  EMBEDDER=st forces sentence-transformers, EMBEDDER=lsa forces LSA,
            EMBEDDER=tfidf turns the dense part off.
Search score = lexical cosine + W * dense cosine (+ a boost when the question names a table, figure or page).
The lexical similarity is also returned on its own: qa.py uses it to decide that a question shares no
words with the book at all.  VECTOR_STORE=numpy keeps the dense vectors in a plain numpy matrix instead
of ChromaDB (also the automatic fallback if ChromaDB cannot start).
"""
import json
import logging
import os
import re
from pathlib import Path

import numpy as np

log = logging.getLogger("pdfbot")
LABEL_RE = re.compile(r"\b(table|figure|fig\.?)\s+([A-Z0-9]+\.\d+\.\d+)", re.I)
PAGE_RE = re.compile(r"\b(?:pdf\s+)?p(?:age|\.)\s*(\d{1,2})\b", re.I)
DENSE_WEIGHT = {"st": 0.6, "lsa": 0.35}


def chunk_embed_text(c):
    return f"{c['section']} | {c['label']} | {c['text']}"


def _unit(m):
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


class DenseEmbedder:
    """Turns texts into dense unit vectors. kind is 'st', 'lsa' or 'none'."""

    def __init__(self, kind=None, lex=None):
        want = (kind or os.getenv("EMBEDDER", "auto")).lower()
        self.kind, self.model, self.svd, self.lex = "none", None, None, lex
        if want in ("tfidf", "none"):
            return
        if want in ("auto", "st"):
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
                self.kind = "st"
                return
            except Exception as e:                              # not installed / model cannot be downloaded
                if want == "st":
                    raise RuntimeError(f"EMBEDDER=st but sentence-transformers is unavailable: {e}")
                log.info("sentence-transformers unavailable (%s) - using LSA embeddings", type(e).__name__)
        self.kind = "lsa"

    def fit_transform(self, texts, lex_matrix):
        if self.kind == "st":
            return _unit(self.model.encode(texts, normalize_embeddings=True))
        if self.kind == "lsa":
            from sklearn.decomposition import TruncatedSVD
            self.svd = TruncatedSVD(n_components=min(128, lex_matrix.shape[0] - 1), random_state=0)
            return _unit(self.svd.fit_transform(lex_matrix))
        return None

    def transform(self, text, lex_vec):
        if self.kind == "st":
            return _unit(self.model.encode([text], normalize_embeddings=True))[0]
        if self.kind == "lsa":
            return _unit(self.svd.transform(lex_vec))[0]
        return None


class NumpyIndex:
    name = "numpy"

    def __init__(self, vectors):
        self.m = vectors

    def similarities(self, q):
        return self.m @ q


class ChromaIndex:
    """Dense vectors saved in a ChromaDB collection (data/chroma). Rebuilt at start-up so it always matches chunks.json."""
    name = "chromadb"

    def __init__(self, vectors, path):
        import chromadb
        from chromadb.config import Settings
        try:
            client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        except Exception:                                       # read-only disk etc.
            client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        try:
            client.delete_collection("mle_chunks")
        except Exception:
            pass
        self.col = client.create_collection("mle_chunks", metadata={"hnsw:space": "cosine"})
        self.n = len(vectors)
        self.col.add(ids=[str(i) for i in range(self.n)], embeddings=vectors.tolist())

    def similarities(self, q):
        r = self.col.query(query_embeddings=[q.tolist()], n_results=self.n, include=["distances"])
        sims = np.zeros(self.n, dtype=np.float32)
        for i, dist in zip(r["ids"][0], r["distances"][0]):
            sims[int(i)] = 1.0 - dist
        return sims


def make_index(vectors, chroma_path):
    if os.getenv("VECTOR_STORE", "chroma").lower() == "chroma":
        try:
            return ChromaIndex(vectors, chroma_path)
        except Exception as e:
            log.warning("ChromaDB unavailable (%s: %s) - using numpy store", type(e).__name__, e)
    return NumpyIndex(vectors)


class VectorStore:
    def __init__(self, chunks, chroma_path=None):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.chunks = chunks
        texts = [chunk_embed_text(c) for c in chunks]
        self.lex = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                                   token_pattern=r"(?u)\b[\w\-’']{2,}\b")
        self.lex_matrix = self.lex.fit_transform(texts)
        self.dense = DenseEmbedder()
        vectors = self.dense.fit_transform(texts, self.lex_matrix)
        root = Path(__file__).resolve().parent.parent
        self.index = make_index(vectors, chroma_path or root / "data" / "chroma") if vectors is not None else None
        self.w = DENSE_WEIGHT.get(self.dense.kind, 0.0)
        self.vocab = set(re.findall(r"[a-z0-9][a-z0-9\-]*", " ".join(texts).lower()))
        self.vocab |= {p for w in list(self.vocab) for p in w.split("-")}

    @property
    def description(self):
        return f"lexical TF-IDF + dense '{self.dense.kind}' in {self.index.name if self.index else 'no vector store'}"

    def search(self, question, k=6):
        qv = self.lex.transform([question])
        lex = np.asarray((self.lex_matrix @ qv.T).todense()).ravel()
        dense = np.zeros(len(self.chunks))
        if self.index is not None and self.w:
            dense = np.clip(self.index.similarities(self.dense.transform(question, qv)), 0, None)
        boost = np.zeros(len(self.chunks))
        wanted = {f"{m.group(1).lower()[:3]}:{m.group(2)}" for m in LABEL_RE.finditer(question)}
        pages = {int(m.group(1)) for m in PAGE_RE.finditer(question)}
        ql = question.lower()
        for i, c in enumerate(self.chunks):
            if c["label"] and f"{c['label'].split()[0].lower()[:3]}:{c['label'].split()[1]}" in wanted:
                boost[i] += 1.0
            if c["page"] in pages:
                boost[i] += 0.15
            if c["type"] == "table" and re.search(r"\btable|compare|which algorithms|versus|vs\b", ql):
                boost[i] += 0.03
            if c["type"] == "figure" and re.search(r"\bfigure|plot|diagram|tree|graph|curve|illustrat|shown|network", ql):
                boost[i] += 0.03
        score = lex + self.w * dense + boost
        order = np.argsort(-score)[:k]
        return [(self.chunks[i], float(score[i]), float(lex[i])) for i in order]

    def unknown_terms(self, question):
        """Technical-looking words in the question (acronyms, names with digits, mid-sentence capitals)
        that never occur anywhere in the book, e.g. 'GPT-4'. Used as a hint for the LLM, not as a hard rule."""
        stop = {"table", "figure", "chapter", "section", "page", "pdf", "the", "book", "what", "why", "how", "does", "which"}
        out = []
        for i, m in enumerate(re.finditer(r"[A-Za-z][A-Za-z0-9\-]*", question)):
            w = m.group(0)
            looks_technical = any(ch.isdigit() for ch in w) or (len(w) > 1 and w.isupper()) or (i > 0 and w[0].isupper())
            if len(w) < 2 or not looks_technical or w.lower() in stop:
                continue
            parts = {w.lower(), *w.lower().split("-")}
            parts = {x for x in parts if len(x) > 1 and not x.isdigit()}
            if not any(p in self.vocab for p in parts):
                out.append(w)
        return list(dict.fromkeys(out))


def build_or_load(chunks_path, pdf_path, overrides_path, figures_path, rebuild=False):
    from .chunking import build_chunks
    p = Path(chunks_path)
    if rebuild or not p.exists():
        chunks = build_chunks(pdf_path, overrides_path, figures_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(chunks, indent=1, ensure_ascii=False))
    chunks = json.loads(p.read_text())
    return VectorStore(chunks)
