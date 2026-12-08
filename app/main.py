import functools
import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from .llm import LLMError
from . import qa
from .qa import answer_question
from .retrieval import build_or_load

load_dotenv()
log = logging.getLogger("pdfbot")
ROOT = Path(__file__).resolve().parent.parent
PDF = Path(os.getenv("PDF_PATH", ROOT / "data" / "Machine_Learning_Essentials.pdf"))
CHUNKS = ROOT / "data" / "chunks.json"

app = FastAPI(title="Machine Learning Essentials chatbot")
_store = None


def get_store():
    global _store
    if _store is None:
        if not CHUNKS.exists() and not PDF.exists():
            raise HTTPException(503, f"Book not found at {PDF}. Set PDF_PATH or run scripts/build_index.py.")
        try:
            _store = build_or_load(CHUNKS, PDF, ROOT / "data" / "table_overrides.json",
                                   ROOT / "data" / "figure_descriptions.json")
        except HTTPException:
            raise
        except Exception as e:                       # unreadable / corrupt PDF
            log.exception("index build failed")
            raise HTTPException(500, f"Could not read the PDF: {type(e).__name__}: {e}")
    return _store


class Ask(BaseModel):
    question: str = Field(..., max_length=2000)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("question must not be empty")
        return v


class Source(BaseModel):
    section: str
    page: int
    type: str
    label: str


class Answer(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=Answer)
def ask(body: Ask):
    store = get_store()
    try:
        return answer_question(store, body.question)
    except LLMError as e:
        log.warning("LLM error: %s", e)
        return JSONResponse(status_code=502, content={"detail": f"The language model failed: {e}"})


# ---------------------------------------------------------------- bonus features
# /ask above keeps the exact format required by the task. Everything below is extra.
STATIC = ROOT / "app" / "static"
HISTORY: dict[str, list] = {}                      # session_id -> [{"q","a"}]  (in memory, last 20 turns)
STATS = {"questions": 0, "llm_calls": 0, "errors": 0, "total_ms": 0.0, "llm_ms": 0.0,
         "prompt_tokens_est": 0, "completion_tokens_est": 0, "cost_usd_est": 0.0}
_lock = threading.Lock()


class Chat(Ask):
    session_id: str | None = Field(None, max_length=64)


def _do_chat(body: Chat):
    store = get_store()
    sid = body.session_id or uuid.uuid4().hex[:12]
    hist = HISTORY.setdefault(sid, [])
    try:
        result, meta = qa.run(store, body.question, hist)
    except LLMError:
        with _lock:
            STATS["errors"] += 1
        raise
    hist.append({"q": body.question, "a": result["answer"]})
    del hist[:-20]
    with _lock:
        STATS["questions"] += 1
        STATS["llm_calls"] += int(meta["llm_called"])
        for k in ("total_ms", "llm_ms", "prompt_tokens_est", "completion_tokens_est", "cost_usd_est"):
            STATS[k] += meta.get(k, meta.get(k, 0))
    return sid, result, meta


@app.post("/chat")
def chat(body: Chat):
    """Like /ask, plus session history, evidence (table rows / figure) and timings."""
    try:
        sid, result, meta = _do_chat(body)
    except LLMError as e:
        return JSONResponse(status_code=502, content={"detail": f"The language model failed: {e}"})
    return {**result, "session_id": sid, "evidence": meta.pop("evidence"), "metrics": meta}


@app.post("/chat/stream")
def chat_stream(body: Chat):
    """Server-sent events: 'sources' first, then the answer word by word, then 'done' with metrics.
    The answer is checked (and any maths done in Python) BEFORE it is streamed, so what you see
    streaming is the final, verified text - not raw model tokens."""
    def sse(event, data):
        return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    def gen():
        try:
            sid, result, meta = _do_chat(body)
        except LLMError as e:
            yield sse("error", {"detail": f"The language model failed: {e}"})
            return
        except HTTPException as e:
            yield sse("error", {"detail": e.detail})
            return
        yield sse("sources", {"session_id": sid, "sources": result["sources"], "evidence": meta.pop("evidence")})
        for w in result["answer"].split(" "):
            yield sse("token", {"t": w + " "})
            time.sleep(0.012)
        yield sse("done", {"metrics": meta})
    return StreamingResponse(gen(), media_type="text/event-stream")


@app.delete("/chat/{session_id}")
def clear_chat(session_id: str):
    HISTORY.pop(session_id, None)
    return {"cleared": session_id}


@app.get("/stats")
def stats():
    n = max(STATS["questions"], 1)
    return {**STATS, "avg_total_ms": round(STATS["total_ms"] / n, 1), "avg_llm_ms": round(STATS["llm_ms"] / n, 1),
            "note": "tokens are estimated (about 4 characters per token); set PRICE_IN_PER_M / PRICE_OUT_PER_M for cost"}


@functools.lru_cache(maxsize=64)
def _page_png(n: int) -> bytes:
    import pymupdf
    with pymupdf.open(PDF) as d:
        return d[n - 1].get_pixmap(dpi=110).tobytes("png")


@app.get("/page/{n}.png")
def page_image(n: int):
    if not 1 <= n <= 48 or not PDF.exists():
        raise HTTPException(404, "page not available")
    return Response(_page_png(n), media_type="image/png", headers={"Cache-Control": "max-age=86400"})


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
