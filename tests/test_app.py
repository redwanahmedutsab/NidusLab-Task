import json
import pytest
from fastapi.testclient import TestClient

from app import main, qa
from app.calc import CalcError, safe_eval
from app.llm import LLMError

client = TestClient(main.app)


def test_calc_house_price():
    assert safe_eval("40 + 2.1*70 - 1.5*5") == pytest.approx(179.5)


def test_calc_rejects_code():
    for bad in ["__import__('os').system('ls')", "open('x')", "2**9999", "a+1"]:
        with pytest.raises(CalcError):
            safe_eval(bad)


def test_tables_keep_rows_and_columns():
    store = main.get_store()
    t = next(c for c in store.chunks if c["label"] == "Table 3.5.1")
    assert t["page"] == 18 and "| Sets weights exactly to zero | no | no | yes |" in t["text"]
    a = next(c for c in store.chunks if c["label"] == "Table A.1.1")
    assert "| k-nearest neighbours | medium | yes | slow |" in a["text"]


def test_counts():
    ch = main.get_store().chunks
    assert sum(c["type"] == "table" for c in ch) == 15
    assert sum(c["type"] == "figure" for c in ch) == 18
    assert all(c["label"] for c in ch if c["type"] in ("table", "figure"))


def test_empty_question_rejected():
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_llm_error_is_502(monkeypatch):
    def boom(*a, **k): raise LLMError("no key")
    monkeypatch.setattr(qa.llm_mod, "call_llm", boom)
    monkeypatch.setattr(main, "answer_question", lambda s, q: qa.answer_question(s, q, llm=boom))
    r = client.post("/ask", json={"question": "What is the kernel trick?"})
    assert r.status_code == 502 and "language model" in r.json()["detail"]


def fake_llm(system, user):
    return {"answerable": True, "answer": "Price = 40 + 2.1*70 - 1.5*5 = {result}.", "expression": "40 + 2.1*70 - 1.5*5",
            "unit": "thousand dollars", "used": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"][:8]}


def test_calculation_done_in_python(monkeypatch):
    monkeypatch.setattr(main, "answer_question", lambda s, q: qa.answer_question(s, q, llm=fake_llm))
    r = client.post("/ask", json={"question": "House-price model: 70 m², 5 years old. Price?"}).json()
    assert "179.5 thousand dollars" in r["answer"]
    assert any(s["page"] == 16 for s in r["sources"])


def test_unrelated_question_never_reaches_llm(monkeypatch):
    def must_not_run(*a, **k): raise AssertionError("LLM called")
    monkeypatch.setattr(main, "answer_question", lambda s, q: qa.answer_question(s, q, llm=must_not_run))
    r = client.post("/ask", json={"question": "How do I install PyTorch on Windows?"}).json()
    assert r["sources"] == [] and r["answer"].startswith("I don't know")


def test_model_says_not_answerable(monkeypatch):
    monkeypatch.setattr(main, "answer_question",
                        lambda s, q: qa.answer_question(s, q, llm=lambda *a: {"answerable": False}))
    r = client.post("/ask", json={"question": "What learning rate was used to train GPT-4?"}).json()
    assert r["sources"] == [] and r["answer"].startswith("I don't know")


# ------------------------------------------------------------ bonus features
def _fake_house(system, user):
    return {"answerable": True, "answer": "Price = {result}.", "expression": "40 + 2.1*70 - 1.5*5",
            "unit": "thousand dollars", "used": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]}


def test_ask_format_is_exact(monkeypatch):
    monkeypatch.setattr(qa.llm_mod, "call_llm", _fake_house)
    r = client.post("/ask", json={"question": "House-price model: 70 m², 5 years old. Price?"}).json()
    assert set(r) == {"answer", "sources"} and set(r["sources"][0]) == {"section", "page", "type", "label"}


def test_chat_evidence_history_metrics(monkeypatch):
    monkeypatch.setattr(qa.llm_mod, "call_llm", lambda s, u: {"answerable": True, "answer": "k-NN and kernel SVM.",
                                                              "expression": None, "used": ["C1"]})
    r = client.post("/chat", json={"question": "Which algorithms are slow to scale to big data?"}).json()
    ev = r["evidence"][0]
    assert ev["label"] == "Table A.1.1" and ev["rows"][0][0] == "Algorithm" and ev["image_url"] == "/page/47.png"
    assert r["metrics"]["retrieval_ms"] >= 0 and r["metrics"]["llm_called"] is True
    seen = {}
    monkeypatch.setattr(qa.llm_mod, "call_llm", lambda s, u: seen.setdefault("u", u) and
                        {"answerable": True, "answer": "ok", "expression": None, "used": ["C1"]})
    client.post("/chat", json={"question": "and for ridge?", "session_id": r["session_id"]})
    assert "Which algorithms are slow" in seen["u"]          # earlier turn reached the prompt
    assert client.delete(f"/chat/{r['session_id']}").json()["cleared"] == r["session_id"]


def test_stream_events(monkeypatch):
    monkeypatch.setattr(qa.llm_mod, "call_llm", _fake_house)
    r = client.post("/chat/stream", json={"question": "House-price model: 70 m², 5 years old. Price?"})
    body = r.text
    assert body.index("event: sources") < body.index("event: token") < body.index("event: done")
    assert "179.5" in body


def test_stream_llm_error(monkeypatch):
    def boom(*a): raise LLMError("down")
    monkeypatch.setattr(qa.llm_mod, "call_llm", boom)
    assert "event: error" in client.post("/chat/stream", json={"question": "What is the kernel trick?"}).text


def test_page_image_and_index_and_stats():
    assert client.get("/page/33.png").headers["content-type"] == "image/png"
    assert client.get("/page/99.png").status_code == 404
    assert "<title>" in client.get("/").text
    assert "questions" in client.get("/stats").json()


# ------------------------------------------------------------ retrieval / safeguards added in the review
def test_dense_vectors_live_in_chromadb():
    store = main.get_store()
    assert store.index is not None and store.index.name == "chromadb"
    assert store.index.n == len(store.chunks)


def test_unknown_terms_flags_things_not_in_the_book():
    store = main.get_store()
    assert "GPT-4" in store.unknown_terms("What learning rate was used to train GPT-4?")
    assert store.unknown_terms("House-price model: 70 m², 5 years old. Price?") == []
    assert store.unknown_terms("Does ridge regression set weights to exactly zero?") == []


def test_unknown_term_note_reaches_the_llm(monkeypatch):
    seen = {}
    def spy(system, user):
        seen["u"] = user
        return {"answerable": False}
    r = qa.answer_question(main.get_store(), "What learning rate was used to train GPT-4?", llm=spy)
    assert "GPT-4" in seen["u"] and "do not appear anywhere in the book" in seen["u"]
    assert r["sources"] == [] and r["answer"].startswith("I don't know")


def test_workflow_figure_description_matches_the_drawing():
    f = next(c for c in main.get_store().chunks if c["label"] == "Figure 1.5.1")
    assert "Tune hyper-parameters" in f["text"] and "Collect & clean data" in f["text"]


def test_hybrid_search_finds_paraphrase():
    top = main.get_store().search("Does the lasso penalty allow coefficients to be exactly zero?", 8)
    assert any(h[0]["label"] == "Table 3.5.1" for h in top)


def test_llm_retries_when_api_is_busy(monkeypatch):
    from app import llm
    calls = []
    class R:
        def __init__(s, code): s.status_code = code
    def fake_post(*a, **k):
        calls.append(1)
        return R(503 if len(calls) < 3 else 200)
    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert llm._post("http://x").status_code == 200 and len(calls) == 3
