# PDF chatbot for "Machine Learning Essentials" (FastAPI)

Answers questions **only** from the book, including its tables, figures and calculations.

## Run
```bash
pip install -r requirements.txt
cp .env.example .env        # put ONE key in it (Gemini or Groq free tier work; Anthropic too)
# optional, better search on paraphrased questions (big download):  pip install sentence-transformers
python scripts/build_index.py          # optional: data/chunks.json is already committed
uvicorn app.main:app --reload       # web page at http://localhost:8000
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question":"Loan tree: income above 40k, debt ratio 0.5. Approve?"}'
pytest -q tests                         # unit tests (LLM mocked)
python scripts/evaluate.py retrieval    # 37 test questions, no LLM needed
python scripts/evaluate.py full --write-report --sleep 2   # same questions through the real LLM; fills TEST_REPORT.md
```
Response: `{"answer": "...", "sources": [{"section","page","type","label"}]}`. No answer in the book -> "I don't know" and `sources: []`.

## Bonus features (all optional; `/ask` is unchanged and returns exactly the required format)
| Bonus | Where | How |
|---|---|---|
| Simple web page | `GET /` (`app/static/index.html`) | one file, no build step; light/dark; example questions |
| Matching table / figure next to the answer | `evidence` in `/chat`, shown on the page | a cited table is drawn as a real HTML table; a cited figure shows its description; "Show PDF page" displays the rendered PDF page (`GET /page/{n}.png`) |
| Chat history | `POST /chat` with `session_id`; `DELETE /chat/{id}` | last 20 turns kept in memory (lost on restart). Short follow-ups ("and for ridge?") reuse the previous question for search, and the last turns go to the LLM only to resolve words like "it" |
| Streaming answers | `POST /chat/stream` (server-sent events: `sources`, `token`..., `done`) | the model is asked for JSON, and maths is done in Python afterwards, so the answer is **verified first, then streamed word by word**; it is not raw model-token streaming |
| Cost and speed tracking | `metrics` in each reply, `GET /stats`, shown on the page | retrieval ms, LLM ms, total ms; tokens are **estimated** (about 4 characters per token); set `PRICE_IN_PER_M` / `PRICE_OUT_PER_M` (USD per million tokens) in `.env` to get a cost estimate (default 0) |
| Docker | `Dockerfile`, `docker-compose.yml` | `docker compose up --build` then open http://localhost:8000 (keys come from `.env`, not the image). **Not tested: Docker is not available where I built this.** |

## Main choices
**Reading the PDF** (`app/extract.py`, `app/chunking.py`). PyMuPDF reads every page with positions and fonts. Page headers/footers are dropped. Headings, chapter openers and bold "Term." paragraphs are detected from fonts, so every chunk knows its section and PDF page (1-48).

**Tables.** PyMuPDF's table finder (text strategy, the book has no ruling lines) finds the 15 tables; wrapped cells are merged back into one row; each table is ONE chunk stored as a markdown table plus a "row by row" sentence version, with its number, caption, section and page. The finder got two tables wrong (5.3.1 and A.1.1: a header was split into columns), fixed in `data/table_overrides.json`.

**Figures.** The 18 figures are drawn with vector graphics, so there is no image to embed. Each figure chunk = caption + a written description + the text labels found inside the drawing (e.g. the tree's node questions). The descriptions in `data/figure_descriptions.json` were written by Claude (the AI assistant I used) looking at the rendered pages, then committed so the tool runs without a vision model. All 18 were later compared one by one with the rendered PDF pages; this found one wrong description (Figure 1.5.1: the AI had invented the order of the workflow boxes and the feedback arrow) and three small errors (axis range of Fig. 4.1.1, the k=75 boundary in 6.1.1, a missing value in 8.2.1), all fixed. To regenerate with any vision model, render the page (`page.get_pixmap(dpi=150)`), send it with the caption and ask for \"all numbers, labels, axes and relationships\"; replace the JSON entry and run `python scripts/build_index.py`.

**Chunks.** The book is already built from short self-contained units (a Definition, a "Term." paragraph, a Worked Example, a Key Idea). A chunk = one such unit (typically 200-700 characters, about 50-180 tokens) - big enough to hold a whole idea, small enough to keep the embedding focused. Units under 220 characters are merged with neighbours of the same section (max 1,100). Tables, figures, formulas+definition and worked examples are never split. 257 chunks: 220 text, 15 table, 18 figure, 4 formula.

**Search.** Hybrid (`app/retrieval.py`). Every chunk has (1) a TF-IDF vector (words + bigrams: exact terms, numbers, "40k", labels) and (2) a dense embedding **stored in a ChromaDB collection** (`data/chroma`, rebuilt at start-up). Score = TF-IDF cosine + W x dense cosine. The dense embedding is sentence-transformers (`all-MiniLM-L6-v2`) when that package is installed and its model can be downloaded (**not tested: I had no access to Hugging Face where I built this**); otherwise it falls back to LSA (a 128-dimension SVD of the TF-IDF matrix), which works offline but adds little on paraphrases (measured in TEST_REPORT.md). `EMBEDDER=tfidf` turns the dense part off, `VECTOR_STORE=numpy` avoids ChromaDB. Questions that name "Table 3.5.1", "Figure 7.1.1" or "page 16" get a score boost. Top 8 chunks go to the LLM.

**Answering.** The LLM gets only the retrieved chunks and must return JSON: `answerable`, `answer`, `expression`, `used` chunk ids. If nothing in the book shares words with the question (TF-IDF similarity < 0.05) the LLM is not even called. Technical-looking words of the question that never occur in the book (e.g. \"GPT-4\") are listed to the LLM in a note (\"these terms do not appear anywhere in the book\"), which makes it refuse questions that only share common words with the book. If the model says `answerable: false` we return "I don't know" with empty sources. False premises are handled by the prompt (say what the book says).

**Maths.** The LLM writes only the formula with the numbers filled in (e.g. `40 + 2.1*70 - 1.5*5`); `app/calc.py` evaluates it with a restricted AST evaluator (no names, no calls except exp/log/sqrt...) and the number is inserted into the answer. The working is shown in the answer.

**API.** Blank/missing question -> 422; LLM failure -> 502 with a message; unreadable PDF/missing book -> 500/503 with a message.

## What does not work well yet
- **The full LLM pipeline has not been run end to end by me** (no API key in the environment where this was finished). Unit tests use a mocked LLM; `python scripts/evaluate.py full --write-report` fills the real numbers into `TEST_REPORT.md` once a key is in `.env`.
- **Paraphrases with no shared words fail.** \"Which methods struggle when the dataset is huge?\" (book: \"slow to scale to big data\") does not retrieve Table A.1.1 (test PAR1, retrieval 7/8 on the paraphrase set). The LSA fallback does not fix this; sentence-transformers should, but is untested.
- \"Not in the book\" for a question that shares real vocabulary with the book still relies on the LLM saying `answerable: false`.
- Figure facts are only as good as the descriptions; numbers read off plots are approximate.
- A chunk crossing a page break is cited with its first page.
- Docker files are untested. Chat history is in memory only (lost on restart).
