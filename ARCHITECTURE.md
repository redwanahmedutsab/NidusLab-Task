# Architecture

```
INDEXING (once)
Machine_Learning_Essentials.pdf
  -> extract.py   PyMuPDF: page text blocks (+fonts, positions) ; find_tables -> merge wrapped rows -> table_overrides.json
  -> chunking.py  headings/chapters from fonts -> section tracking
                  text units (Definition / Term. / Worked Example / Key Idea) -> merge tiny ones (<220 chars)
                  table  -> 1 chunk (markdown + row sentences + label/caption/page)
                  figure -> 1 chunk (caption + figure_descriptions.json + labels inside drawing)
                  formula -> kept inside its Definition chunk, type "formula"
  -> data/chunks.json  (id, type, section, page, label, caption, text)
  -> retrieval.py  embed every chunk (TF-IDF or sentence-transformers) -> numpy vector store

QUESTION
POST /ask {"question"} --validate (422 if empty)
  -> search: cosine sim + boost for "Table x.y.z / Figure x.y.z / page n"  -> top 8 chunks
  -> if best similarity < 0.05: "I don't know", sources []   (LLM not called)
  -> LLM (key from env) sees ONLY the 8 chunks, returns JSON {answerable, answer, expression, used}
       answerable=false -> "I don't know", sources []
       expression       -> calc.py safe evaluator -> number inserted into answer + working shown
  -> sources = chunks the model said it used -> {section, page, type, label}
  <- {"answer": "...", "sources": [...]}   (LLM failure -> 502)
```

BONUS LAYER (separate endpoints; /ask untouched)
browser (app/static/index.html) --POST /chat/stream--> qa.run(question, history[session_id])
   <- event sources (sources + evidence: table rows / figure description / page image url)
   <- event token ... (final verified answer, word by word)
   <- event done (retrieval_ms, llm_ms, total_ms, token estimates, cost estimate)
GET /page/{n}.png renders the PDF page ; GET /stats totals ; Docker: Dockerfile + docker-compose.yml
