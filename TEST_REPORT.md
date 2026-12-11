# Test report

Questions: `tests/questions.json` (37): text 5, table 5, figure 6, calculation 5, not in the book 5, false premise 3, hard paraphrases 8.
Commands: `pytest -q tests`, `python scripts/evaluate.py retrieval`, `python scripts/evaluate.py full --write-report --sleep 2`.
The 4 questions from the task statement are TAB1 (tables), FIG1 (tree), CAL1 (house price), FPR1 (ridge).

## Results measured so far
| Check | Result |
|---|---|
| Unit tests (extraction, 15 tables / 18 figures, ChromaDB store, calculator safety, API validation, LLM error, mocked answers, exact `/ask` format, chat history, evidence, streaming events, page images, stats, unknown-term note, corrected figure) | 19/19 pass |
| Every table cell compared with the PDF page text | all 15 tables match (Table 5.3.1: only its two-level "Predicted/Actual" header words are not found literally) |
| Every figure description compared with the rendered PDF page | 18/18 checked; 1 wrong (Fig. 1.5.1) and 3 with small errors fixed |
| Live server over HTTP with no LLM key (`/health`, `/page/47.png`, empty question -> 422, LLM missing -> 502, unrelated question -> "I don't know", sources []) | behaves as expected |
| Retrieval only (is the right page, and table/figure label, in the top 8 chunks?) with hybrid TF-IDF + ChromaDB (LSA embeddings) | text 5/5, table 5/5, figure 6/6, calc 5/5, false premise 3/3, paraphrase 7/8 (PAR1 fails). The 5 "not in book" questions cannot be scored by retrieval. |
| **Full answers with a real LLM** | **NOT RUN YET.** Run the command above with a key in `.env`; it fills the block below. |

## Full-pipeline results (written by `scripts/evaluate.py full --write-report`)
<!-- RESULTS:START -->
_Not run yet._
<!-- RESULTS:END -->

## Mistakes found (real ones, from building and testing)
1. **Wrong sections after the exercises.** The first chunker treated bold exercise numbers such as "3.4 Why must features be standardised..." as section headings, and missed chapter openers whose number and title are separate blocks (chapters 1, 4, 5...). Result: chunks cited section "3.4 Why must..." and "Chapter None Summary". Cause: headings were detected only by pattern. Fix: stop heading detection inside "Exercises", handle the two-block chapter opener. Found by printing every chunk before building the rest.
2. **Two tables extracted wrongly.** Table 5.3.1 (confusion matrix) came out as a mangled two-row table and Table A.1.1 split the header "Scales to big data" into two columns, which would make the "slow to scale" question unanswerable. Cause: rule-less tables with multi-line cells. Fix: manual overrides in `data/table_overrides.json`.
3. **House-price worked example ranked only 5th.** For "House-price model: 70 m², 5 years old. Price?" the exercise 3.1 chunk scores highest and the worked example holding the model (p. 16) came 5th. Cause: the question repeats the exercise's words. Fix: top-k raised to 8; the dense part of the hybrid search now ranks it 3rd. A paraphrased question could still miss it.
4. **A wrong figure description.** The AI-written description of Figure 1.5.1 listed the workflow boxes in the wrong order, left out the "Tune hyper-parameters" box, and said the "new data" arrow returns "to the start of the loop"; in the drawing it points at "Collect & clean data". A question about the workflow would have been answered from invented facts. Found by comparing all 18 descriptions with the rendered pages; fixed in `data/figure_descriptions.json`.
5. **Paraphrase with no shared words (PAR1).** "Which methods struggle when the dataset is huge?" does not retrieve Table A.1.1 ("slow to scale to big data"): TF-IDF only matches words and the LSA fallback learns no real synonyms. Not fixed; sentence-transformers is the intended remedy but could not be tested here.
6. **"Unknown term" check missed GPT-4.** The first version of the check split "GPT-4" into "gpt" and "4" and found "4" in the book, so the term was not flagged. Found by running the check over all test questions; fixed by ignoring digit-only parts. (Test question NIB3 "learning rate of GPT-4" has TF-IDF similarity 0.25, so it relies on this note and on the LLM answering `answerable: false`.)

## Known weak spots to test next
"Not in book" questions that share vocabulary with the book (NIB3); numbers read from plots; the paraphrase group with a real LLM and with sentence-transformers.
