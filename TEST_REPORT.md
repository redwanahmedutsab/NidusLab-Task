# Test report

Questions: `tests/questions.json` (29): text 5, table 5, figure 6, calculation 5, not in the book 5, false premise 3.
Commands: `pytest -q tests`, `python scripts/evaluate.py retrieval`, `python scripts/evaluate.py full`.

## Results measured so far
| Check | Result |
|---|---|
| Unit tests (extraction, 15 tables / 18 figures, calculator safety, API validation, LLM error, mocked answers, exact `/ask` format, chat history, evidence, streaming events, page images, stats) | 14/14 pass |
| Live server over HTTP, no LLM key (`/`, `/health`, `/page/47.png`, empty question -> 422, LLM missing -> 502, unrelated question -> "I don't know") | behaves as expected |
| Retrieval only (is the right page, and table/figure label, in the top 8 chunks?) | see `python scripts/evaluate.py retrieval` output: text 5/5, table 5/5, figure 6/6, calc 5/5, false premise 3/3 (the 5 "not in book" questions cannot be scored by retrieval) |
| **Full answers with a real LLM** | **NOT RUN YET - run `python scripts/evaluate.py full` with your key and paste the table here** |

| Group | Retrieval hit | Full answer correct |
|---|---|---|
| Text (5) | 5/5 | _fill in_ |
| Table (5) | 5/5 | _fill in_ |
| Figure (6) | 6/6 | _fill in_ |
| Calculation (5) | 5/5 | _fill in_ |
| Not in book (5) | n/a | _fill in_ |
| False premise (3) | 3/3 | _fill in_ |

The 4 questions from the task statement are TAB1 (tables), FIG1 (tree), CAL1 (house price), FPR1 (ridge).

## Mistakes found (real ones, from building and testing)
1. **Wrong sections after the exercises.** My first chunker treated bold exercise numbers such as "3.4 Why must features be standardised..." as section headings, and missed chapter openers whose number and title are separate blocks (chapters 1, 4, 5...). Result: chunks cited section "3.4 Why must..." and "Chapter None Summary". Cause: headings were detected only by pattern. Fix: stop heading detection inside "Exercises", handle the two-block chapter opener. Found by printing every chunk before building the rest.
2. **Two tables extracted wrongly.** Table 5.3.1 (confusion matrix) came out as a mangled two-row table and Table A.1.1 split the header "Scales to big data" into two columns, which would make the "slow to scale" question unanswerable. Cause: rule-less tables with multi-line cells. Fix: manual overrides in `data/table_overrides.json`.
3. **House-price worked example ranked only 5th.** For "House-price model: 70 m², 5 years old. Price?" the exercise 3.1 chunk scores highest and the worked example holding the model (p. 16) came 5th. Cause: the question repeats the exercise's words. With top-6 it was at the edge; I raised top-k to 8. A paraphrased question could still miss it.
4. (Test-set error) my key for the "weight 0.7" question pointed at page 19; the odds example is on page 21. Fixed.

## Known weak spots to test next
"Not in book" questions that share vocabulary with the book (NIB3 "learning rate of GPT-4" has similarity 0.25, so it relies on the LLM saying `answerable: false`); numbers read from plots.
