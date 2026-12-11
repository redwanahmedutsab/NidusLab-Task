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
Run on 2026-12-11 17:04 with LLM_PROVIDER=gemini, retrieval = lexical TF-IDF + dense 'lsa' in chromadb.

| Group | Correct | Questions |
|---|---|---|
| text | 5/5 | 5 |
| table | 5/5 | 5 |
| figure | 6/6 | 6 |
| calc | 1/5 | 5 |
| notinbook | 5/5 | 5 |
| false_premise | 1/3 | 3 |
| paraphrase | 6/8 | 8 |
| **Total** | **29/37** | 37 |

Failed questions (raw answers in `tests/results_full.json`):

- **CAL2** (calc): The fraud model now flags 300 transactions, 95 of them fraudulent. What are its precision and recall?  
  expected: Precision 95/300 = 31.7%, recall 95/100 = 95%.  
  got: I don't know. The book 'Machine Learning Essentials' does not contain an answer to this question, and I only answer from the book.
- **CAL3** (calc): A logistic model gives a feature a weight of 0.7. By what factor does one extra unit multiply the odds?  
  expected: exp(0.7) = about 2.01 (the book says about 2).  
  got: According to Section 4.3 (Chapter 4 Exercises), a weight of 0.7 in a logistic model multiplies the odds by about 2, meaning each additional unit makes the event roughly twice as likely in odds terms.
- **CAL4** (calc): If the disease affects 10% of people (95% detection, 5% false positive), what fraction of positive results are true cases?  
  expected: 0.095/0.14 = about 67.9%.  
  got: I don't know. The book 'Machine Learning Essentials' does not contain an answer to this question, and I only answer from the book.
- **CAL5** (calc): Softmax: scores cat 2.0, dog 1.0, rabbit 0.1. What probability does cat get?  
  expected: exp(2)/(exp(2)+exp(1)+exp(0.1)) = about 65.9%.  
  got: According to section 4.3 (Worked Example: From scores to probabilities), when a three-class model outputs scores of 2.0 for "cat", 1.0 for "dog", and 0.1 for "rabbit", the softmax function converts th
- **FPR1** (false_premise): Does ridge regression set weights to exactly zero?  
  expected: No: only lasso does; ridge rarely sets any weight exactly to zero.  
  got: No, according to Table 3.5.1 and section 3.5, ridge regression does not set weights exactly to zero.
- **FPR2** (false_premise): Why does k-NN not need feature scaling?  
  expected: False premise: k-NN does need feature scaling (Table 6.2.1).  
  got: I don't know. The book 'Machine Learning Essentials' does not contain an answer to this question, and I only answer from the book.
- **PAR1** (paraphrase): Which methods struggle when the dataset is huge?  
  expected: k-nearest neighbours and kernel SVM scale slowly (Table A.1.1).  
  got: According to Table 2.3.1 in section 2.3, batch gradient descent has a cost per step of the "whole dataset," making it suitable for small problems rather than very large data. Conversely, stochastic gr
- **PAR4** (paraphrase): How many learnable weights does the 3-4-4-2 network contain?  
  expected: 46 parameters including biases (Figure 8.1.1).  
  got: According to Figure 8.1.1, the fully connected network with 3 inputs, two hidden layers of 4 units, and 2 outputs contains  parameters in total, including biases.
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
