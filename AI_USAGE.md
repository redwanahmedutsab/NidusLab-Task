# AI usage

> **TODO before you submit:** the two items marked TODO below can only be written by you. NidusLab penalises hidden AI use, so write what is true for you.

## Tools and what for
- Claude (claude.ai chat): planned the pipeline, wrote the first version of the code, the test questions, the figure descriptions and the first drafts of these documents. In a later review session it compared the project with the task PDF, checked all 18 figure descriptions and all 15 tables against the PDF, added the ChromaDB + hybrid search, the "unknown term" note, the 8 paraphrase questions and the self-writing test report, and updated the documents.
- TODO: add any other tool you used (Copilot, ChatGPT, ...), or delete this line.

## Who wrote what
- Mostly written by the AI: `extract.py`, `chunking.py`, `retrieval.py`, `qa.py`, `llm.py`, `main.py`, `calc.py`, the bonus features (web page, streaming, history, metrics, Docker files), the tests, `figure_descriptions.json` (written from page renders, then corrected after a full check).
- Written / changed by me: TODO - write what you really changed (prompt rules, thresholds, chunk size, descriptions you corrected, ...).

## One AI idea I did not accept, and why
TODO - write one real example from your own decisions. (For instance: letting the LLM do the arithmetic itself instead of only writing the formula for Python to evaluate, if that is what you decided and why.)

## One mistake the AI made and how I found it
The AI-written description of Figure 1.5.1 (the workflow diagram) was wrong: wrong box order, a missing "Tune hyper-parameters" box and a wrong target for the "new data" arrow. It would have made the chatbot answer workflow questions with invented facts. It was found by rendering every figure from the PDF and reading each description against the drawing. (Earlier, the AI's chunker also treated exercise numbers as section headings; that one was found by printing every chunk and checking the section column.)

## Before you submit
Read the code until you can explain every file. Run the full evaluation and keep the numbers it writes into TEST_REPORT.md.
