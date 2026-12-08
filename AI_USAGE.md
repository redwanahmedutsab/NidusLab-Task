# AI usage - DRAFT: edit so every line is true for YOU

## Tools and what for
- Claude (claude.ai chat): planned the pipeline, wrote the first version of the code, the 29 test questions, the figure descriptions and the first draft of these documents.
- _Add any other tool you used (Copilot, ChatGPT, ...)._

## Who wrote what
- Mostly written by the AI: `extract.py`, `chunking.py`, `retrieval.py`, `qa.py`, `llm.py`, `main.py`, the bonus features (web page, streaming, history, metrics, Docker files), tests, `figure_descriptions.json` (written from page renders).
- Written / changed by me: _write what you really changed (prompt rules, thresholds, chunk size, descriptions you corrected...)._

## One AI idea I did not accept, and why
_Fill in. Example only if true: the AI's default was to answer calculations in the LLM; ..._ 

## One mistake the AI made and how I found it
The chunker treated bold exercise numbers ("3.4 Why must features...") as section headings, so chunks got the wrong section. I found it by printing all chunks and checking the section column. (Change if you found it differently.)

## Before you submit
Read the code until you can explain every file. Check each figure description against the PDF. Run the full evaluation and paste the numbers.
