# Lab 7 · Measure · a 15-minute guide for managers

**Concepts covered:** 14 Hit rate, Recall@k & Precision@k · 21 MRR and nDCG · answer correctness
**You need:** the playground link. No code, no account.

## Why this matters to you
Every change (a new parser, chunk size, embedding model, reranker) can make search better on some questions and
worse on others. A test set of real questions, each labelled with the text that answers it, tells you which.

## 1 · The scores (6 min) · concepts 14, 21
Open **📏 7 · Measure**, keep the first three pipelines ticked and click **Measure on the 40 test questions**.
- **hit rate@5**: in what share of questions was a piece with the answer among the 5 the model reads?
- **Recall@5**: of all the pieces a full answer needs, what share were among those 5?
- **Precision@5**: of the 5 pieces sent to the model, what share were useful? (Low precision = paying to send noise.)
- **Answer correctness**: does the answer state the right fact? An answer can match a stale document and still be wrong, so this is checked separately from search.
- **range**: with only 40 questions, 90% means "probably between 77% and 96%". Small gaps may be noise.
- **MRR**: is the right piece **first**? (1 = always first, 0.5 = typically second.)
- **forbidden chunks**: questions where old, draft or internal text was found.
- **tokens read**: what each question costs to answer.

## 2 · Where it fails (6 min)
The two tables below show results **by kind** of question (follow-ups, tables, codes, outdated traps…) and the
questions missed. Each kind points to a step: tables → parsing; outdated → filters; follow-ups → rewriting; codes
→ keyword search.

## 3 · Compare (3 min)
Tick *LLM capstone* and *Tuned*. The tuned RAG pipeline finds the answer on every question, never lets forbidden
text through, and reads about half the tokens.

## Questions to take back to your team
1. Who writes and owns our search test set? How do real complaints get into it?
2. What hit rate, recall and MRR do we need before launch, and with how many questions behind them?
3. Do we re-measure after every change?
