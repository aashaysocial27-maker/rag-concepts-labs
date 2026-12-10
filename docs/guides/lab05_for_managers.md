# Lab 5 · Retrieve & rank · a 20-minute guide for managers

**Concepts covered:** 13 BM25 · 14 Hybrid search · 15 Metadata filtering · 16 Reranking
**You need:** the playground link. A Claude key (optional) makes the reranker real.

## Why this matters to you
Customers quote reference codes, misspell, mix Hindi and English, and ask about rules that changed. Search has to
find the right pieces, keep out what the assistant may not read, and put the best piece first, because the
assistant answers from the first few.

## 1 · Keywords and meaning (5 min) · concepts 13, 14
Open **🔎 4-5 · Rewrite, retrieve & rank**. Type *"I paid PowerCo twice, what does POL-07 say?"*, clear the
conversation box and switch **Search** between *bm25*, *vector* and *hybrid*.

- **BM25** is keyword search. It rewards rare words: *PowerCo* and *POL-07* count, *payment* is everywhere. It
  finds codes and names exactly, and misses other wording.
- **Vector** search matches meaning. It handles paraphrase, typos and Hinglish, and can miss an exact code.
- **Hybrid** runs both and merges the two lists.

On the 40 test questions, the right pieces were in the top 5 for 80% (BM25), 95% (vector) and 90% (hybrid). Hybrid
put the best piece first most often. Each method wins different kinds of question, and hybrid is the safest
short-list.

## 2 · Only what's allowed (5 min) · concept 15
Type *"Is the reversal time for double bill payments going down to 3 days?"* and untick **Filters**. The top two
results are a **draft** (POL-12 v8, not approved, says 3 days) and an **old version** (POL-12 v6, 7 days). Tick it
again: only the current, customer-facing policy (5 working days) comes up.

Without filters, old, draft or internal text reached the assistant on **11 of the 40** test questions. With
filters, on none.

> **Takeaway:** a prompt saying "ignore drafts" can't un-read them. A filter means the assistant never sees them.

## 3 · Put the best piece first (5 min) · concept 16
Type Asha's follow-up, *"Will I be told about a duplicate bill payment?"*, clear the conversation box, set
**Rerank** to *offline* and search. The notification section (POL-12 v7 §4: an SMS when the reversal is done)
moves from **4th to 1st**. A reranker reads the question and each piece together, which is slower but more
precise than search.

On the test set, adding the reranker raised the share found in the top 5 from 90% to 100%, and put the best piece
first more often. With a key, a model does the reranking, for one more call per question.

## 4 · Putting it together (5 min)
Turn on rewrite, hybrid search, filters and the reranker together. This is the tuned search the rest of the
track builds on: Lab 6 answers from it with citations, and Lab 7 measures it.

## Questions to take back to your team
1. Which of our questions mention codes, product names or reference numbers? Does our search find them exactly?
2. What must the assistant never read: drafts, old versions, staff notes, other customers' data? Is that enforced
   by a filter, or only by a prompt?
3. Is a reranker's extra time and cost worth its gain on our test set?
