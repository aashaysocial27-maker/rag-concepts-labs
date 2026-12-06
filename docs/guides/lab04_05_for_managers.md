# Labs 4-5 · Rewrite, retrieve & rank · a 20-minute guide for managers

**Concepts covered:** 16 Query rewriting · 17 HyDE · 9 BM25 · 10 Hybrid search · 8 Metadata filtering · 11 Reranking
**You need:** the playground link. A Claude key (optional) makes rewriting and reranking real.

## Why this matters to you
Customers ask *"and will I be told?"*, misspell, mix languages, quote reference codes. Search must turn the
message into a good query, combine keyword and meaning search, keep out what the assistant may not read, and put
the best piece first.

## 1 · Follow-ups (5 min) · concept 16
Open **🔎 4-5 · Rewrite, retrieve & rank**. The message is Asha's follow-up, *"and will I be told?"*, after her
first question. Search with **Rewrite** set to *off*, then *offline*. The rewritten query, *"Will I be told about
a duplicate bill payment?"*, finds the notification section.

## 2 · Keywords and meaning (4 min) · concepts 9, 10
Switch **Search** between *bm25* (keywords: great for codes like POL-07), *vector* (meaning: great for paraphrase
and Hinglish) and *hybrid* (both, fused). Hybrid is the safest short-list.

## 3 · Only what's allowed (5 min) · concept 8
Type *"Is the reversal time for double bill payments going down to 3 days?"* and untick **Filters**. The draft v8
and the old v6 come up first. Tick it again: only current, customer-facing text. Without filters, old, draft or
internal text reached the model on 11 of the 40 test questions.

> **Takeaway:** a prompt saying "ignore drafts" can't un-read them. A filter means the model never sees them.

## 4 · Read the short-list closely (4 min) · concept 11
Back to Asha's follow-up, rewrite *offline*, then set **Rerank** to *offline*. The SMS section moves from 4th to
first. A reranker reads question and piece together; with a key, a model does it, for one more call per question.

## 5 · HyDE (2 min) · concept 17
HyDE searches with a made-up answer instead of the question. Here it doesn't help (offline); measure before using.

## Questions to take back to your team
1. Which questions mention codes, product names or reference numbers? Are they found exactly?
2. What must the assistant never read? Is that a filter, or only a prompt?
3. Is a reranker's extra time and cost worth its gain on our test set?
