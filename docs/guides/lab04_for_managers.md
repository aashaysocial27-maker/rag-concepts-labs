# Lab 4 · Rewrite the query · a 15-minute guide for managers

**Concepts covered:** 16 Query rewriting · 17 HyDE
**You need:** the playground link. A Claude key (optional) makes the rewrites real, for a few cents.

## Why this matters to you
Customers don't type search queries. After *"I was charged twice for my electricity bill. How long will the refund
take?"*, Asha writes *"and will I be told?"*. The subject, a duplicate bill payment, is in the conversation, not in
her message, so search has nothing to match. Lab 4 decides **what to search for** before searching.

## 1 · Follow-ups have no subject (5 min) · concept 16
Open **🔎 4-5 · Rewrite, retrieve & rank**. The customer's message is Asha's follow-up, and the conversation box
holds her first question. Set **Rewrite the query** to *off* and click **Search**, then set it to *offline* and
search again. The query becomes *"Will I be told about a duplicate bill payment?"* and the notification section
comes up.

The lab measured the three follow-ups in the test set. Here is where the right section ranked, as typed and
rewritten:

| Follow-up | As typed | Rewritten |
|---|---|---|
| *"and will I be told?"* (duplicate bill payment) | 5th | 4th |
| *"and how long does it take?"* (SWIFT transfer) | 2nd | 1st |
| *"and when will the new one arrive?"* (stolen card) | 11th | 1st |

> **Takeaway:** search doesn't see the conversation. A rewrite puts the subject back. Asha's section is still
> 4th, and putting it first is reranking's job (Lab 5).

## 2 · Rules or a model? (3 min) · concept 16
The offline rewrite uses rules written for a few known subjects. A model can rewrite any conversation. With a key,
choose a model in **Rewrite the query** and compare. Each rewrite is one more model call before search. With a
small, fast model, rewriting 30% of 300,000 messages a day costs about $88 a month, plus a short wait each time.
Rewrite only when there is a conversation to draw from.

## 3 · HyDE: search with a pretend answer (5 min) · concept 17
Questions and policies are written differently. HyDE asks a model to write a pretend answer, with no documents,
and searches with that, because answers look like policies. Set **HyDE** to *offline* and search.

The guess can be wrong. For a Hinglish question about a double bill payment, the offline guess talked about bill
due dates and pulled the wrong pieces. On the 40 test questions, adding HyDE to the rewrite lowered the share of
right answers found in the top 5 from 90% to 80%. Check the by-kind table in the notebook to see where it helps
and where it hurts.

> **Takeaway:** HyDE is a bet. Keep it only if it wins on your own test set, and never show or log the pretend
> answer as if it were fact.

## 4 · What it costs and who sees it (2 min)
Every extra step before search adds time and tokens. The pretend answers must only be used to search: they are
made up.

## Questions to take back to your team
1. How many of our customers' messages are follow-ups? What do they refer to?
2. Is the extra model call worth it for every message, or only for follow-ups?
3. Would HyDE's pretend answers ever be shown, logged or used for anything but search? They must not be.
