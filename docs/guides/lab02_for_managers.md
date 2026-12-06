# Lab 2 · Chunk · a 15-minute guide for managers

**Concepts covered:** 3 Chunking · 19 Parent-child retrieval · 18 Contextual retrieval
**You need:** the playground link. No code, no account.

## Why this matters to you
Search returns **chunks**, not documents. How you cut documents decides what can be found and how much the model
reads (and you pay for) per question.

## 1 · Five ways to cut (6 min) · concept 3
Open **✂️ 2 · Chunk**, document `pol-12-v7`. Switch **Strategy**:
- *whole document*: nothing cut; finds a lot, reads a lot.
- *fixed*: every N words, with a little overlap; cuts through sentences.
- *sentence*: whole sentences packed together.
- *heading*: one chunk per section (§1 Scope, §2 Reporting…): the way the policy was written.
- *parent-child*: search small pieces, give the model the bigger section around them (concept 19).

## 2 · Measure, don't guess (5 min)
Click **Measure every strategy on the 40 test questions**. Read two columns together: **recall@5** (was the
answer in the 5 pieces?) and **tokens read per question** (cost). Bigger pieces score high recall almost by
definition, and cost more.

## 3 · A line of context (4 min) · concept 18
Tick **Contextual prefix**. Each chunk now starts with *"From POL-12 v7, Duplicate card and bill payments, §3
Timeline"*. A chunk that says "within 5 working days" now also says *of what*. In the notebook this lifts recall
from 83% to 88% on the test set. Writing such lines with a model costs one call per chunk; prompt caching
(LLM 10) makes that affordable.

## Questions to take back to your team
1. Do our documents have headings we could cut on?
2. When a piece is found, does it make sense on its own?
3. Have we measured chunk size against both recall and cost?
