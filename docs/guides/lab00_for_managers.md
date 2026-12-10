# Lab 0 · From LLM to RAG · a 15-minute guide for managers

**Concepts covered:** the bridge from the LLM track (context window, tokens, grounding) to RAG
**You need:** the playground link from your facilitator (or an engineer). No code, no account.

## Why this matters to you
In the LLM track, PowerCo's assistant answered from a handful of help articles: few enough to search whole and
paste in. ExampleBank has about 2,400 documents (30,000 pieces). Pasting them all into every question is either
impossible (it doesn't fit) or very expensive. **RAG** (retrieval-augmented generation) finds the few pieces that
answer the question and gives the model only those. Everything in this track is about finding the right pieces.

## 1 · The same question, four ways (8 min)
Open **🌉 From LLM to RAG** and click **Answer four ways** with Asha's question: *"I was charged twice for my
electricity bill. How long will the refund take?"*
- **The model alone** doesn't know ExampleBank's policy. It guesses, or it says it doesn't know.
- **The whole library in every prompt** answers here, because the course's library is tiny, but it also reads
  the old, draft and internal documents. At ExampleBank's real size it doesn't fit in the context window (LLM 12).
- **The LLM capstone's design** (search whole documents, send the top 3) works, but reads thousands of tokens a
  question, and nothing stops it reading an old or draft version.
- **RAG** sends 5 short pieces, filtered to current, customer-facing text.

## 2 · What it costs (5 min) · LLM 13
Read the second table: tokens per question and cost a month at 300,000 questions a day. Tokens are what you pay
for. RAG reads a fraction of what the LLM capstone's design reads.

> **Takeaway:** RAG is the LLM track's grounding (answer only from sources), with search added so the sources are
> the right ones and the bill stays small.

## 3 · The bridge map (2 min)
Open **🗺️ Bridge map** at the top. Each of the 21 RAG concepts lists the LLM concepts it builds on. Every lab
starts with the same "From the LLM track" box.

## Questions to take back to your team
1. How many documents would our assistant need, and how often do they change?
2. Do we know which versions are current and which are internal only?
3. What would it cost to send everything to the model, every time?
