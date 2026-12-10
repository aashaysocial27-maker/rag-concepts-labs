# Lab 3 · Embed & index · a 15-minute guide for managers

**Concepts covered:** 6 Embeddings · 7 Cosine similarity · 8 HNSW · 9 Vector databases · 10 pgvector
**You need:** the playground link. An OpenAI or Gemini key (optional) makes the embeddings real.

## Why this matters to you
An **embedding** turns text into a list of numbers so that texts with the same meaning are close, even with no
words in common. That's how *"charged twice for my electricity bill"* finds *"duplicate bill payments are
reversed"*. A vector database stores millions of these and finds the closest fast.

## 1 · Meaning, not words (5 min) · concepts 6, 9
Open **🧭 3 · Embed & index** and click **Compare meanings**. A (Asha) and B (the policy) share few words but
are close; C (branch hours) is far. The toy model is a fixed rule; with a key, choose a real embedding model.

## 2 · Fast enough at 30,000 chunks (5 min) · concepts 7, 8
Click **Brute force vs HNSW**. Brute force compares the question with every vector. HNSW (a layered graph)
compares a small share and still finds almost all of the true nearest ten. A dial trades speed for accuracy.

> **Takeaway:** at our size, the search itself is fast and cheap. The hard part is the rest of the chain.

## 3 · The same in your database (3 min) · concept 10
The SQL at the bottom is the same search in PostgreSQL with pgvector: often enough, with no new system to run.

## 4 · What vectors can't tell (2 min)
POL-12 v6 (old) and v8 (a draft) mean almost the same as v7. Similarity can't tell current from outdated; that
needs metadata filters (Lab 5).

## Questions to take back to your team
1. Which embedding model, and is our data allowed to go to its provider?
2. Do we need a new vector database, or will our existing database do?
3. What happens to the index when we change the embedding model?
