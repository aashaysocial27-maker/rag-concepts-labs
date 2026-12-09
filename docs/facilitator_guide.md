# Facilitator guide

How to run the RAG Concepts labs with a group: what to set up, three agendas, what to say at each lab, and where
people get stuck. This track follows the [LLM Concepts labs](https://github.com/aashaysocial27-maker/llm-concepts-labs):
people who did that track will recognise the keys, the playground, the spending cap and the test-set habit.

## Who it's for

| Group | Uses | Needs |
|---|---|---|
| **Engineers, data people** | the Colab notebooks (Labs 0-7, then the capstone) | a Google account; Python helps |
| **Managers, product owners** | the playground and the 15-20 minute guides in `docs/guides/` | a browser and the link you share |
| **Mixed rooms** | engineers drive the notebooks; managers follow the same step in the playground | both of the above |

Everything runs free with no key: the **offline reader** (picks the best sentence; not a model), **toy
embeddings** (fixed word groups) and an **offline reranker** (a close-read rule). They show the *direction* of each
effect. A Claude key makes answers, rewriting and reranking real; an OpenAI or Gemini key makes the embeddings real.

## Before the day (about 1 hour, a week ahead)

1. **Open Lab 0** in Colab and run it. Note anything your network blocks (GitHub, the API hosts).
2. **Decide on keys** (same options as the LLM track): each participant brings one with a limit set; you lend one
   per table in their Colab 🔑 Secrets; or none, and everything runs offline.
3. **The spending cap** is $2 a Python session; change it with `providers.set_budget(...)`. A full day with keys
   costs well under a dollar a person on Haiku: answers read about 600 tokens.
4. **Start the playground** for the managers: run the last cell of any lab in Colab and share the public link.
5. Print or share `docs/quizzes.md` (answers in `docs/quiz_answers.md`) and `docs/concepts.md` (the 21 concepts and
   the LLM concepts each builds on).

## Agendas

### Half day (3½ hours): managers and mixed rooms, in the playground

| Time | What | Notes |
|---|---|---|
| 0:00 | **Lab 0** guide: the same question four ways; the bridge map | Ask who did the LLM track; let them explain the LLM column |
| 0:20 | **Lab 1** guide: the library and the two parsers | Watch the fee table break under the naive parser |
| 0:45 | **Lab 2** guide: chunking, measured | Recall *and* tokens, never one alone |
| 1:10 | **Lab 3** guide: meaning and HNSW | Keep it short: "search is the easy part at our size" |
| 1:25 | Break | |
| 1:40 | **Labs 4-5** guide: follow-ups, hybrid, filters, reranking | The filter demo (the draft comes up first) is the moment |
| 2:20 | **Lab 6** guide: citations, the agent, the graph | |
| 2:45 | **Lab 7** guide: measure the pipelines | Read the "by kind" table as a detective |
| 3:05 | Quick checks; the "Questions to take back" | Write the answers down: they are the team's RAG checklist |
| 3:30 | End | |

### Full day: engineers, in the notebooks

Every notebook runs end to end with **Run all**, so skipping a part never breaks a later one.

| Time | Lab | In the room | Homework |
|---|---|---|---|
| 9:00 | 0 | Setup; the four ways; the cost exercise | the bridge table |
| 9:45 | 1 | Collect, metadata, the two parsers; the "customers see it" exercise | the change log |
| 10:45 | 2 | Five strategies measured; split by heading; contextual prefix | parent-child, cost of prefixes |
| 11:45 | 3 | Cosine exercise; what vectors can't tell; HNSW | pgvector / SQLite |
| 12:30 | Lunch | | |
| 13:15 | 4 | Rewriting follow-ups (exercise) | HyDE |
| 14:00 | 5 | BM25 vs vector by kind; RRF (exercise); filters; rerank | a real reranker with a key |
| 15:00 | 6 | Cited IDs (exercise); good search, good answers; the agent | GraphRAG |
| 15:45 | 7 | hit rate, Recall@k, Precision@k and MRR (exercises); the detective table; the finding-vs-writing 2×2 | add your own question |
| 16:30 | Quick checks; set the capstone | | Capstone (`08_capstone`) |

### Two days: everything

Day 1: Labs 0-4. Day 2: Labs 5-7, then the capstone in the afternoon, with teams presenting their one-page summary.

## Lab by lab: what to say, where people get stuck

**Lab 0 · From LLM to RAG.** The LLM capstone searched a few whole articles; that stops working at 2,400
documents. Stuck point: at the course's size the whole library *fits*; the real-size cost table is the argument.

**Lab 1 · Collect & parse.** The least glamorous lab and the one that breaks most real projects. Ask: *who in your
organisation knows which version of a policy is current?*

**Lab 2 · Chunk.** Bigger chunks win recall and lose on cost; there's no free lunch. The contextual prefix moves
most questions up and a few down: that's why you measure the whole set.

**Lab 3 · Embed & index.** The toy embeddings are a rule, so real ones will rank differently. The key lesson is
what vectors *can't* do: v6, v7 and v8 of POL-12 look the same to them.

**Lab 4 · Rewrite the query.** Follow-ups fail without rewriting. HyDE hurts here offline: a good reminder that a
technique in a blog post still has to pass your test set.

**Lab 5 · Retrieve & rank.** Filters are the security lesson: the draft comes first for exactly the customer who
asks about it. Link it to LLM Lab 6's prompt injection: ground only on trusted sources.

**Lab 6 · Answer & cite.** The careless and tuned pipelines answer with the same reader: the difference is search.
Agents and graphs are powerful and expensive; ask which questions really need them.

**Lab 7 · Measure.** Everything earlier ended in this table. The 40-question range (77%-96% for 90%) surprises
people, as in LLM Lab 1.

**Capstone.** Teams start from the LLM capstone's design and upgrade it step by step, then write a one-page summary
(`docs/guides/capstone_for_managers.md` is the manager's reading guide).

## When things go wrong

| Symptom | Likely cause | Fix |
|---|---|---|
| "offline" appears with a key set | the key isn't in Colab Secrets under the exact name, or notebook access is off | 🔑 panel → toggle *Notebook access*; names in the README |
| real embeddings don't load | no OpenAI or Gemini key, or `sentence-transformers` isn't installed | the toy embeddings still teach the lesson |
| "spending cap reached" | the session spent its cap | `providers.set_budget(5)` in a cell |
| the playground link stopped | the Colab runtime ended | re-run the launch cell; share the new link |
| numbers differ from the notebook text | you used keys or real embeddings | expected: the text describes the offline run |

## Checking learning

Each lab ends with a three-question quick check (in the notebook and in `docs/quizzes.md`), and the exercises check
themselves with ✅ or a hint. The capstone's one-page summary is the final assessment.
