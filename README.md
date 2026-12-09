# RAG Concepts Labs

Hands-on labs for the **21 RAG concepts** in the RAG decks: eight Colab notebooks, one per step of the RAG
pipeline, a capstone that puts them together, and the **RAG Concepts Playground**, an app where you change one step
(the parser, the chunking, the search, the filters, the reranker) and see what search finds and what the model says.

It's the second track. The [LLM Concepts labs](https://github.com/aashaysocial27-maker/llm-concepts-labs) taught what
a model does with the text it's given; this one teaches how to give it the **right** text.

| Lab | Step | Concepts | Notebook | Manager guide |
|---|---|---|---|---|
| 0 | From LLM to RAG | the bridge: context window, tokens, grounding → retrieval | [open in Colab](https://colab.research.google.com/github/aashaysocial27-maker/rag-concepts-labs/blob/main/notebooks/00_from_llm_to_rag.ipynb) | [15 minutes](docs/guides/lab00_for_managers.md) |
| 1 | Collect & parse | 1 1 · Data collection & ingestion · 2 2 · Document parsing | [open in Colab](https://colab.research.google.com/github/aashaysocial27-maker/rag-concepts-labs/blob/main/notebooks/01_collect_and_parse.ipynb) | [15 minutes](docs/guides/lab01_for_managers.md) |
| 2 | Chunk | 3 3 · Chunking strategies · 19 19 · Parent-child chunking · 18 18 · Contextual retrieval | [open in Colab](https://colab.research.google.com/github/aashaysocial27-maker/rag-concepts-labs/blob/main/notebooks/02_chunk.ipynb) | [15 minutes](docs/guides/lab02_for_managers.md) |
| 3 | Embed & index | 4 4 · Embeddings · 5 5 · Cosine similarity · 15 15 · HNSW indexes · 6 6 · Vector databases · 7 7 · pgvector | [open in Colab](https://colab.research.google.com/github/aashaysocial27-maker/rag-concepts-labs/blob/main/notebooks/03_embed_and_index.ipynb) | [15 minutes](docs/guides/lab03_for_managers.md) |
| 4 | Rewrite the query | 16 16 · Query rewriting · 17 17 · HyDE | [open in Colab](https://colab.research.google.com/github/aashaysocial27-maker/rag-concepts-labs/blob/main/notebooks/04_rewrite_the_query.ipynb) | [15 minutes](docs/guides/lab04_for_managers.md) |
| 5 | Retrieve & rank | 9 9 · BM25 · 10 10 · Hybrid search · 8 8 · Metadata filtering · 11 11 · Reranking | [open in Colab](https://colab.research.google.com/github/aashaysocial27-maker/rag-concepts-labs/blob/main/notebooks/05_retrieve_and_rank.ipynb) | [20 minutes](docs/guides/lab05_for_managers.md) |
| 6 | Answer & cite | 13 13 · Citations · 12 12 · Agentic RAG · 20 20 · GraphRAG | [open in Colab](https://colab.research.google.com/github/aashaysocial27-maker/rag-concepts-labs/blob/main/notebooks/06_answer_and_cite.ipynb) | [15 minutes](docs/guides/lab06_for_managers.md) |
| 7 | Measure | 14 14 · Hit rate, Recall@k & Precision@k · 21 21 · MRR & nDCG | [open in Colab](https://colab.research.google.com/github/aashaysocial27-maker/rag-concepts-labs/blob/main/notebooks/07_measure.ipynb) | [15 minutes](docs/guides/lab07_for_managers.md) |
| 8 | **Capstone** | upgrade the LLM capstone's assistant to RAG, and a one-page summary | [open in Colab](https://colab.research.google.com/github/aashaysocial27-maker/rag-concepts-labs/blob/main/notebooks/08_capstone.ipynb) | [reading guide](docs/guides/capstone_for_managers.md) |

Running it for a group? See the [facilitator guide](docs/facilitator_guide.md), the [quick checks](docs/quizzes.md)
([answers](docs/quiz_answers.md)) and the [concept list](docs/concepts.md).

Each notebook has ✏️ exercises with automatic checks (a reference answer steps in if yours isn't right yet, so
**Run all** always works); solved versions are in `notebooks/solutions/`. Every lab runs free with no key.

## From the LLM track to RAG

RAG isn't a new subject: it's the LLM track's grounding with search in front. So the course makes the overlap
explicit:

- **Lab 0 · From LLM to RAG** answers one customer question four ways: the model alone, the whole library in the
  prompt, the LLM capstone's design (search a few whole documents), and RAG. Then it prices each at ExampleBank's
  real size: 2,400 documents, 30,000 chunks, 300,000 questions a day.
- **A "From the LLM track" box** opens every lab: for each RAG concept, the LLM concepts it builds on and why
  (embeddings ← tokens and the context window; citations ← grounding with IDs; contextual retrieval ← prompt
  caching; reranking ← the AI grader, and so on).
- **The bridge map** in the playground and in [docs/concepts.md](docs/concepts.md) shows all 21 concepts with
  their LLM links.
- **Same tools**: the same keys, models, spending cap and offline mode (`llmlab/` is shared with the LLM track),
  and the same habit: a test set and a number before every decision.
- **The capstone starts from the LLM capstone's assistant** (whole documents, keyword search, top 3, no filters),
  moves it to ExampleBank's library, and upgrades it step by step.

The story: in the LLM track, Asha asked PowerCo's assistant about a double charge. Here, she asks her bank,
ExampleBank: *"I was charged twice for my electricity bill. How long will the refund take?"*, then *"and will I be
told?"*. ExampleBank's library has the answer (POL-12 v7 §3 and §4), next to an old version, a draft and a staff
note that must never reach her.

## What answers

| Choice | Cost | Notes |
|---|---|---|
| Claude Haiku 5.5, Sonnet 5.5, Opus 5.5 | per token | Key: `ANTHROPIC_API_KEY`. Answers, query rewriting, HyDE, reranking, the agent. |
| OpenAI, Google Gemini | per token | Keys: `OPENAI_API_KEY`, `GEMINI_API_KEY`. Answers, and **real embeddings**. |
| xAI Grok | per token | Key: `XAI_API_KEY`. Answers. |
| Offline reader, toy embeddings, offline reranker | free | **Not models.** Fixed, readable rules, so every cell runs with no key. They show the direction of each effect, never real quality. |

**Keys:** save them in Colab's 🔑 Secrets under the names above, or don't: when you pick a model without a key, the
notebook asks for it (hidden input) and the playground opens its 🔑 panel. Keys typed in the playground stay in your
browser tab, in memory only. **Cost:** real API calls stop once a Python session has spent $2
(`providers.set_budget(5)` to change it).

## The playground

```python
from raglab.playground import launch
launch()        # in Colab: a public link you can share while the notebook runs
```

- **🌉 From LLM to RAG** (Lab 0): one question four ways, with tokens and cost at real size.
- **📄 1 · Collect & parse**: the library with what customers' assistant may read and why not; each file as
  received next to a naive and a careful parse, with how many sentences survived.
- **✂️ 2 · Chunk**: five strategies on any document, a contextual prefix, and all of them measured.
- **🧭 3 · Embed & index**: cosine similarity, brute force vs HNSW, and the pgvector SQL.
- **🔎 4-5 · Rewrite, retrieve & rank**: follow-ups, HyDE, BM25 / vector / hybrid, filters and the reranker.
- **💬 6 · Answer & cite**: answers with checked citations, an agent, and a graph.
- **📏 7 · Measure**: hit rate@k, Recall@k, Precision@k, MRR and nDCG for any pipelines, by kind of question, with the misses.
- **🗺️ Bridge map** (top): the 21 concepts and the LLM concepts they build on.

## Layout

```
raglab/            the RAG pipeline, one module per step: corpus_data and sources (ExampleBank's library as messy
                   files), ingest, parse, chunk, embed, index (flat, HNSW), store (filters, pgvector/SQLite), retrieve
                   (BM25, hybrid, rerank), rewrite (and HyDE), answer (citations, agent, graph), measure (the 40
                   test questions), pipeline (one Config for all seven steps), bridge (Lab 0), capstone, concepts,
                   checks for the exercises, quiz, and the playground
llmlab/            shared with the LLM track: keys, models, prices, providers, grounding, the offline demo
notebooks/         learner notebooks (with ✏️ TODOs) and solutions/
tools/             build_notebooks.py (notebooks are built from tools/nblabs/), run_notebooks.py
docs/              guides for managers, facilitator guide, quick checks, the concept list
tests/
```

On a laptop: `pip install -r requirements-dev.txt`, then `pytest -q` and `python tools/run_notebooks.py`.

ExampleBank, PowerCo, Asha and every policy here are fictional. Prices are from Anthropic's documentation in
December 2026 and change: check https://claude.com/pricing.
