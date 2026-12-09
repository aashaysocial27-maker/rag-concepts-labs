# The 21 RAG concepts and the LLM concepts they build on

Generated from `raglab/concepts.py`.

## By step

| # | Concept | Lab | Chain | In one line |
|---|---|---|---|---|
| 1 | Data collection & ingestion | 1 · Collect & parse | Ingest | Gather every document the assistant may need, and keep it up to date. |
| 2 | Document parsing | 1 · Collect & parse | Ingest | Turn messy files into clean text, keeping the structure. |
| 3 | Chunking strategies | 2 · Chunk | Ingest | Cut documents into pieces small enough to search and to fit in a prompt. |
| 4 | Embeddings | 3 · Embed & index | Vector | Turn text into lists of numbers that capture meaning. |
| 5 | Cosine similarity | 3 · Embed & index | Vector | Measure how close two meanings are. |
| 6 | Vector databases | 3 · Embed & index | Vector | A database built to store and search vectors. |
| 7 | pgvector | 3 · Embed & index | Vector | Vector search inside PostgreSQL. |
| 8 | Metadata filtering | 5 · Retrieve & rank | Ranking | Search only the chunks that are allowed and relevant. |
| 9 | BM25 | 5 · Retrieve & rank | Ranking | Classic keyword search that rewards rare, matching words. |
| 10 | Hybrid search | 5 · Retrieve & rank | Ranking | Combine keyword search and vector search. |
| 11 | Reranking | 5 · Retrieve & rank | Ranking | Read the short-list closely and put the best first. |
| 12 | Agentic RAG | 6 · Answer & cite | Question | Let the LLM decide what to search, and search again if needed. |
| 13 | Citations | 6 · Answer & cite | Trust | Show exactly which text each part of the answer came from. |
| 14 | Hit rate, Recall@k & Precision@k | 7 · Measure | Trust | Was the answer found in the top k (hit rate), how much of the evidence was found (recall), and how much of the top k is useful (precision). |
| 15 | HNSW indexes | 3 · Embed & index | Vector | Find the nearest vectors fast, without checking every one. |
| 16 | Query rewriting | 4 · Rewrite the query | Question | Rewrite the user's question into a better search query. |
| 17 | HyDE | 4 · Rewrite the query | Question | Search with a pretend answer instead of the question. |
| 18 | Contextual retrieval | 2 · Chunk | Ingest | Add a short explanation to each chunk before indexing it. |
| 19 | Parent-child chunking | 2 · Chunk | Ingest | Search with small pieces, answer with the bigger section. |
| 20 | GraphRAG | 6 · Answer & cite | Question | Retrieve through a map of entities and their relationships. |
| 21 | MRR & nDCG | 7 · Measure | Trust | Scores that reward putting the best chunk near the top. |

## Chains

- **Ingest** (1 → 2 → 3 → 19 → 18): Garbage in, garbage out: what you collect, parse and cut decides what search can ever find.
- **Vector** (4 → 5 → 15 → 6 → 7): Meaning as numbers, compared by angle, found fast, stored where your data already lives.
- **Ranking** (9 → 10 → 8 → 11): Keywords and meaning together, only what's allowed, then a close read to put the best first.
- **Question** (16 → 17 → 12 → 20): Search for what the customer means, not what they typed; search again when one look isn't enough.
- **Trust** (13 → 14 → 21): Show where each claim came from, and measure that search finds it.

## Bridge from the LLM track

| RAG concept | Builds on (LLM track) | How |
|---|---|---|
| 1 · Data collection & ingestion | [LLM 14 · Hallucinations](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/06_check_the_answer.ipynb) (LLM Lab 6) | a model can't be grounded on a document nobody collected: missing or stale documents bring back hallucinations |
| 2 · Document parsing | [LLM 1 · Tokenization](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/03_count_and_price.ipynb) (LLM Lab 3) | parsing junk (page footers, cookie banners) is tokens you pay for and the model has to read past |
| 3 · Chunking strategies | [LLM 4 · Context window](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/03_count_and_price.ipynb) (LLM Lab 3) | chunks exist because the whole library can't fit in the context window |
| 3 · Chunking strategies | [LLM 12 · Token pricing](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/03_count_and_price.ipynb) (LLM Lab 3) | every chunk you send is input tokens on the bill |
| 4 · Embeddings | [LLM 1 · Tokenization](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/03_count_and_price.ipynb) (LLM Lab 3) | an embedding model reads tokens too, and has its own input limit |
| 4 · Embeddings | [LLM 15 · Grounding with IDs](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/06_check_the_answer.ipynb) (LLM Lab 6) | LLM Lab 6, Part E met embeddings as 'search by meaning' to find the article to ground on |
| 5 · Cosine similarity | [LLM 3 · Self-attention](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/04_model_reads_it.ipynb) (LLM Lab 4) | the same dot product that attention uses to decide which tokens matter |
| 6 · Vector databases | [LLM 16 · Model selection](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/01_choose_the_model.ipynb) (LLM Lab 1) | choose a vector database the way you chose a model: hard requirements first, then test |
| 7 · pgvector | [LLM 21 · Open vs closed models](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/01_choose_the_model.ipynb) (LLM Lab 1) | like running an open model yourself: your data stays in your own database |
| 8 · Metadata filtering | [LLM 7 · System prompts](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/02_build_the_prompt.ipynb) (LLM Lab 2) | the system prompt says what the assistant may do; filters decide what it may read |
| 8 · Metadata filtering | [LLM 15 · Grounding with IDs](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/06_check_the_answer.ipynb) (LLM Lab 6) | grounding on trusted sources only: LLM Lab 6's injection defence, done in the search |
| 9 · BM25 | [LLM 13 · Token estimation](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/03_count_and_price.ipynb) (LLM Lab 3) | BM25 counts words, the way token estimation counts characters: simple, fast, surprisingly good |
| 10 · Hybrid search | [LLM 15 · Grounding with IDs](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/06_check_the_answer.ipynb) (LLM Lab 6) | LLM Lab 6, Part E combined keyword and meaning search with the same fusion (RRF) |
| 11 · Reranking | [LLM 16 · Model selection](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/01_choose_the_model.ipynb) (LLM Lab 1) | a reranker is a small model judging relevance, like LLM Lab 1's AI grader judging answers |
| 12 · Agentic RAG | [LLM 19 · Reasoning models](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/01_choose_the_model.ipynb) (LLM Lab 1) | a reasoning model deciding when to search again is thinking spent on retrieval |
| 12 · Agentic RAG | [LLM 9 · Structured outputs](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/05_model_writes.ipynb) (LLM Lab 5) | the model's decision (search or answer, and what) comes back as structured output |
| 13 · Citations | [LLM 15 · Grounding with IDs](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/06_check_the_answer.ipynb) (LLM Lab 6) | grounding with IDs (LLM 15): RAG supplies the IDs, and the guard checks each claim |
| 13 · Citations | [LLM 14 · Hallucinations](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/06_check_the_answer.ipynb) (LLM Lab 6) | a citation to the wrong chunk is still a hallucination, with a footnote |
| 14 · Hit rate, Recall@k & Precision@k | [LLM 16 · Model selection](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/01_choose_the_model.ipynb) (LLM Lab 1) | the test set and 'how sure can you be?' from LLM Lab 1, applied to search instead of answers |
| 15 · HNSW indexes | [LLM 25 · Quantization](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/07_improve_and_customise.ipynb) (LLM Lab 7) | like quantization: a little less exact for a lot faster; test that the right chunk is still found |
| 16 · Query rewriting | [LLM 6 · Prompt engineering](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/02_build_the_prompt.ipynb) (LLM Lab 2) | prompt engineering for the search engine: a clear, complete question finds better chunks |
| 16 · Query rewriting | [LLM 4 · Context window](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/03_count_and_price.ipynb) (LLM Lab 3) | the conversation history (context window) holds what 'and will I be told?' refers to |
| 17 · HyDE | [LLM 14 · Hallucinations](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/06_check_the_answer.ipynb) (LLM Lab 6) | a hallucinated answer, used on purpose: it sounds like the document, so it finds the document |
| 18 · Contextual retrieval | [LLM 10 · Prompt caching](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/04_model_reads_it.ipynb) (LLM Lab 4) | prompt caching makes writing a prefix for 30,000 chunks affordable (the document is the cached part) |
| 18 · Contextual retrieval | [LLM 12 · Token pricing](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/03_count_and_price.ipynb) (LLM Lab 3) | the prefix adds tokens to every chunk you index and send |
| 19 · Parent-child chunking | [LLM 4 · Context window](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/03_count_and_price.ipynb) (LLM Lab 3) | small chunks to search precisely, the bigger section to answer: spending the context window well |
| 20 · GraphRAG | [LLM 9 · Structured outputs](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/05_model_writes.ipynb) (LLM Lab 5) | entities and relationships are extracted with structured outputs |
| 21 · MRR & nDCG | [LLM 16 · Model selection](https://colab.research.google.com/github/aashaysocial27-maker/llm-concepts-labs/blob/main/notebooks/01_choose_the_model.ipynb) (LLM Lab 1) | a score you can compare between versions, like accuracy on the LLM test set, with its range |
