# Quick checks: answers and explanations

## Lab 0

1. The LLM track's assistant answered from 13 short articles. Why can't ExampleBank just put its whole library in every prompt?
   **a) It doesn't fit the context window (LLM 4), and even where it would, every question pays for millions of input tokens (LLM 12)**. About 4.8 million tokens of documents: over the window, and about $0.48 a question on Haiku.

2. With no documents, the model says duplicates are reversed 'within 3 to 5 business days'. ExampleBank's policy says 5 working days. What is that?
   **a) A hallucination (LLM 14): fluent, confident, not your policy**. RAG's whole job is to put the right text in front of the model.

3. Which LLM concept does RAG's 'answer & cite' step reuse directly?
   **d) Grounding with IDs (LLM 15)**. RAG supplies the sources and their IDs; the citation check and guard are the same as in LLM Lab 6.

## Lab 1

1. POL-12 is a two-column PDF. A quick text extractor reads straight across both columns. What happens to search?
   **c) Sentences are cut and mixed, so the fact 'reversed within 5 working days' no longer exists anywhere to be found**. Garbage in, garbage out: parsing decides what search can ever find.

2. POL-12 v6 says 7 days, v7 says 5. Where should that be handled first?
   **b) At ingestion: record version and status, so search can keep only the current one**. Keep the metadata when you collect; filter with it when you search (Lab 5).

3. Why keep a content fingerprint (hash) of each file?
   **c) To spot duplicates, and to re-process only files that changed**. A nightly job then re-embeds a handful of files, not 2,400.

## Lab 2

1. Chunks are about 120 words. Why not one chunk per whole document?
   **a) Big chunks dilute meaning and cost more tokens to send; small ones cut facts in half. Size is a trade-off you measure**. Measure recall and tokens per answer for each size.

2. Parent-child chunking searches small pieces but answers with the bigger section. Why?
   **d) Small pieces match a question precisely; the section gives the model enough context to answer**. 'Reversed within 5 working days' is found as a sentence; the model then reads §3–§4, so it can say how Asha will be told too.

3. POL-12 §3 says 'reversed within 5 working days' but never 'charged twice' or 'electricity'. What helps search find it for Asha?
   **b) A contextual prefix: '[From POL-12 v7, Duplicate card and bill payments, §3 Timeline]'**. Contextual retrieval (concept 18). Prompt caching (LLM 10) makes writing 30,000 prefixes affordable.

## Lab 3

1. Cosine similarity of 0.95 between a question and a chunk means...
   **a) their vectors point in almost the same direction: similar meaning**. Cosine compares direction, not length or exact words.

2. Why do vector databases use an index such as HNSW?
   **a) To find near neighbours without comparing the question with every one of millions of vectors, accepting a small chance of missing one**. Measure the trade-off: vectors compared vs recall against exact search.

3. ExampleBank already runs PostgreSQL. Why might pgvector beat a separate vector database?
   **d) Vectors live next to the rows and their metadata: one system, one backup, filters in the same SQL query**. Choose like a model (LLM 16): requirements first, then test at your scale.

## Lab 4

1. After 'I was charged twice…', Asha writes 'and will I be told?'. Why does search fail on it as typed?
   **d) The subject (a duplicate bill payment) is in the conversation, not in the message, so search has nothing to match**. Rewrite it with the history: 'Will I be told about a duplicate bill payment?'

2. HyDE searches with...
   **a) a made-up answer, because answers look more like documents than questions do**. The pretend answer may be wrong (LLM 14); it's only used to search, never shown.

3. When can HyDE hurt?
   **b) When the pretend answer goes off on the wrong topic, it pulls the wrong chunks**. Measure it by kind of question; keep it only where it helps.

## Lab 5

1. 'What is 1800 555 0199 for?' Which search is most likely to find it?
   **a) BM25 (exact rare words and numbers)**. Embeddings blur codes and numbers; keyword search rewards rare exact tokens.

2. Hybrid search combines BM25 and vector rankings with reciprocal rank fusion. Why ranks, not scores?
   **a) BM25 scores and cosine similarities are on different scales; ranks can be added fairly**. 1/(60 + rank) from each list, added up.

3. Search found POL-12 v6 (superseded) and the internal staff note. What fixes it?
   **b) Metadata filtering: only active, customer-facing chunks are searched**. Filtering decides what the model may read; the system prompt can't un-read it.

## Lab 6

1. Every sentence of an answer cites a chunk ID. Is it correct?
   **a) Not necessarily: check that the cited chunk actually says it (numbers and words)**. A citation to the wrong chunk is a hallucination with a footnote (LLM 14, 15).

2. When does agentic RAG help most?
   **b) Questions with several parts, or where the first search finds nothing useful**. Each extra search costs time and tokens: let it decide, but cap the steps.

3. 'Which policies can lead to a refund?' Why can GraphRAG beat top-5 search here?
   **a) The answer is spread over many documents; a map of entities (Refund → POL-07, POL-12, POL-18, POL-33) collects them all**. Top-k search returns the k most similar chunks, which may all be from one document.

## Lab 7

1. Recall@5 = 80% means...
   **a) for 80% of test questions, a chunk with the answer was in the top 5**. It measures search, not the answer.

2. Ranks of the right chunk for five questions: 2, 1, 4, not found, 3. MRR is about...
   **d) 0.42**. (1/2 + 1 + 1/4 + 0 + 1/3) / 5 ≈ 0.42.

3. Recall is high but answers to fee questions are still wrong. Where do you look first?
   **c) Upstream: did parsing keep the fee table as rows? Bad chunks can still be 'found'**. Measure by kind of question; trace failures back along the chain.

