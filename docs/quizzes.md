# Quick checks

Three questions per lab. Answers: [quiz_answers.md](quiz_answers.md).

## Lab 0

1. The LLM track's assistant answered from 13 short articles. Why can't ExampleBank just put its whole library in every prompt?
   - a) It doesn't fit the context window (LLM 12), and even where it would, every question pays for millions of input tokens (LLM 13)
   - b) It would be too accurate
   - c) Models refuse long prompts
   - d) Libraries are private

2. With no documents, the model says duplicates are reversed 'within 3 to 5 business days'. ExampleBank's policy says 5 working days. What is that?
   - a) A hallucination (LLM 21): fluent, confident, not your policy
   - b) A rounding difference
   - c) A retrieval error
   - d) A citation

3. Which LLM concept does RAG's 'answer & cite' step reuse directly?
   - a) Temperature
   - b) LoRA
   - c) Tokenization
   - d) Grounding with IDs (LLM 22)

## Lab 1

1. POL-12 is a two-column PDF. A quick text extractor reads straight across both columns. What happens to search?
   - a) Only the tables break
   - b) It gets faster
   - c) Sentences are cut and mixed, so the fact 'reversed within 5 working days' no longer exists anywhere to be found
   - d) Nothing: search reads words, not layout

2. POL-12 v6 says 7 days, v7 says 5. Where should that be handled first?
   - a) By deleting old PDFs by hand
   - b) At ingestion: record version and status, so search can keep only the current one
   - c) Nowhere: the model will notice
   - d) In the prompt: tell the model to prefer newer documents

3. Why keep a content fingerprint (hash) of each file?
   - a) For citations
   - b) To count tokens
   - c) To spot duplicates, and to re-process only files that changed
   - d) To encrypt it

## Lab 2

1. Chunks are about 120 words. Why not one chunk per whole document?
   - a) Big chunks dilute meaning and cost more tokens to send; small ones cut facts in half. Size is a trade-off you measure
   - b) The model can't read more than one chunk
   - c) Chunks must be exactly 120 words
   - d) Documents can't be embedded

2. Parent-child chunking searches small pieces but answers with the bigger section. Why?
   - a) To avoid citations
   - b) It's cheaper to search
   - c) Parents are always more relevant
   - d) Small pieces match a question precisely; the section gives the model enough context to answer

3. POL-12 §3 says 'reversed within 5 working days' but never 'charged twice' or 'electricity'. What helps search find it for Asha?
   - a) Higher temperature
   - b) A contextual prefix: '[From POL-12 v7, Duplicate card and bill payments, §3 Timeline]'
   - c) A bigger model
   - d) Removing the heading

## Lab 3

1. Cosine similarity of 0.95 between a question and a chunk means...
   - a) their vectors point in almost the same direction: similar meaning
   - b) the chunk is 95% correct
   - c) the chunk is 95% of the document
   - d) 95% of the words match

2. Why do vector databases use an index such as HNSW?
   - a) To find near neighbours without comparing the question with every one of millions of vectors, accepting a small chance of missing one
   - b) To store text
   - c) To make vectors exact
   - d) For filtering

3. ExampleBank already runs PostgreSQL. Why might pgvector beat a separate vector database?
   - a) It doesn't need an index
   - b) It's always faster
   - c) It has better embeddings
   - d) Vectors live next to the rows and their metadata: one system, one backup, filters in the same SQL query

## Lab 4

1. After 'I was charged twice…', Asha writes 'and will I be told?'. Why does search fail on it as typed?
   - a) It's too short to embed
   - b) Because of filters
   - c) Search can't handle questions
   - d) The subject (a duplicate bill payment) is in the conversation, not in the message, so search has nothing to match

2. HyDE searches with...
   - a) a made-up answer, because answers look more like documents than questions do
   - b) the top chunk
   - c) the question's keywords
   - d) the user's history

3. When can HyDE hurt?
   - a) Never
   - b) When the pretend answer goes off on the wrong topic, it pulls the wrong chunks
   - c) Only with BM25
   - d) When the question is long

## Lab 5

1. 'What is 1800 555 0199 for?' Which search is most likely to find it?
   - a) BM25 (exact rare words and numbers)
   - b) Vector search
   - c) Neither
   - d) HyDE

2. Hybrid search combines BM25 and vector rankings with reciprocal rank fusion. Why ranks, not scores?
   - a) BM25 scores and cosine similarities are on different scales; ranks can be added fairly
   - b) It's faster
   - c) Ranks are more accurate
   - d) Scores aren't available

3. Search found POL-12 v6 (superseded) and the internal staff note. What fixes it?
   - a) A better reranker
   - b) Metadata filtering: only active, customer-facing chunks are searched
   - c) Telling the model to ignore them
   - d) A bigger k

## Lab 6

1. Every sentence of an answer cites a chunk ID. Is it correct?
   - a) Not necessarily: check that the cited chunk actually says it (numbers and words)
   - b) Yes, citations prove it
   - c) Only if the model is big
   - d) Only if k is 5

2. When does agentic RAG help most?
   - a) When there are no documents
   - b) Questions with several parts, or where the first search finds nothing useful
   - c) When latency must be lowest
   - d) Simple, one-fact questions

3. 'Which policies can lead to a refund?' Why can GraphRAG beat top-5 search here?
   - a) The answer is spread over many documents; a map of entities (Refund → POL-07, POL-12, POL-18, POL-33) collects them all
   - b) It uses a better model
   - c) It doesn't need parsing
   - d) It reads faster

## Lab 7

1. Recall@5 = 80% means...
   - a) for 80% of test questions, a chunk with the answer was in the top 5
   - b) the top chunk is right 80% of the time
   - c) 80% of chunks are relevant
   - d) 80% of answers are correct

2. Ranks of the right chunk for five questions: 2, 1, 4, not found, 3. MRR is about...
   - a) 0.8
   - b) 0.6
   - c) 2.5
   - d) 0.42

3. Recall is high but answers to fee questions are still wrong. Where do you look first?
   - a) The reranker
   - b) Temperature
   - c) Upstream: did parsing keep the fee table as rows? Bad chunks can still be 'found'
   - d) A bigger model

