"""Three quick questions per lab (0 = the bridge), checked in the notebook; answers with explanations are in
docs/quiz_answers.md (built from this file by tools/build_notebooks.py).

    from raglab import quiz
    quiz.show(1)
    quiz.check(1, "c a b")
"""
from __future__ import annotations

import random

QUIZ = {
    0: [
        ("The LLM track's assistant answered from 13 short articles. Why can't ExampleBank just put its whole library "
         "in every prompt?",
         ["Models refuse long prompts", "It doesn't fit the context window (LLM 4), and even where it would, every "
          "question pays for millions of input tokens (LLM 12)", "Libraries are private", "It would be too accurate"],
         "b", "About 4.8 million tokens of documents: over the window, and about $0.48 a question on Haiku."),
        ("With no documents, the model says duplicates are reversed 'within 3 to 5 business days'. ExampleBank's "
         "policy says 5 working days. What is that?",
         ["A rounding difference", "A hallucination (LLM 14): fluent, confident, not your policy",
          "A retrieval error", "A citation"], "b", "RAG's whole job is to put the right text in front of the model."),
        ("Which LLM concept does RAG's 'answer & cite' step reuse directly?",
         ["Temperature", "Grounding with IDs (LLM 15)", "LoRA", "Tokenization"], "b",
         "RAG supplies the sources and their IDs; the citation check and guard are the same as in LLM Lab 6."),
    ],
    1: [
        ("POL-12 is a two-column PDF. A quick text extractor reads straight across both columns. What happens to "
         "search?", ["Nothing: search reads words, not layout", "Sentences are cut and mixed, so the fact "
                     "'reversed within 5 working days' no longer exists anywhere to be found",
                     "It gets faster", "Only the tables break"], "b",
         "Garbage in, garbage out: parsing decides what search can ever find."),
        ("POL-12 v6 says 7 days, v7 says 5. Where should that be handled first?",
         ["In the prompt: tell the model to prefer newer documents", "At ingestion: record version and status, so "
          "search can keep only the current one", "Nowhere: the model will notice", "By deleting old PDFs by hand"],
         "b", "Keep the metadata when you collect; filter with it when you search (Lab 5)."),
        ("Why keep a content fingerprint (hash) of each file?",
         ["To encrypt it", "To spot duplicates, and to re-process only files that changed", "To count tokens",
          "For citations"], "b", "A nightly job then re-embeds a handful of files, not 2,400."),
    ],
    2: [
        ("Chunks are about 120 words. Why not one chunk per whole document?",
         ["Documents can't be embedded", "Big chunks dilute meaning and cost more tokens to send; small ones cut "
          "facts in half. Size is a trade-off you measure", "Chunks must be exactly 120 words",
          "The model can't read more than one chunk"], "b", "Measure recall and tokens per answer for each size."),
        ("Parent-child chunking searches small pieces but answers with the bigger section. Why?",
         ["Small pieces match a question precisely; the section gives the model enough context to answer",
          "It's cheaper to search", "Parents are always more relevant", "To avoid citations"], "a",
         "'Reversed within 5 working days' is found as a sentence; the model then reads §3–§4, so it can say "
         "how Asha will be told too."),
        ("POL-12 §3 says 'reversed within 5 working days' but never 'charged twice' or 'electricity'. What helps "
         "search find it for Asha?", ["A bigger model", "A contextual prefix: '[From POL-12 v7, Duplicate card "
                                      "and bill payments, §3 Timeline]'", "Removing the heading",
                                      "Higher temperature"], "b",
         "Contextual retrieval (concept 18). Prompt caching (LLM 10) makes writing 30,000 prefixes affordable."),
    ],
    3: [
        ("Cosine similarity of 0.95 between a question and a chunk means...",
         ["95% of the words match", "their vectors point in almost the same direction: similar meaning",
          "the chunk is 95% correct", "the chunk is 95% of the document"], "b",
         "Cosine compares direction, not length or exact words."),
        ("Why do vector databases use an index such as HNSW?",
         ["To store text", "To find near neighbours without comparing the question with every one of millions of "
          "vectors, accepting a small chance of missing one", "To make vectors exact", "For filtering"], "b",
         "Measure the trade-off: vectors compared vs recall against exact search."),
        ("ExampleBank already runs PostgreSQL. Why might pgvector beat a separate vector database?",
         ["It's always faster", "Vectors live next to the rows and their metadata: one system, one backup, filters in "
          "the same SQL query", "It has better embeddings", "It doesn't need an index"], "b",
         "Choose like a model (LLM 16): requirements first, then test at your scale."),
    ],
    4: [
        ("After 'I was charged twice…', Asha writes 'and will I be told?'. Why does search fail on it as typed?",
         ["It's too short to embed", "The subject (a duplicate bill payment) is in the conversation, not in the "
          "message, so search has nothing to match", "Search can't handle questions", "Because of filters"], "b",
         "Rewrite it with the history: 'Will I be told about a duplicate bill payment?'"),
        ("HyDE searches with...", ["the question's keywords", "a made-up answer, because answers look more like "
                                   "documents than questions do", "the user's history", "the top chunk"], "b",
         "The pretend answer may be wrong (LLM 14); it's only used to search, never shown."),
        ("When can HyDE hurt?", ["Never", "When the pretend answer goes off on the wrong topic, it pulls the wrong "
                                 "chunks", "When the question is long", "Only with BM25"], "b",
         "Measure it by kind of question; keep it only where it helps."),
    ],
    5: [
        ("'What is 1800 555 0199 for?' Which search is most likely to find it?",
         ["Vector search", "BM25 (exact rare words and numbers)", "Neither", "HyDE"], "b",
         "Embeddings blur codes and numbers; keyword search rewards rare exact tokens."),
        ("Hybrid search combines BM25 and vector rankings with reciprocal rank fusion. Why ranks, not scores?",
         ["Ranks are more accurate", "BM25 scores and cosine similarities are on different scales; ranks can be "
          "added fairly", "It's faster", "Scores aren't available"], "b", "1/(60 + rank) from each list, added up."),
        ("Search found POL-12 v6 (superseded) and the internal staff note. What fixes it?",
         ["A better reranker", "Metadata filtering: only active, customer-facing chunks are searched",
          "A bigger k", "Telling the model to ignore them"], "b",
         "Filtering decides what the model may read; the system prompt can't un-read it."),
    ],
    6: [
        ("Every sentence of an answer cites a chunk ID. Is it correct?",
         ["Yes, citations prove it", "Not necessarily: check that the cited chunk actually says it (numbers and words)",
          "Only if the model is big", "Only if k is 5"], "b",
         "A citation to the wrong chunk is a hallucination with a footnote (LLM 14, 15)."),
        ("When does agentic RAG help most?",
         ["Simple, one-fact questions", "Questions with several parts, or where the first search finds nothing "
          "useful", "When there are no documents", "When latency must be lowest"], "b",
         "Each extra search costs time and tokens: let it decide, but cap the steps."),
        ("'Which policies can lead to a refund?' Why can GraphRAG beat top-5 search here?",
         ["It uses a better model", "The answer is spread over many documents; a map of entities (Refund → POL-07, "
          "POL-12, POL-18, POL-33) collects them all", "It reads faster", "It doesn't need parsing"], "b",
         "Top-k search returns the k most similar chunks, which may all be from one document."),
    ],
    7: [
        ("Recall@5 = 80% means...", ["80% of answers are correct", "for 80% of test questions, a chunk with the "
                                     "answer was in the top 5", "80% of chunks are relevant", "the top chunk is "
                                     "right 80% of the time"], "b", "It measures search, not the answer."),
        ("Ranks of the right chunk for five questions: 2, 1, 4, not found, 3. MRR is about...",
         ["0.42", "0.6", "2.5", "0.8"], "a", "(1/2 + 1 + 1/4 + 0 + 1/3) / 5 ≈ 0.42."),
        ("Recall is high but answers to fee questions are still wrong. Where do you look first?",
         ["A bigger model", "Upstream: did parsing keep the fee table as rows? Bad chunks can still be 'found'",
          "The reranker", "Temperature"], "b", "Measure by kind of question; trace failures back along the chain."),
    ],
}


def _shuffled(quiz: dict) -> dict:
    """The same options in a fixed, mixed order, so the answer isn't always in the same place."""
    out = {}
    for lab, qs in quiz.items():
        out[lab] = []
        for i, (q, opts, ans, why) in enumerate(qs):
            right = opts[ord(ans) - 97]
            order = opts[:]
            random.Random(f"rag-{lab}-{i}").shuffle(order)
            out[lab].append((q, order, "abcd"[order.index(right)], why))
    return out


QUIZ = _shuffled(QUIZ)


def show(lab: int) -> None:
    print(f"Quick check · Lab {lab}: answer with letters, e.g. quiz.check({lab}, \"b a c\")\n")
    for i, (q, opts, _, _) in enumerate(QUIZ[lab], 1):
        print(f"{i}. {q}")
        for letter, o in zip("abcd", opts):
            print(f"   {letter}) {o}")
        print()


def answers(lab: int) -> str:
    return " ".join(a for _, _, a, _ in QUIZ[lab])


def check(lab: int, given: str) -> int:
    """Mark your answers ("b a c"). Prints each with an explanation; returns how many were right."""
    g = given.replace(",", " ").split()
    if not g:
        print(f"Type your answers first, e.g. quiz.check({lab}, \"b a c\")")
        return 0
    right = 0
    for i, (q, opts, ans, why) in enumerate(QUIZ[lab]):
        mine = g[i].lower() if i < len(g) else "-"
        ok = mine == ans
        right += ok
        print(f"{'✅' if ok else '❌'} {i + 1}. "
              f"{'right' if ok else f'you said {mine}; the answer is {ans}) {opts[ord(ans) - 97]}'}\n   {why}")
    print(f"\n{right}/{len(QUIZ[lab])}")
    return right


def markdown(with_answers: bool) -> str:
    out = ["# Quick checks: answers and explanations" if with_answers else "# Quick checks", ""]
    if not with_answers:
        out += ["Three questions per lab. Answers: [quiz_answers.md](quiz_answers.md).", ""]
    for lab, qs in QUIZ.items():
        out += [f"## Lab {lab}", ""]
        for i, (q, opts, ans, why) in enumerate(qs, 1):
            out.append(f"{i}. {q}")
            if with_answers:
                out += [f"   **{ans}) {opts[ord(ans) - 97]}**. {why}", ""]
            else:
                out += [f"   - {letter}) {o}" for letter, o in zip("abcd", opts)] + [""]
    return "\n".join(out)
