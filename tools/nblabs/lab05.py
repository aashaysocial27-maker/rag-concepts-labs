"""Lab 5 · Retrieve & rank: concepts 9 (BM25), 10 (hybrid search), 8 (metadata filtering) and 11 (reranking)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md, playground, quick_check

NAME = "05_retrieve_and_rank"

CELLS = [
    md(f"""
# Lab 5 · Retrieve & rank

{colab_badge(NAME)}

**Time:** about 60 minutes · **Level:** beginner to advanced · **Runs:** free; a Claude key makes the reranker real

Keywords and meaning together, only what's allowed, then a close read to put the best first: the **Ranking** chain.
"""),
    concept_header(5),
    md("## Setup"),
    code(SETUP),
    code('''# Load tools to show formatted text and tables in the notebook.
#   Why: results are easier to judge when laid out clearly.
from IPython.display import Markdown, display
# Load the course helpers: the bridge, checks, measuring, the pipeline, retrieval and the store.
#   Why: they let you compare search methods without the plumbing.
from raglab import bridge, checks, measure, pipeline, retrieve, store
# Choose the model for reranking.
#   Why: a cheap, fast one keeps the extra step affordable.
MODEL = "haiku"
# The settings so far: chunk context and query rewriting.
#   Why: the setup we improve on.
cfg = pipeline.Config(context=True, rewrite="offline")
# Get the pipeline's search engine.
#   Why: to try keyword, meaning and hybrid search directly.
r = pipeline.Pipeline(cfg).retriever'''),
    md(f"""
## Part A · BM25: rare words count most {concept_tag(9)}

BM25 scores a chunk for each query word it contains: more for **rare** words (inverse document frequency), with
diminishing returns for repeats, and a little less for long chunks. *"PowerCo"* and *"POL-07"* are rare and telling;
*"payment"* is everywhere.
"""),
    code('''# A question with an exact policy code.
#   Why: codes and numbers are where keyword search shines.
q = "I paid PowerCo twice, what does POL-07 say?"
# Print how rare each word is (IDF).
#   Why: rare words like "POL-07" count most in keyword search.
print("How rare is each word (IDF)?", r.bm25.rarity(q))
# Get the top 3 chunks by keyword search (BM25).
#   Why: see what it ranks first.
top = r.bm25.ranking(q)[:3]
# Go through them.
#   Why: read each result.
for c, s in top:
    # Print each chunk, its score and which words earned it.
    #   Why: keyword search is easy to explain.
    print(f"\\n{c.label} · score {s:.2f} · from: {r.bm25.explain(q, c.id)}")'''),
    md("""
Keyword search is exact: great for codes, numbers and names; useless when the customer uses other words. Compare
BM25 and vector search **by kind of question**:
"""),
    code('''# Start an empty table.
#   Why: one column per search method.
kinds = {}
# Try keyword (BM25) and meaning (vector) search.
#   Why: each finds different things.
for method in ("bm25", "vector"):
    # Run the test set with that method.
    #   Why: same questions, only the method differs.
    rep = pipeline.Pipeline(pipeline.Config(context=True, rewrite="offline", method=method)).evaluate()
    # Record search success by kind of question.
    #   Why: see which method suits which kind.
    kinds[method] = {k["kind"]: k["recall@5"] for k in measure.by_kind(rep)}
# Show it as a table.
#   Why: neither wins everywhere, which is why hybrid exists.
display(pd.DataFrame(kinds).round(2))'''),
    md(f"""
Each wins different kinds: BM25 the **codes**, vectors the **messy** (Hinglish, typos) and **paraphrase** ones.

## Part B · Hybrid search: both, fused {concept_tag(10)}

Run both searches and fuse the two rankings with **reciprocal rank fusion** (RRF): a chunk earns 1/(60 + rank) from
each list. Ranks, not scores, because BM25 scores and cosine similarities are on different scales. LLM Lab 6, Part E
did the same with keyword and meaning search.

**✏️ Exercise 1.** Write `rrf(rankings, k=60)`: `rankings` is a list of lists of chunk IDs, best first. Return
all IDs sorted by total points, highest first (ties: alphabetical).
"""),
    code('''# Define reciprocal rank fusion: merge several ranked lists into one.
#   Why: hybrid search combines keyword and meaning results this way.
def rrf(rankings, k=60):
    # Start with no points for any chunk.
    #   Why: points add up across lists.
    points = {}
    # Go through each ranked list.
    #   Why: every method gets a say.
    for ranking in rankings:
        # Go through each chunk in it, by rank.
        #   Why: higher ranks earn more.
        for rank, cid in enumerate(ranking):
            # Add 1 divided by (k + rank + 1) to its points.
            #   Why: top places count most, and k stops one list dominating.
            points[cid] = points.get(cid, 0) + 1 / (k + rank + 1)
    # Return the chunks sorted by points, highest first.
    #   Why: the merged ranking.
    return sorted(points, key=lambda c: (-points[c], c))

# Check your function.
#   Why: the table below depends on it.
rrf = checks.check_rrf(rrf)
# A question that's just a phone number.
#   Why: keyword search finds it; meaning search struggles.
q = "What is 1800 555 0199 for?"
# Get the top 10 from each method, customer chunks only.
#   Why: the two lists to merge.
lists = [[c.id for c, _ in r.ranking(q, m, store.CUSTOMER)][:10] for m in ("bm25", "vector")]
# Show the top 5 from each and from your merge.
#   Why: hybrid keeps the best of both.
display(pd.DataFrame({"BM25": pd.Series(lists[0][:5]), "vector": pd.Series(lists[1][:5]), "hybrid (your rrf)": pd.Series(rrf(lists)[:5])}))''',
         '''# Define reciprocal rank fusion: merge several ranked lists into one.
#   Why: hybrid search combines keyword and meaning results this way.
def rrf(rankings, k=60):
    # Your turn: merge the rankings with reciprocal rank fusion.
    #   Why: hybrid search combines keyword and meaning results this way.
    raise NotImplementedError   # ✏️ add 1/(k + rank + 1) per list (rank 0 = first); sort by points

# Check your function.
#   Why: the table below depends on it.
rrf = checks.check_rrf(rrf)
# A question that's just a phone number.
#   Why: keyword search finds it; meaning search struggles.
q = "What is 1800 555 0199 for?"
# Get the top 10 from each method, customer chunks only.
#   Why: the two lists to merge.
lists = [[c.id for c, _ in r.ranking(q, m, store.CUSTOMER)][:10] for m in ("bm25", "vector")]
# Show the top 5 from each and from your merge.
#   Why: hybrid keeps the best of both.
display(pd.DataFrame({"BM25": pd.Series(lists[0][:5]), "vector": pd.Series(lists[1][:5]), "hybrid (your rrf)": pd.Series(rrf(lists)[:5])}))'''),
    code('''# Run the test set with keyword, meaning and hybrid search, and show the results.
#   Why: choose the method from evidence.
display(pd.DataFrame(pipeline.compare({m: pipeline.Config(context=True, rewrite="offline", method=m)
                                       for m in ("bm25", "vector", "hybrid")})))'''),
    md("""
Hybrid is rarely the best on every kind; it's the safest **short-list**: what either search finds well, it finds.
Its order is often muddled, which Part D fixes.

## Part C · Metadata filtering: only what's allowed 🏷️ Concept 8: Metadata filtering

Vectors can't tell POL-12 v7 from the superseded v6, the draft v8 or the staff-only goodwill note (Lab 3). The
metadata collected in Lab 1 can. Filter **before** ranking: `status = active` and `audience = customer`.
"""),
    code('''# A question about a draft policy change.
#   Why: drafts and staff notes match it well, but customers mustn't see them.
q = "Is the reversal time for double bill payments going down to 3 days?"
# Search without and with the customer filter.
#   Why: see what the filter removes.
for name, where in [("no filter", None), ("filter", store.CUSTOMER)]:
    # Print which one this is.
    #   Why: keeps the two apart.
    print(f"--- {name}")
    # Show the top 5 chunks with status and audience.
    #   Why: without a filter, drafts and internal notes appear.
    display(pd.DataFrame(retrieve.table(r.search(q, "hybrid", 5, where=where), 70))[["#", "chunk", "status", "audience", "text"]])
# Run the test set without and with filters, and show the results.
#   Why: filters protect customers without costing right answers.
display(pd.DataFrame(pipeline.compare({"no filters": pipeline.Config(context=True, rewrite="offline", filters=False),
                                       "filters": pipeline.Config(context=True, rewrite="offline")})))'''),
    md("""
Without filters, the **draft** (3 days, not approved) comes up for exactly the customer who asked about it, and old
or internal text reaches the model on a quarter of the questions. A system prompt saying "ignore drafts" can't
un-read them; a filter means the model never sees them. It's LLM Lab 6's injection defence (ground only on trusted
sources), done in the search. Filters can also narrow by **product** when you know it (`{"product": "cards"}`).

## Part D · Reranking: read the short-list closely 🏷️ Concept 11: Reranking

Search compares two vectors made separately. A **reranker** reads the question and each short-listed chunk
**together** and scores how well the chunk answers it; it's slower, so it only sees the top 20. The offline one is a
"close read" rule (meaning, rare words, and whether the chunk has the kind of answer asked for: a time, a channel,
an amount). With a key, a model does it (like LLM Lab 1's AI grader judging answers).
"""),
    code('''# Asha's follow-up, already rewritten.
#   Why: a question with several close candidates.
q = rewrite_q = "Will I be told about a duplicate bill payment?"     # Asha's follow-up, rewritten (Lab 4)
# Get the top 6 with hybrid search.
#   Why: the order before reranking.
before = r.search(q, "hybrid", 6, where=store.CUSTOMER)
# Get the top 6 again, reordered by a reranker that reads each chunk closely.
#   Why: a closer read puts the best answer first.
after = r.search(q, "hybrid", 6, where=store.CUSTOMER, rerank="offline")
# Show both orders side by side.
#   Why: see what the reranker moved.
display(pd.DataFrame({"before (hybrid)": [h.chunk.label for h in before], "after the reranker": [h.chunk.label for h in after]}))'''),
    code('''# Settings with and without reranking.
#   Why: only reranking differs.
cfgs = {"hybrid": pipeline.Config(context=True, rewrite="offline"),
        "hybrid + rerank": pipeline.Config(context=True, rewrite="offline", rerank="offline")}
# Run the test set on both and show the results.
#   Why: measure whether reranking is worth its cost.
display(pd.DataFrame(pipeline.compare(cfgs)))'''),
    md("With a Claude key, the model reranks (one call per question; about 20 short chunks each):"),
    code('''# If there's a key for the model:
#   Why: real reranking needs a model call.
if pipeline.has_key(MODEL):
    # Rerank the top 20 with the model.
    #   Why: a model reads each chunk against the question.
    hits, who = retrieve.rerank_llm(q, r.search(q, "hybrid", 20, where=store.CUSTOMER), MODEL)
    # Print who reranked.
    #   Why: real model or demo.
    print("Reranked by", who)
    # Show the top 6.
    #   Why: compare with the offline reranker.
    display(pd.DataFrame(retrieve.table(hits[:6], 80)))
else:
    # Otherwise say the offline version stands in.
    #   Why: so the learner knows why.
    print(f"No key for {MODEL}: the offline close read above stands in.")'''),
    md("""
Asha's follow-up: POL-12 v7 §4 (the SMS) moves from 4th to **first**. On the test set the reranker lifts MRR (is the
best chunk **first**?) and, because it reads 20 candidates and keeps 5, recall too. Order matters when you send fewer
chunks to save tokens, and a real reranker costs one more call per question: measure both.
"""),
    *playground("🔎 4-5 · Rewrite, retrieve & rank", "Switch BM25 / vector / hybrid, filters and the reranker."),
    md("""
## Questions to take back
1. Which of our questions are about codes, product names or reference numbers? Does our search find them exactly?
2. What must a customer's assistant never read (drafts, old versions, staff notes, other customers' data)? Is
   that enforced by a filter, or only by a prompt?
3. Is the reranker's extra time and cost worth its gain on our test set?
"""),
    *quick_check(5),
]
