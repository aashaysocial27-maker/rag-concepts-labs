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
    code('''from IPython.display import Markdown, display
from raglab import bridge, checks, measure, pipeline, retrieve, store
MODEL = "haiku"
cfg = pipeline.Config(context=True, rewrite="offline")
r = pipeline.Pipeline(cfg).retriever'''),
    md(f"""
## Part A · BM25: rare words count most {concept_tag(9)}

BM25 scores a chunk for each query word it contains: more for **rare** words (inverse document frequency), with
diminishing returns for repeats, and a little less for long chunks. *"PowerCo"* and *"POL-07"* are rare and telling;
*"payment"* is everywhere.
"""),
    code('''q = "I paid PowerCo twice, what does POL-07 say?"
print("How rare is each word (IDF)?", r.bm25.rarity(q))
top = r.bm25.ranking(q)[:3]
for c, s in top:
    print(f"\\n{c.label} · score {s:.2f} · from: {r.bm25.explain(q, c.id)}")'''),
    md("""
Keyword search is exact: great for codes, numbers and names; useless when the customer uses other words. Compare
BM25 and vector search **by kind of question**:
"""),
    code('''kinds = {}
for method in ("bm25", "vector"):
    rep = pipeline.Pipeline(pipeline.Config(context=True, rewrite="offline", method=method)).evaluate()
    kinds[method] = {k["kind"]: k["recall@5"] for k in measure.by_kind(rep)}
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
    code('''def rrf(rankings, k=60):
    points = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            points[cid] = points.get(cid, 0) + 1 / (k + rank + 1)
    return sorted(points, key=lambda c: (-points[c], c))

rrf = checks.check_rrf(rrf)
q = "What is 1800 555 0199 for?"
lists = [[c.id for c, _ in r.ranking(q, m, store.CUSTOMER)][:10] for m in ("bm25", "vector")]
display(pd.DataFrame({"BM25": pd.Series(lists[0][:5]), "vector": pd.Series(lists[1][:5]), "hybrid (your rrf)": pd.Series(rrf(lists)[:5])}))''',
         '''def rrf(rankings, k=60):
    raise NotImplementedError   # ✏️ add 1/(k + rank + 1) per list (rank 0 = first); sort by points

rrf = checks.check_rrf(rrf)
q = "What is 1800 555 0199 for?"
lists = [[c.id for c, _ in r.ranking(q, m, store.CUSTOMER)][:10] for m in ("bm25", "vector")]
display(pd.DataFrame({"BM25": pd.Series(lists[0][:5]), "vector": pd.Series(lists[1][:5]), "hybrid (your rrf)": pd.Series(rrf(lists)[:5])}))'''),
    code('''display(pd.DataFrame(pipeline.compare({m: pipeline.Config(context=True, rewrite="offline", method=m)
                                       for m in ("bm25", "vector", "hybrid")})))'''),
    md("""
Hybrid is rarely the best on every kind; it's the safest **short-list**: what either search finds well, it finds.
Its order is often muddled, which Part D fixes.

## Part C · Metadata filtering: only what's allowed 🏷️ Concept 8: Metadata filtering

Vectors can't tell POL-12 v7 from the superseded v6, the draft v8 or the staff-only goodwill note (Lab 3). The
metadata collected in Lab 1 can. Filter **before** ranking: `status = active` and `audience = customer`.
"""),
    code('''q = "Is the reversal time for double bill payments going down to 3 days?"
for name, where in [("no filter", None), ("filter", store.CUSTOMER)]:
    print(f"--- {name}")
    display(pd.DataFrame(retrieve.table(r.search(q, "hybrid", 5, where=where), 70))[["#", "chunk", "status", "audience", "text"]])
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
    code('''q = rewrite_q = "Will I be told about a duplicate bill payment?"     # Asha's follow-up, rewritten (Lab 4)
before = r.search(q, "hybrid", 6, where=store.CUSTOMER)
after = r.search(q, "hybrid", 6, where=store.CUSTOMER, rerank="offline")
display(pd.DataFrame({"before (hybrid)": [h.chunk.label for h in before], "after the reranker": [h.chunk.label for h in after]}))'''),
    code('''cfgs = {"hybrid": pipeline.Config(context=True, rewrite="offline"),
        "hybrid + rerank": pipeline.Config(context=True, rewrite="offline", rerank="offline")}
display(pd.DataFrame(pipeline.compare(cfgs)))'''),
    md("With a Claude key, the model reranks (one call per question; about 20 short chunks each):"),
    code('''if pipeline.has_key(MODEL):
    hits, who = retrieve.rerank_llm(q, r.search(q, "hybrid", 20, where=store.CUSTOMER), MODEL)
    print("Reranked by", who)
    display(pd.DataFrame(retrieve.table(hits[:6], 80)))
else:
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
