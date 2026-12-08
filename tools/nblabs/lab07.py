"""Lab 7 · Measure: concepts 14 (recall@k) and 21 (MRR and nDCG)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md, playground, quick_check

NAME = "07_measure"

CELLS = [
    md(f"""
# Lab 7 · Measure

{colab_badge(NAME)}

**Time:** about 45 minutes · **Level:** beginner to advanced · **Runs:** free, no key needed

Every lab so far ended with a table of recall and MRR. This lab explains them, how sure you can be of them, and how
to use them to find what to fix. It's the LLM track's test set (LLM Lab 1), pointed at search instead of answers.
"""),
    concept_header(7),
    md("## Setup"),
    code(SETUP),
    code('''from IPython.display import Markdown, display
# What: Load tools to show formatted text and tables in the notebook. Why: results are easier to judge when laid out clearly.
from raglab import checks, measure, pipeline
# What: Load the course helpers: checks, measuring and the pipeline. Why: they let you measure search quality without the plumbing.'''),
    md(f"""
## Part A · The test set {concept_tag(14)}

40 questions written the way customers write, each labelled with the text that answers it: a document and a key
phrase, graded **2** (contains the answer) or **1** (helps). Labels name text, not chunk IDs, so the same set
measures any parser and any chunking. Some questions also list **forbidden** documents (old, draft, internal).
"""),
    code('''g = pd.DataFrame(measure.GOLDEN)   # What: Make a table of the test set. Why: you can only improve what you measure.
display(g["kind"].value_counts().to_frame("questions"))
# What: Show how many questions of each kind there are. Why: a test set must cover the questions customers really ask.
display(g[["id", "kind", "question", "relevant", "forbidden"]].head(8))
# What: Show the first 8: question, the chunks that answer it, and the ones that mustn't be used. Why: the answer key for search.'''),
    md("""
**Recall@k**: the share of questions where a chunk with the answer is in the top k. It's about search, not the
answer: if the right chunk isn't in what the model reads, no model can use it.

**✏️ Exercise 1.** `first_hits` lists, for each question, the rank of the first chunk with the answer (`None` = not
found). Write `recall_at_k(first_hits, k)` and `mrr(first_hits)` (the average of 1/rank; not found counts 0).
"""),
    code('''def recall_at_k(first_hits, k):
    # What: Define recall@k: the share of questions whose right chunk is in the top k. Why: if it's not found, the answer can't be right.
    return sum(1 for r in first_hits if r is not None and r <= k) / len(first_hits)
    # What: Count ranks that exist and are k or better, divided by all questions. Why: a missing chunk counts as a miss.

def mrr(first_hits):
    # What: Define MRR: the average of 1 divided by the rank of the first right chunk. Why: rewards putting the right chunk near the top.
    return sum(1 / r for r in first_hits if r) / len(first_hits)
    # What: Add up 1/rank, 0 for misses, and divide by all questions. Why: one number for how high the right answer ranks.

recall_at_k = checks.check_recall_at_k(recall_at_k)
# What: Check your recall function. Why: the measurements below depend on it.
mrr = checks.check_mrr(mrr)   # What: Check your MRR function. Why: the measurements below depend on it.''',
         '''def recall_at_k(first_hits, k):
    # What: Define recall@k: the share of questions whose right chunk is in the top k. Why: if it's not found, the answer can't be right.
    raise NotImplementedError   # ✏️ share of ranks that are not None and <= k
    # What: Your turn: work out recall@k. Why: if it's not found, the answer can't be right.

def mrr(first_hits):
    # What: Define MRR: the average of 1 divided by the rank of the first right chunk. Why: rewards putting the right chunk near the top.
    raise NotImplementedError   # ✏️ average of 1/rank, 0 for None
    # What: Your turn: work out MRR. Why: rewards putting the right chunk near the top.

recall_at_k = checks.check_recall_at_k(recall_at_k)
# What: Check your recall function. Why: the measurements below depend on it.
mrr = checks.check_mrr(mrr)   # What: Check your MRR function. Why: the measurements below depend on it.'''),
    code('''ex = measure.mrr_example()   # What: Get the slides' worked MRR example. Why: to check your function against it.
print("The decks' example:", ex, "· your mrr():", round(mrr([2, 1, 4, None, 3]), 2))
# What: Print it next to your function's result. Why: they should match.
rep = pipeline.Pipeline(pipeline.TUNED).evaluate(k=10)
# What: Run the tuned pipeline on the test set, looking at the top 10. Why: the real measurement.
hits = [r["first hit"] for r in rep["rows"]]
# What: Take the rank of the first right chunk for each question. Why: what both measures use.
display(pd.DataFrame([{"k": k, "recall@k": round(recall_at_k(hits, k), 3)} for k in (1, 3, 5, 10)]))
# What: Show recall at 1, 3, 5 and 10. Why: how many chunks you need to send to catch the answer.
print("MRR:", round(mrr(hits), 3))   # What: Print the MRR. Why: one number for how high the answer ranks.'''),
    md(f"""
## Part B · Order matters: MRR and nDCG {concept_tag(21)}

Recall@5 is the same whether the answer is 1st or 5th. But the model reads the top first, and fewer chunks are
cheaper. **MRR** rewards the first right chunk being near the top. **nDCG** uses the grades (2 and 1) and every
position: a perfect order scores 1.
"""),
    code('''cfgs = {"LLM capstone (whole docs)": pipeline.LLM_CAPSTONE, "baseline": pipeline.BASELINE,
        "tuned": pipeline.TUNED, "tuned, k=3": pipeline.Config(**{**pipeline.TUNED.__dict__, "k": 3})}
# What: Four setups: the LLM capstone, a baseline, the tuned pipeline, and tuned with only 3 chunks. Why: measure each improvement against where we started.
display(pd.DataFrame(pipeline.compare(cfgs)))
# What: Run the test set on each and show the results. Why: choose the setup from evidence.'''),
    md("""
## Part C · How sure can you be? (LLM Lab 1, again)

40 questions is a small test. The **range** column is a 95% interval: with 40 questions, 90% recall means "probably
between 77% and 96%". Two settings a few points apart may not differ at all. Add questions (especially the kinds
that fail) before betting on a small gap.
"""),
    code('''from llmlab.evals import wilson
# What: Load the Wilson interval from the LLM track. Why: it gives the likely range of a score.
for n in (40, 100, 400):   # What: Try test sets of 40, 100 and 400 questions. Why: see how size changes certainty.
    lo, hi = wilson(round(0.9 * n), n)
    # What: Work out the range for a 90% score. Why: a score on a small test set is uncertain.
    print(f"90% of {n:3} questions: probably between {lo:.0%} and {hi:.0%}")
    # What: Print the range. Why: more questions give a tighter range, so differences can be trusted.'''),
    md("""
## Part D · Trace failures back along the chain

A score says *how much*; the kinds and the misses say *where*. Here's the careless pipeline: naive parsing, fixed
chunks, vector only, no filters.
"""),
    code('''careless = pipeline.Config(parser="naive", chunking="fixed", method="vector", filters=False)
# What: The careless settings. Why: a first build to diagnose.
rep = pipeline.Pipeline(careless).evaluate()   # What: Run the test set on them. Why: get the details.
display(pd.DataFrame(measure.by_kind(rep)).round(2))
# What: Show the scores by kind of question. Why: find which kinds fail.
display(pd.DataFrame(measure.misses(rep)).head(10))
# What: Show the first 10 misses. Why: read the failures to find their cause.'''),
    md("""
Read it as a detective:

| Symptom | Look at | Lab |
|---|---|---|
| **table** questions fail (fees, rates) | the parser: did the table survive as rows? | 1 |
| **outdated / draft / internal** chunks found | metadata and filters | 1, 5 |
| **follow-ups** fail | query rewriting | 4 |
| **codes** fail | keyword search in the hybrid | 5 |
| **messy / paraphrase** fail | embeddings, contextual prefixes | 2, 3 |
| found, but low in the list (low MRR) | the reranker | 5 |
| found, answer still wrong | the answer step and its citations | 6 |

**✏️ Try it.** Fix the careless pipeline one setting at a time (parser, then chunking, then method, then filters),
and watch which kinds recover at each step.
"""),
    code('''steps = {"careless": careless,
         "+ careful parser": pipeline.Config(chunking="fixed", method="vector", filters=False),
         "+ heading chunks + context": pipeline.Config(context=True, method="vector", filters=False),
         "+ hybrid": pipeline.Config(context=True, filters=False),
         "+ filters": pipeline.Config(context=True),
         "+ rewrite + rerank": pipeline.TUNED}
# What: Add one improvement at a time, from careless to tuned. Why: see what each step is worth.
display(pd.DataFrame(pipeline.compare(steps)))
# What: Run the test set on each and show the results. Why: put effort where it pays.'''),
    md("""
## Part E · Add your own question

The test set is a living document: every customer complaint about a wrong answer should become a question in it.
"""),
    code('''mine = {"id": "my-01", "kind": "plain", "question": "Can I get a paper copy of the reversal letter?",
        "history": None, "relevant": [["pol-12-v7", "Paper copy of the reversal letter | ₹50", 2]],
        "forbidden": ["pol-12-v6"], "answer": "₹50"}
# What: Write your own test question with its answer key. Why: a test set grows with every real customer question you find.
for name, c in [("baseline", pipeline.BASELINE), ("tuned", pipeline.TUNED)]:
    # What: Try it on the baseline and tuned pipelines. Why: see whether the pipeline handles it.
    r = pipeline.Pipeline(c).evaluate(items=[mine])["rows"][0]
    # What: Run the test on just this question. Why: quick and free.
    print(f"{name:9} first hit: {r['first hit']} · top 3: {r['top']}")
    # What: Print where the first right chunk ranked, and the top 3. Why: check it's found.'''),
    *playground("📏 7 · Measure", "Tick pipelines and compare them; read the misses."),
    md("""
## Questions to take back
1. Who writes and owns our search test set? How do real failures get into it?
2. What recall@k and MRR do we need before launch, and with how many questions behind that number?
3. Do we measure after every change to documents, chunking, the embedding model or the reranker?
"""),
    *quick_check(7),
]
