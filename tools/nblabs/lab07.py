"""Lab 7 · Measure: concepts 14 (hit rate, Recall@k, Precision@k) and 21 (MRR and nDCG), plus answer correctness."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md, playground, quick_check

NAME = "07_measure"

CELLS = [
    md(f"""
# Lab 7 · Measure

{colab_badge(NAME)}

**Time:** about 45 minutes · **Level:** beginner to advanced · **Runs:** free, no key needed

Every lab so far ended with a table of search scores. This lab explains them, how sure you can be of them, and how
to use them to find what to fix. Think of RAG as a librarian: **finding** the books is retrieval, **writing** the
answer is generation. You measure both, separately. It's the LLM track's test set (LLM Lab 1), pointed at search instead of answers.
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
**Hit rate@k**: the share of questions where at least one chunk with the answer is in the top k. Many tools call
this "recall@k", but it's a yes/no per question; true Recall@k comes in Part B. It's about search, not the answer:
if the right chunk isn't in what the model reads, no model can use it.

**✏️ Exercise 1.** `first_hits` lists, for each question, the rank of the first chunk with the answer (`None` = not
found). Write `hit_rate_at_k(first_hits, k)` and `mrr(first_hits)` (the average of 1/rank; not found counts 0).
"""),
    code('''def hit_rate_at_k(first_hits, k):
    # What: Define hit rate@k: the share of questions whose right chunk is in the top k. Why: if it's not found, the answer can't be right.
    return sum(1 for r in first_hits if r is not None and r <= k) / len(first_hits)
    # What: Count ranks that exist and are k or better, divided by all questions. Why: a missing chunk counts as a miss.

def mrr(first_hits):
    # What: Define MRR: the average of 1 divided by the rank of the first right chunk. Why: rewards putting the right chunk near the top.
    return sum(1 / r for r in first_hits if r) / len(first_hits)
    # What: Add up 1/rank, 0 for misses, and divide by all questions. Why: one number for how high the right answer ranks.

hit_rate_at_k = checks.check_hit_rate_at_k(hit_rate_at_k)
# What: Check your hit-rate function. Why: the measurements below depend on it.
mrr = checks.check_mrr(mrr)   # What: Check your MRR function. Why: the measurements below depend on it.''',
         '''def hit_rate_at_k(first_hits, k):
    # What: Define hit rate@k: the share of questions whose right chunk is in the top k. Why: if it's not found, the answer can't be right.
    raise NotImplementedError   # ✏️ share of ranks that are not None and <= k
    # What: Your turn: work out hit rate@k. Why: if it's not found, the answer can't be right.

def mrr(first_hits):
    # What: Define MRR: the average of 1 divided by the rank of the first right chunk. Why: rewards putting the right chunk near the top.
    raise NotImplementedError   # ✏️ average of 1/rank, 0 for None
    # What: Your turn: work out MRR. Why: rewards putting the right chunk near the top.

hit_rate_at_k = checks.check_hit_rate_at_k(hit_rate_at_k)
# What: Check your hit-rate function. Why: the measurements below depend on it.
mrr = checks.check_mrr(mrr)   # What: Check your MRR function. Why: the measurements below depend on it.'''),
    code('''ex = measure.mrr_example()   # What: Get the slides' worked MRR example. Why: to check your function against it.
print("The decks' example:", ex, "· your mrr():", round(mrr([2, 1, 4, None, 3]), 2))
# What: Print it next to your function's result. Why: they should match.
rep = pipeline.Pipeline(pipeline.TUNED).evaluate(k=10)
# What: Run the tuned pipeline on the test set, looking at the top 10. Why: the real measurement.
hits = [r["first hit"] for r in rep["rows"]]
# What: Take the rank of the first right chunk for each question. Why: what both measures use.
display(pd.DataFrame([{"k": k, "hit rate@k": round(hit_rate_at_k(hits, k), 3)} for k in (1, 3, 5, 10)]))
# What: Show hit rate at 1, 3, 5 and 10. Why: how many chunks you need to send to catch the answer.
print("MRR:", round(mrr(hits), 3))   # What: Print the MRR. Why: one number for how high the answer ranks.'''),
    md(f"""
## Part B · Found it, found all of it, or found mostly noise? {concept_tag(14)}

A question can need more than one passage (a fee and its exception; a rule and the form to use). Three scores:

| Score | Question it answers | Per question |
|---|---|---|
| **Hit rate@k** | Is at least one chunk with the answer in the top k? | yes / no |
| **Recall@k** | What share of *all* the relevant passages made the top k? | 0 to 1 |
| **Precision@k** | What share of the top k chunks are relevant at all? | 0 to 1 |

Worked example, a librarian with 3 relevant documents (grades 2, 1, 1). The top 5 is: a stale 2022 policy (0), the
2024 policy (2), branch hours (0), the dispute FAQ (1), loan rates (0). One relevant document never showed up.

**✏️ Exercise 2.** `grades` is the grade of each chunk in the top k (0 = not relevant). Write
`recall_at_k(grades, n_relevant)` and `precision_at_k(grades)`.
"""),
    code('''def recall_at_k(grades, n_relevant):
    # What: Define Recall@k: relevant chunks found in the top k, out of all the relevant passages. Why: missing evidence means a partial answer.
    return sum(g > 0 for g in grades) / n_relevant
    # What: Count grades above 0 and divide by how many relevant passages exist. Why: the ones never found still count against you.

def precision_at_k(grades):
    # What: Define Precision@k: the share of the top k that is relevant. Why: noise costs tokens and can mislead the model.
    return sum(g > 0 for g in grades) / len(grades)
    # What: Count grades above 0 and divide by k. Why: how much of what you send is worth reading.

recall_at_k = checks.check_recall_at_k_true(recall_at_k)   # What: Check your Recall@k. Why: the tables below use it.
precision_at_k = checks.check_precision_at_k(precision_at_k)
# What: Check your Precision@k. Why: the tables below use it.''',
         '''def recall_at_k(grades, n_relevant):
    # What: Define Recall@k: relevant chunks found in the top k, out of all the relevant passages. Why: missing evidence means a partial answer.
    raise NotImplementedError   # ✏️ count of grades > 0, divided by n_relevant
    # What: Your turn: work out Recall@k. Why: the ones never found still count against you.

def precision_at_k(grades):
    # What: Define Precision@k: the share of the top k that is relevant. Why: noise costs tokens and can mislead the model.
    raise NotImplementedError   # ✏️ count of grades > 0, divided by len(grades)
    # What: Your turn: work out Precision@k. Why: how much of what you send is worth reading.

recall_at_k = checks.check_recall_at_k_true(recall_at_k)   # What: Check your Recall@k. Why: the tables below use it.
precision_at_k = checks.check_precision_at_k(precision_at_k)
# What: Check your Precision@k. Why: the tables below use it.'''),
    code('''ex = measure.librarian_example()   # What: The librarian example, worked out by the course code. Why: check yours against it.
print("\\n".join(ex["top 5"]))   # What: Print the top 5 with their grades. Why: see what the librarian brought back.
print("yours: recall@5 =", round(recall_at_k([0, 2, 0, 1, 0], 3), 2), "· precision@5 =", round(precision_at_k([0, 2, 0, 1, 0]), 2))
# What: Your two functions on the example. Why: they should say 0.67 and 0.4.
display(pd.DataFrame([{k: v for k, v in ex.items() if k != "top 5"}]))
# What: Every score for the example: hit, recall, precision, reciprocal rank, nDCG. Why: one list, five different stories.
s5 = measure.summary(pipeline.Pipeline(pipeline.TUNED).evaluate())
# What: Score the tuned pipeline on the 40 questions. Why: the same three scores on real searches.
display(pd.DataFrame([{k: round(s5[k], 3) for k in ("hit rate@5", "recall@5", "precision@5", "MRR", "nDCG@5")}]))
# What: Show them side by side. Why: precision is low because most questions have one relevant passage and k=5.'''),
    md("""
**How to read them together.** Hit rate high, recall lower: the answer is there, but the supporting passages are
not (fine for simple facts, risky for "it depends" questions). Precision low: you're paying to send noise; try a
smaller k or a reranker. Precision is capped at (relevant passages ÷ k), so compare it between settings, not to 100%.
"""),
    md(f"""
## Part C · Order matters: MRR and nDCG {concept_tag(21)}

Hit rate@5 is the same whether the answer is 1st or 5th. But the model reads the top first, and fewer chunks are
cheaper. **MRR** rewards the first right chunk being near the top. **nDCG** uses the grades (2 and 1) and every
position: a perfect order scores 1.
"""),
    code('''cfgs = {"LLM capstone (whole docs)": pipeline.LLM_CAPSTONE, "baseline": pipeline.BASELINE,
        "tuned": pipeline.TUNED, "tuned, k=3": pipeline.Config(**{**pipeline.TUNED.__dict__, "k": 3})}
# What: Four setups: the LLM capstone, a baseline, the tuned pipeline, and tuned with only 3 chunks. Why: measure each improvement against where we started.
display(pd.DataFrame(pipeline.compare(cfgs)))
# What: Run the test set on each and show the results. Why: choose the setup from evidence.'''),
    md("""
## Part D · How sure can you be? (LLM Lab 1, again)

40 questions is a small test. The **range** column is a 95% interval: with 40 questions, a 90% hit rate means "probably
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
## Part E · Trace failures back along the chain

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
| found, answer still wrong | the answer step and its citations | 6 (and Part F below) |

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
## Part F · Finding vs writing: answer correctness and the 2×2

Search scores say nothing about the answer. Three answer checks, each catching something different:

- **Faithfulness** (Lab 6): does every claim match the chunk it cites?
- **Answer relevance**: does it answer the question asked?
- **Answer correctness**: does it state the reference fact from the test set?

An answer can be **faithful to a stale chunk and still be wrong**, so correctness needs its own check. Put search
and answer side by side and each question lands in one box of a 2×2 that says which half to fix.
"""),
    code('''p = pipeline.Pipeline(pipeline.TUNED)   # What: The tuned pipeline, answering offline (no key). Why: free and repeatable.
rows = []   # What: One row per question. Why: count each box of the 2x2.
for it in measure.GOLDEN:   # What: Go through the 40 test questions. Why: measure finding and writing on the same set.
    if it["answer"] is None:
        continue   # What: Skip questions with no reference answer. Why: correctness needs a reference.
    found = measure.hit_at(it, p.search_item(it), 5)   # What: Did search find the evidence in the top 5? Why: the retrieval half.
    ans = p.ask(it["question"], it["history"])["answer"]   # What: Get the answer. Why: the generation half.
    box, why = measure.diagnose(found, measure.answer_correct(it, ans))
    # What: Place the question in the 2x2. Why: it names what to fix.
    rows.append({"id": it["id"], "kind": it["kind"], "found": found, "correct": measure.answer_correct(it, ans), "box": box})
    # What: Keep the result. Why: count and read them below.
d = pd.DataFrame(rows)   # What: Make a table. Why: easy to count and filter.
display(d["box"].value_counts().to_frame("questions"))   # What: How many questions in each box. Why: where the work is.
display(pd.DataFrame([{"box": b, "what to do": w} for (_, _), (b, w) in measure.DIAGNOSIS.items()]))
# What: What each box means. Why: turn the count into an action.
display(d[d["box"] != "Working"].head(10))   # What: The questions that aren't working. Why: read them before fixing anything.'''),
    md("""
**✏️ Try it.** Run the same 2×2 on `pipeline.BASELINE`. Which box grows? A retrieval fix moves questions out of
"Fix retrieval first"; a prompt fix moves them out of "Fix generation". Fix the bigger box first.
"""),
    md("""
## Part G · Add your own question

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
2. What hit rate@k, Recall@k and MRR do we need before launch, and with how many questions behind that number?
3. Do we score the answers (correctness, faithfulness) separately from search, so we know which half to fix?
4. Do we measure after every change to documents, chunking, the embedding model or the reranker?
"""),
    *quick_check(7),
]
