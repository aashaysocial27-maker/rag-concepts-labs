"""Capstone · Upgrade the LLM capstone's assistant to RAG, and write the one-page summary."""
from nbcommon import LLM_REPO, SETUP, code, colab_badge, md

NAME = "08_capstone"

CELLS = [
    md(f"""
# Capstone · Upgrade the assistant to RAG

{colab_badge(NAME)}

**Time:** about 90 minutes · **Level:** all · **Runs:** free offline; decide with real keys

In the [LLM capstone]({LLM_REPO}) you built PowerCo's assistant: search whole articles, ask the model, check its
citations. That design is the **baseline** here, moved to ExampleBank's library. Your job: **upgrade it to RAG**,
choosing a setting for each of the seven steps, prove it's better on the 40 test questions, price it at 300,000
questions a day, and write the one-page summary a manager needs to say yes.

> ### 🎯 Concepts used
> All seven steps: **1** collect & parse (1, 2) · **2** chunk (3, 19, 18) · **3** embed & index (4, 5, 15, 6, 7) ·
> **4** rewrite (16, 17) · **5** retrieve & rank (9, 10, 8, 11) · **6** answer & cite (13, 12, 20) · **7** measure
> (14, 21). And from the LLM track: model choice (LLM 16), token pricing (12), grounding (15), the test set.

| Step | You do | Time |
|---|---|---|
| 1 | Measure the LLM capstone's design on ExampleBank | 10 min |
| 2 | Write down your pipeline | 10 min |
| 3 | Measure it; fix the weakest kind of question | 30 min |
| 4 | Answer end to end: Asha, her follow-up, and all 40 | 15 min |
| 5 | Cost, latency and capacity at 300,000 questions a day | 10 min |
| 6 | The one-page summary | 15 min |
"""),
    md("## Setup"),
    code(SETUP),
    code('''from IPython.display import Markdown, display
# What: Load tools to show formatted text and tables in the notebook. Why: the decision is made from side-by-side numbers.
from raglab import answer, bridge, capstone, embed, measure, pipeline
# What: Load the course helpers: answering, the bridge, the capstone, embeddings, measuring and the pipeline. Why: the capstone puts every earlier lab together into one decision.'''),
    md("""
## Step 1 · The baseline: the LLM capstone's design

Whole documents, keyword search, the top 3, no metadata filters: what the LLM capstone did with PowerCo's articles.
"""),
    code('''MODEL = "haiku"   # What: Choose the model that writes answers. Why: start cheap; good chunks let a small model do well.
baseline_cfg = pipeline.Config(**{**pipeline.LLM_CAPSTONE.__dict__, "model": MODEL})
# What: The LLM capstone's design with that model. Why: the starting point to beat.
base = capstone.evaluate(baseline_cfg)
# What: Measure it: search, safety, right answers, tokens and cost. Why: every number a decision needs.
display(pd.DataFrame([{k: base[k] for k in ("label", "recall", "mrr", "forbidden_read", "answers_right", "tokens_in", "cost_per_answer")}]))
# What: Show the results. Why: the baseline in one row.'''),
    md("""
## Step 2 · Your pipeline

**✏️ Exercise 1.** Choose a setting for each step. Every later cell reads `CONFIG`, so change one and run everything
again. The options are in the comments; Labs 1-7 measured each.
"""),
    code('''CONFIG = pipeline.Config(
    parser="careful",            # naive | careful                                          Lab 1
    chunking="heading",          # whole document | fixed | sentence | heading | parent-child   Lab 2
    context=True,                # contextual prefix                                        Lab 2
    embedding=embed.TOY,         # toy meaning | embeddings: OpenAI | embeddings: Gemini     Lab 3
    index="flat",                # flat | hnsw                                              Lab 3
    method="hybrid",             # bm25 | vector | hybrid                                   Lab 5
    filters=True,                # active, customer-facing only                             Lab 5
    rewrite="offline",           # None | "offline" | a model key, e.g. "haiku"             Lab 4
    hyde=None,                   # None | "offline" | a model key                           Lab 4
    rerank="offline",            # None | "offline" | a model key                           Lab 5
    k=5,                         # chunks the model reads                                   Lab 7
    model=MODEL)                 # who answers                                              LLM Lab 1
# What: Your pipeline settings, one per lab; each line says which lab it comes from. Why: every choice is written down, so the decision can be reviewed.
PER_DAY = 300_000   # What: Answers expected per day. Why: turns cost per answer into a monthly bill.
PEAK_PER_SECOND = 10.5
# What: Requests per second at the busiest time. Why: decides how many answers must run at once.''',
         '''CONFIG = pipeline.Config(
    parser="naive",              # ✏️ naive | careful                                        Lab 1
    chunking="fixed",            # ✏️ whole document | fixed | sentence | heading | parent-child  Lab 2
    context=False,               # ✏️ contextual prefix                                      Lab 2
    embedding=embed.TOY,         # toy meaning | embeddings: OpenAI | embeddings: Gemini     Lab 3
    index="flat",                # flat | hnsw                                              Lab 3
    method="vector",             # ✏️ bm25 | vector | hybrid                                 Lab 5
    filters=False,               # ✏️ active, customer-facing only                           Lab 5
    rewrite=None,                # ✏️ None | "offline" | a model key, e.g. "haiku"           Lab 4
    hyde=None,                   # None | "offline" | a model key                           Lab 4
    rerank=None,                 # ✏️ None | "offline" | a model key                         Lab 5
    k=5,                         # chunks the model reads                                   Lab 7
    model=MODEL)                 # who answers                                              LLM Lab 1
# What: Your pipeline settings, one per lab; change the lines marked ✏️. Why: every choice is written down, so the decision can be reviewed.
PER_DAY = 300_000   # What: Answers expected per day. Why: turns cost per answer into a monthly bill.
PEAK_PER_SECOND = 10.5
# What: Requests per second at the busiest time. Why: decides how many answers must run at once.'''),
    md("""
## Step 3 · Measure it, and fix the weakest kind

Search only first (fast): hit rate@k with its range, Recall@k, Precision@k, MRR, nDCG, and where it fails.
"""),
    code('''display(pd.DataFrame(pipeline.compare({"LLM capstone": baseline_cfg, "yours": CONFIG})))
# What: Run the test set on the LLM capstone and on yours, and show both. Why: show how much better yours is.
rep = pipeline.Pipeline(CONFIG).evaluate()
# What: Run the test set on yours, keeping the details. Why: to see where it still fails.
display(pd.DataFrame(measure.by_kind(rep)).round(2))
# What: Show the scores by kind of question. Why: find weak spots before customers do.
miss = measure.misses(rep)   # What: List the misses. Why: the questions it still gets wrong.
display(pd.DataFrame(miss)) if miss else print("No misses in the top", rep["k"], "- look at MRR by kind instead.")
# What: Show them, or say there are none. Why: with no misses, look at how high the answers rank instead.'''),
    md("""
Use Lab 7's detective table: find the weakest kind, change **one** setting in Step 2, and re-run. Keep a change
only if it helps without hurting another kind. Two settings a few points apart on 40 questions may be noise (look
at the range).

## Step 4 · Answer end to end

Asha, then her follow-up, through your pipeline:
"""),
    code('''p = pipeline.Pipeline(CONFIG)   # What: Build your pipeline. Why: to try a real conversation.
history = []   # What: Start with no conversation. Why: Asha's first message.
for msg in (bridge.ASHA, bridge.ASHA_FOLLOW_UP):
    # What: Send Asha's question, then her follow-up. Why: the conversation from Lab 0.
    o = p.ask(msg, history or None)   # What: Ask it with the conversation so far. Why: as a real chat would.
    print(f"Asha: {msg}\\n  searched for: {o['query']}\\n  read: {', '.join(c.label for c in o['context'])}")
    # What: Print the message, what was searched for and what was read. Why: follow each step.
    print(f"  HelpDesk: {o['answer']}\\n  after the guard: {o['guarded']}\\n")
    # What: Print the answer and what the guard lets through. Why: what the customer would see.
    history += [msg, o["raw"]]   # What: Add both to the conversation. Why: so the follow-up has its context.'''),
    md("Now all 40, with the citation checks (with a key, about 40 short calls: a few cents on Haiku):"),
    code('''yours = capstone.evaluate(CONFIG, PER_DAY, PEAK_PER_SECOND)
# What: Measure your pipeline in full, at your volume and peak. Why: quality, safety, speed and cost together.
display(pd.DataFrame([{k: s[k] for k in ("label", "recall", "mrr", "forbidden_read", "answers_right", "claims_supported")}
                      for s in (base, yours)]))
# What: Show quality and safety for both designs. Why: the case for the change.'''),
    md("""
## Step 5 · Cost, latency and capacity

300,000 questions a day, a peak of 10.5 a second (the Advanced deck's numbers). Tokens decide the cost (LLM 12);
each model call before the answer (rewrite, HyDE, rerank) adds cost **and** waiting. The latency figures are
assumptions to replace with your own measurements.
"""),
    code('''display(pd.DataFrame([{"step": k, "seconds": v} for k, v in yours["latency"].items()]))
# What: Show the seconds each step takes. Why: find what makes customers wait.
print(f"About {yours['seconds']:.1f} s an answer; at {PEAK_PER_SECOND}/s that's ~{yours['concurrent_at_peak']:.0f} requests in flight.")
# What: Print the time per answer and the requests running at peak. Why: sizes the servers.
display(pd.DataFrame([{"design": n, "tokens in": s["tokens_in"], "cost per answer": f"${s['cost_per_answer']:.5f}",
                       "a month": f"${s['monthly']:,.0f}"} for n, s in (("LLM capstone", base), ("yours", yours))]))
# What: Show tokens, cost per answer and monthly cost for both designs. Why: the number finance will ask for.
print("At ExampleBank's real document sizes (Lab 0):")
# What: Say the next table uses real document sizes. Why: the course documents are short.
display(pd.DataFrame(bridge.cost_table(MODEL, PER_DAY)))
# What: Show the costs at real sizes. Why: the saving grows with real documents.'''),
    md("""
## Step 6 · The one-page summary

**✏️ Exercise 2.** Write your recommendation in one or two sentences: which pipeline, which model, and the one
number that would change your mind.
"""),
    code('''RECOMMENDATION = ("Launch the RAG pipeline above on Haiku: it finds the right chunk more often than the LLM "
                  "capstone's design, never lets old or internal text reach the model, and reads a fraction of the "
                  "tokens. We'd revisit if recall on follow-ups fell below 90% with real embeddings.")
# What: Your recommendation, with reasons and when to revisit it. Why: the capstone ends in a decision someone can act on.
display(Markdown(capstone.summary(yours, base, RECOMMENDATION)))
# What: Show the one-page summary. Why: one page a manager can read and sign off.''',
         '''RECOMMENDATION = ""          # ✏️ your recommendation
# What: Your recommendation, with reasons and when to revisit it. Why: the capstone ends in a decision someone can act on.
display(Markdown(capstone.summary(yours, base, RECOMMENDATION)))
# What: Show the one-page summary. Why: one page a manager can read and sign off.'''),
    md("""
**Before you present it**
- Re-run with keys (and real embeddings, if you can): the offline reader and toy embeddings show directions, not
  real quality.
- Ask the room: *which number on this page would change the decision if it were 10 points worse?*

You've finished both tracks: what a model does with the text it's given (LLM), and how to give it the right text
(RAG).
"""),
]
