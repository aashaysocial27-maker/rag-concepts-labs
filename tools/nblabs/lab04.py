"""Lab 4 · Rewrite the query: concepts 11 (query rewriting) and 12 (HyDE)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md, playground, quick_check

NAME = "04_rewrite_the_query"

CELLS = [
    md(f"""
# Lab 4 · Rewrite the query

{colab_badge(NAME)}

**Time:** about 40 minutes · **Level:** beginner to intermediate · **Runs:** free; a Claude key makes the rewrites
real (a few cents)

Customers don't write search queries. They write *"and will I be told?"*. Before searching, decide **what to search
for**.
"""),
    concept_header(4),
    md("## Setup"),
    code(SETUP),
    code('''from IPython.display import Markdown, display
# What: Load tools to show formatted text and tables in the notebook. Why: results are easier to judge when laid out clearly.
from raglab import bridge, checks, measure, pipeline, rewrite
# What: Load the course helpers: the bridge, checks, measuring, the pipeline and query rewriting. Why: they let you improve what search looks for without the plumbing.
from llmlab import models   # What: Load the model price list. Why: rewriting adds a model call, so we price it.
MODEL = "haiku"   # What: Choose the model that rewrites questions. Why: a cheap, fast one is enough for this small job.
FOLLOW_UPS = [g for g in measure.GOLDEN if g["history"]]
# What: Take the test questions that are follow-ups in a conversation. Why: these are the ones search gets wrong as typed.
p = pipeline.Pipeline(pipeline.Config(context=True))
# What: Build a pipeline with chunk context (Lab 2). Why: the setup we improve on.'''),
    md(f"""
## Part A · Follow-ups have no subject {concept_tag(11)}

Three test questions are follow-ups. Search them exactly as typed, then rewritten with the conversation.
"""),
    code('''def rank_of(item, query):
    # What: Define the rank of the first right chunk for a search query. Why: the measure of whether search found the answer.
    hits, _ = p.search(query, k=20)
    # What: Search for the top 20 chunks. Why: deep enough to see where the right one lands.
    return measure.first_hit(item, [h.chunk for h in hits])
    # What: Return the rank of the first right one. Why: rank 1 is best; missing means the answer can't be right.

rows = []   # What: Start an empty list of results. Why: one row per follow-up.
for it in FOLLOW_UPS:   # What: Go through each follow-up. Why: compare typed and rewritten queries.
    q2 = rewrite.rewrite_offline(it["question"], it["history"])
    # What: Rewrite it using the conversation, offline. Why: turns "and will I be told?" into a full question.
    rows.append({"earlier": it["history"][0], "typed": it["question"], "rank as typed": rank_of(it, it["question"]),
                 "rewritten": q2, "rank rewritten": rank_of(it, q2)})
    # What: Record the earlier message, the follow-up, the rewrite, and the rank of each. Why: see what rewriting does for search.
display(pd.DataFrame(rows))   # What: Show the table. Why: rewritten questions find the right chunk far more often.'''),
    md("""
The subject (*a duplicate bill payment*, *a SWIFT transfer*, *a stolen card*) is in the conversation, which the
LLM track kept in the context window (LLM 12). Search doesn't see the conversation: the rewrite puts it back.

**✏️ Exercise 1.** Write your own `my_rewrite(question, history)`. `history` alternates customer, assistant; the
customer's earlier message is `history[-2]`. The check runs search on the three follow-ups with your rewrite.
"""),
    code('''def my_rewrite(question, history):
    # What: Define your own rewrite: make a follow-up name its subject. Why: search needs the subject to find the right policy.
    if not history:
        # What: With no conversation, keep the question as it is. Why: a first question already names its subject.
        return question
    subject = rewrite.topic(history)                   # e.g. "a duplicate bill payment"
    # What: Find the subject from the conversation. Why: what the follow-up is really about.
    q = question.strip().rstrip("?")
    # What: Tidy the question and drop the question mark. Why: we'll add the subject before it.
    if q.lower().startswith("and "):   # What: Drop a leading "and ". Why: it reads oddly once the subject is added.
        q = q[4:]
    return f"{q} about {subject}?"
    # What: Return the question with the subject added. Why: a question search can find the answer to.

my_rewrite = checks.check_rewrite(my_rewrite)
# What: Check your function. Why: makes sure it works on the test follow-ups.''',
         '''def my_rewrite(question, history):
    # What: Define your own rewrite: make a follow-up name its subject. Why: search needs the subject to find the right policy.
    if not history:
        # What: With no conversation, keep the question as it is. Why: a first question already names its subject.
        return question
    earlier = history[-2]                              # what the customer asked before
    # What: Take what the customer asked before. Why: the subject is usually there.
    raise NotImplementedError   # ✏️ return a question that names the subject from `earlier`
    # What: Your turn: return a question that names the subject. Why: search needs the subject to find the right policy.

my_rewrite = checks.check_rewrite(my_rewrite)
# What: Check your function. Why: makes sure it works on the test follow-ups.'''),
    md(f"""
## Part B · Let a model rewrite it {concept_tag(11)}

Rules cover the subjects we wrote down. A model (prompt engineering, LLM 7) handles any conversation. Without a key,
the offline rules stand in.
"""),
    code('''print(rewrite.REWRITE_SYSTEM, "\\n")
# What: Print the instructions given to the rewriting model. Why: the exact prompt that does the job.
for it in FOLLOW_UPS + [measure.GOLDEN[0]]:
    # What: Rewrite each follow-up, and one first question. Why: a first question should come back unchanged.
    q, who = rewrite.rewrite(it["question"], it["history"], model=MODEL)
    # What: Ask the model to rewrite it. Why: a real model handles wording the offline rule can't.
    print(f"{it['question']!r:45} -> {q!r}   ({who})")
    # What: Print the question, the rewrite and who did it. Why: check the rewrites are faithful.'''),
    md("""
Every rewrite is one more model call before search: tokens (LLM 13) and time. Only rewrite when you must (here: a
message with a history), and use a small, fast model.
"""),
    code('''m = models.get(MODEL)   # What: Look up the model's prices. Why: rewriting costs a call per follow-up.
calls = 300_000 * 0.3          # suppose 30% of messages are follow-ups
# What: Assume 30% of 300,000 daily messages are follow-ups. Why: only follow-ups need rewriting.
cost = (200 * m.price_in + 25 * m.price_out) / 1e6 * calls * 30
# What: Work out the monthly cost of those calls. Why: the price of better search.
print(f"Rewriting 30% of 300,000 messages a day on {m.label}: about ${cost:,.0f} a month, and one extra call's wait each time.")
# What: Print the monthly cost and the extra wait. Why: weigh it against the right answers it buys.'''),
    md(f"""
## Part C · HyDE: search with a pretend answer {concept_tag(12)}

Questions and documents are written differently: *"how long will the refund take?"* vs *"duplicate bill payments
are reversed within 5 working days"*. HyDE asks a model to **write a pretend answer** with no documents, then
searches with that. It's the LLM track's hallucination (LLM 21), used on purpose: it sounds like a policy, so it
lands near policies. It's only used to search, never shown.
"""),
    code('''for q in [bridge.ASHA, "Do SMS alerts cost anything abroad?", "paisa do baar kat gaya bijli bill ka, kab wapas milega?"]:
    # What: Try three questions, one in Hinglish. Why: see HyDE on different kinds of question.
    h, who = rewrite.hyde(q, model=MODEL)
    # What: Have the model write a pretend answer (HyDE). Why: an answer looks more like the policy than a question does, so it searches better.
    print(f"Q: {q}\\nPretend answer ({who}): {h}\\n")
    # What: Print the question and the pretend answer. Why: it doesn't need to be right, only to sound like the policy.'''),
    md("""
The third guess goes off topic (bill due dates): a wrong guess pulls the wrong chunks. Measure it, by kind of
question:
"""),
    code('''base = pipeline.Config(context=True, rewrite="offline")   # What: Settings with offline rewriting. Why: the baseline.
cfgs = {"rewrite": base, "rewrite + HyDE": pipeline.Config(context=True, rewrite="offline", hyde="offline")}
# What: The same, and the same plus HyDE. Why: only HyDE differs.
display(pd.DataFrame(pipeline.compare(cfgs)))
# What: Run the test set on both and show the results. Why: measure whether HyDE helps overall.
kinds = {n: {r["kind"]: r["hit rate@5"] for r in measure.by_kind(pipeline.Pipeline(c).evaluate())} for n, c in cfgs.items()}
# What: Work out search success by kind of question for each. Why: HyDE helps some kinds and can hurt others.
display(pd.DataFrame(kinds).round(2))   # What: Show it as a table. Why: decide where it's worth using.'''),
    md("""
Offline, HyDE's guesses come from the LLM track's ungrounded "memory": right topic for some questions, wrong for
others, so overall it doesn't pay here. Read the by-kind table: where does it help, where does it hurt? With a real
model the guesses are better; re-run this part with `hyde=MODEL` and a key, and keep HyDE only if it wins **on your
test set**.
"""),
    code('''if pipeline.has_key(MODEL):   # What: If there's a key for the model: Why: real HyDE needs real model calls.
    real = pipeline.Config(context=True, rewrite="offline", hyde=MODEL)
    # What: Settings with HyDE from the real model. Why: compare with the offline version.
    display(pd.DataFrame(pipeline.compare({"rewrite + HyDE (real model)": real})))   # 40 short calls, a few cents
    # What: Run the test set and show the results. Why: 40 short calls, a few cents.
else:
    print(f"No key for {MODEL}: skipped.")   # What: Otherwise say it was skipped. Why: so the learner knows why.'''),
    *playground("🔎 4-5 · Rewrite, retrieve & rank",
                "Type a conversation, switch rewriting and HyDE on and off, and watch what's searched."),
    md("""
## Questions to take back
1. How many of our customers' messages are follow-ups? What do they refer to?
2. Is the extra call (cost, a fraction of a second) worth it for every message, or only for follow-ups?
3. Would HyDE's pretend answers ever be shown, logged or used for anything but search? (They must not be.)
"""),
    *quick_check(4),
]
