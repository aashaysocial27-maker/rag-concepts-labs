"""Lab 4 · Rewrite the query: concepts 16 (query rewriting) and 17 (HyDE)."""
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
from raglab import bridge, checks, measure, pipeline, rewrite
from llmlab import models
MODEL = "haiku"
FOLLOW_UPS = [g for g in measure.GOLDEN if g["history"]]
p = pipeline.Pipeline(pipeline.Config(context=True))'''),
    md(f"""
## Part A · Follow-ups have no subject {concept_tag(16)}

Three test questions are follow-ups. Search them exactly as typed, then rewritten with the conversation.
"""),
    code('''def rank_of(item, query):
    hits, _ = p.search(query, k=20)
    return measure.first_hit(item, [h.chunk for h in hits])

rows = []
for it in FOLLOW_UPS:
    q2 = rewrite.rewrite_offline(it["question"], it["history"])
    rows.append({"earlier": it["history"][0], "typed": it["question"], "rank as typed": rank_of(it, it["question"]),
                 "rewritten": q2, "rank rewritten": rank_of(it, q2)})
display(pd.DataFrame(rows))'''),
    md("""
The subject (*a duplicate bill payment*, *a SWIFT transfer*, *a stolen card*) is in the conversation, which the
LLM track kept in the context window (LLM 4). Search doesn't see the conversation: the rewrite puts it back.

**✏️ Exercise 1.** Write your own `my_rewrite(question, history)`. `history` alternates customer, assistant; the
customer's earlier message is `history[-2]`. The check runs search on the three follow-ups with your rewrite.
"""),
    code('''def my_rewrite(question, history):
    if not history:
        return question
    subject = rewrite.topic(history)                   # e.g. "a duplicate bill payment"
    q = question.strip().rstrip("?")
    if q.lower().startswith("and "):
        q = q[4:]
    return f"{q} about {subject}?"

my_rewrite = checks.check_rewrite(my_rewrite)''',
         '''def my_rewrite(question, history):
    if not history:
        return question
    earlier = history[-2]                              # what the customer asked before
    raise NotImplementedError   # ✏️ return a question that names the subject from `earlier`

my_rewrite = checks.check_rewrite(my_rewrite)'''),
    md(f"""
## Part B · Let a model rewrite it {concept_tag(16)}

Rules cover the subjects we wrote down. A model (prompt engineering, LLM 6) handles any conversation. Without a key,
the offline rules stand in.
"""),
    code('''print(rewrite.REWRITE_SYSTEM, "\\n")
for it in FOLLOW_UPS + [measure.GOLDEN[0]]:
    q, who = rewrite.rewrite(it["question"], it["history"], model=MODEL)
    print(f"{it['question']!r:45} -> {q!r}   ({who})")'''),
    md("""
Every rewrite is one more model call before search: tokens (LLM 12) and time. Only rewrite when you must (here: a
message with a history), and use a small, fast model.
"""),
    code('''m = models.get(MODEL)
calls = 300_000 * 0.3          # suppose 30% of messages are follow-ups
cost = (200 * m.price_in + 25 * m.price_out) / 1e6 * calls * 30
print(f"Rewriting 30% of 300,000 messages a day on {m.label}: about ${cost:,.0f} a month, and one extra call's wait each time.")'''),
    md(f"""
## Part C · HyDE: search with a pretend answer {concept_tag(17)}

Questions and documents are written differently: *"how long will the refund take?"* vs *"duplicate bill payments
are reversed within 5 working days"*. HyDE asks a model to **write a pretend answer** with no documents, then
searches with that. It's the LLM track's hallucination (LLM 14), used on purpose: it sounds like a policy, so it
lands near policies. It's only used to search, never shown.
"""),
    code('''for q in [bridge.ASHA, "Do SMS alerts cost anything abroad?", "paisa do baar kat gaya bijli bill ka, kab wapas milega?"]:
    h, who = rewrite.hyde(q, model=MODEL)
    print(f"Q: {q}\\nPretend answer ({who}): {h}\\n")'''),
    md("""
The third guess goes off topic (bill due dates): a wrong guess pulls the wrong chunks. Measure it, by kind of
question:
"""),
    code('''base = pipeline.Config(context=True, rewrite="offline")
cfgs = {"rewrite": base, "rewrite + HyDE": pipeline.Config(context=True, rewrite="offline", hyde="offline")}
display(pd.DataFrame(pipeline.compare(cfgs)))
kinds = {n: {r["kind"]: r["recall@5"] for r in measure.by_kind(pipeline.Pipeline(c).evaluate())} for n, c in cfgs.items()}
display(pd.DataFrame(kinds).round(2))'''),
    md("""
Offline, HyDE's guesses come from the LLM track's ungrounded "memory": right topic for some questions, wrong for
others, so overall it doesn't pay here. Read the by-kind table: where does it help, where does it hurt? With a real
model the guesses are better; re-run this part with `hyde=MODEL` and a key, and keep HyDE only if it wins **on your
test set**.
"""),
    code('''if pipeline.has_key(MODEL):
    real = pipeline.Config(context=True, rewrite="offline", hyde=MODEL)
    display(pd.DataFrame(pipeline.compare({"rewrite + HyDE (real model)": real})))   # 40 short calls, a few cents
else:
    print(f"No key for {MODEL}: skipped.")'''),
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
