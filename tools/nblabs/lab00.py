"""Lab 0 · From LLM to RAG: setup, and the bridge from the LLM track."""
from nbcommon import LLM_REPO, SETUP, code, colab_badge, md, playground, quick_check

NAME = "00_from_llm_to_rag"

CELLS = [
    md(f"""
# Lab 0 · From LLM to RAG

{colab_badge(NAME)}

**Time:** about 40 minutes · **Level:** all · **Runs:** free with no key; real answers with a Claude key

In the [LLM Concepts track]({LLM_REPO}) you built **PowerCo's** support assistant: a model, a prompt, 13 short
help articles, a grounding check. This course builds **ExampleBank's HelpDesk** assistant, with 2,400 documents.

**The story.** Asha's electricity bill is from **PowerCo**. She paid it twice from her **ExampleBank** account, so
this time she asks her bank:

> *"I was charged twice for my electricity bill. How long will the refund take?"*
> … and then: *"and will I be told?"*

The right answer is in **POL-12 v7 §3** (5 working days) and **§4** (an SMS). The library also holds look-alikes:
**POL-12 v6** (7 days, superseded), a **draft v8** (3 days), **POL-07** (card chargebacks, 45 days), an internal
staff note, and 2,400 other documents. This lab shows why the LLM track's tools aren't enough, and maps each RAG
concept onto the LLM concept it builds on.

| Part | What | LLM concepts it reuses |
|---|---|---|
| A | Ask the model with no documents | 14 Hallucinations |
| B | Put the whole library in the prompt | 4 Context window, 12 Token pricing |
| C | Do what the LLM capstone did: a few whole documents | 15 Grounding, LLM Lab 6 search |
| D | RAG: the seven steps on Asha's question | all of the above |
| E | The bridge map: 21 RAG concepts ← LLM concepts | |
"""),
    md("## Setup\n\nAdd keys in Colab's 🔑 **Secrets** (`ANTHROPIC_API_KEY`; optional `OPENAI_API_KEY` or "
       "`GEMINI_API_KEY` for real embeddings) and switch on *Notebook access*. No key? Every cell still runs: the "
       "**offline reader** (it picks the best-matching sentence; not a model) and **toy embeddings** stand in."),
    code(SETUP),
    code('''from IPython.display import HTML, Markdown, display
# What: Load tools to show tables, web content and formatted text in the notebook. Why: results are easier to judge when laid out clearly.
from raglab import answer, bridge, checks, concepts, measure, pipeline
# What: Load the course helpers: answering, the LLM-to-RAG bridge, checks, concepts, measuring and the pipeline. Why: they let you build a document-answering assistant without the plumbing.
MODEL = "haiku"          # any model from the LLM track: "haiku", "sonnet", "opus", "gpt", "gemini", ...
# What: Choose the model that will write answers. Why: start with a cheap, fast one; RAG often lets a small model do well.'''),
    md("""
## Part A · Ask the model with no documents 🏷️ LLM 21: Hallucinations

This is the LLM track's starting point: a model on its own. It has never seen ExampleBank's policy.
"""),
    code('''from llmlab.providers import Request, run
# What: Load the tools that call a model. Why: the same calls used in the LLM track.
r = run(MODEL, Request(system="You are ExampleBank's HelpDesk assistant. Be brief.", user=bridge.ASHA))
# What: Ask Asha's question with no documents. Why: shows what a model says when it has to guess the bank's policy.
print(r.text)   # What: Print the answer. Why: read how confident it sounds.
print(f"\\n({r.provider}) Our policy says 5 working days. Fluent, confident and not our policy: LLM concept 21.")
# What: Print who answered and what the policy really says. Why: a fluent wrong answer is the problem RAG solves.'''),
    md("""
## Part B · Put the whole library in the prompt 🏷️ LLM 12: Context window · LLM 13: Token pricing

The LLM track grounded answers by sending the documents. Why not send all of them? The course library is 21 short
excerpts; ExampleBank's real one is 2,400 documents, about **30,000 chunks**.
"""),
    code('''print(f"Course library: {bridge.library_tokens():,} tokens. Real library: about {bridge.scaled_library_tokens():,} tokens.")
# What: Print the size in tokens of the course library and of a real one. Why: the real library is far too big to send with every question.
display(pd.DataFrame(bridge.cost_table(MODEL)))
# What: Show what sending the whole library would cost per question and per month. Why: every question pays for every document, which is unaffordable at scale.'''),
    md("""
Even when a library fits the window, every question pays for all of it, and the model has to pick the current,
customer-facing policy out of old versions, drafts and staff notes.

**✏️ Exercise 1 (LLM 13).** Write `monthly(input_tokens, output_tokens, model, per_day)`: the cost of a month (30
days) of answers. Prices are on `models.get(model).price_in` and `.price_out`, in dollars per **million** tokens.
"""),
    code('''from llmlab import models   # What: Load the model price list. Why: cost is tokens times price.

def monthly(input_tokens, output_tokens, model, per_day):
    # What: Define the monthly cost of an assistant. Why: the number a manager needs before saying yes.
    m = models.get(model)   # What: Look up the model's prices. Why: input and output tokens are priced differently.
    return (input_tokens * m.price_in + output_tokens * m.price_out) / 1e6 * per_day * 30
    # What: Tokens times price per million, times answers a day, times 30 days. Why: turns one call's cost into the monthly bill.

monthly = checks.check_monthly(monthly)   # What: Check your function. Why: the estimate below depends on it.
print(f"RAG on {MODEL}, 905 tokens in, 120 out, 300,000 a day: ${monthly(905, 120, MODEL, 300_000):,.0f} a month")
# What: Print the monthly cost of RAG at 300,000 answers a day. Why: sending a few small chunks keeps the bill affordable.''',
         '''from llmlab import models   # What: Load the model price list. Why: cost is tokens times price.

def monthly(input_tokens, output_tokens, model, per_day):
    # What: Define the monthly cost of an assistant. Why: the number a manager needs before saying yes.
    m = models.get(model)   # What: Look up the model's prices. Why: input and output tokens are priced differently.
    raise NotImplementedError   # ✏️ dollars for a month: tokens × price per million, × answers a day × 30
    # What: Your turn: work out the monthly cost. Why: the number a manager needs before saying yes.

monthly = checks.check_monthly(monthly)   # What: Check your function. Why: the estimate below depends on it.
print(f"RAG on {MODEL}, 905 tokens in, 120 out, 300,000 a day: ${monthly(905, 120, MODEL, 300_000):,.0f} a month")
# What: Print the monthly cost of RAG at 300,000 answers a day. Why: sending a few small chunks keeps the bill affordable.'''),
    md("""
## Part C · The LLM capstone's way 🏷️ LLM 22: Grounding · LLM Lab 6: search

The LLM capstone searched whole articles by keyword and sent the top 3. Here it is on ExampleBank, next to the other
ways. Look at **sources**: what did each way let the model read?
"""),
    code('''rows = bridge.four_ways(bridge.ASHA, MODEL)
# What: Answer Asha's question four ways: no documents, the whole library, the top 3 documents, and RAG. Why: compare what each lets the model read.
display(pd.DataFrame(rows)[["way", "answer", "sources", "input tokens", "by"]])
# What: Show each answer, its sources, its input tokens and who answered. Why: the right answer at the lowest cost wins.'''),
    md("""
Whole documents work on short excerpts, but at real size each is ~2,000 tokens, and nothing stops POL-12 **v6**
(7 days, superseded) from being one of the three. RAG sends a few small, current, customer-facing chunks instead.

## Part D · RAG: the seven steps on Asha's question

One function runs the whole pipeline. Each setting is a concept you'll study in Labs 1-7.
"""),
    code('''cfg = pipeline.TUNED   # What: Take the tuned RAG settings. Why: the setup the course builds towards.
print(cfg.label())   # What: Print the settings. Why: know exactly what is being tested.
p = pipeline.Pipeline(cfg)   # What: Build the pipeline with them. Why: all seven steps in one object.
out = p.ask(bridge.ASHA)   # What: Ask Asha's question. Why: follow it through each step.
print("Step 4 · searched for:", out["query"])   # What: Print what the search looked for. Why: step 4, the search query.
display(pd.DataFrame([{"rank": i + 1, "chunk": h.chunk.label, "text": h.chunk.text[:110]} for i, h in enumerate(out["hits"])]))
# What: Show the chunks found, ranked. Why: step 5; the model can only use what's found.
print("Step 6 · answer:", out["answer"])   # What: Print the answer. Why: step 6, the written answer.
display(pd.DataFrame(answer.citations(out["raw"], out["context"])))
# What: Show each citation and whether its source supports it. Why: a citation must point to a chunk that says it.'''),
    md("""
Now the follow-up. Search sees only *"and will I be told?"*: no bill, no duplicate, no payment. **Query rewriting**
(concept 11) uses the conversation, which the LLM track met as the context window holding the history (LLM 12).
"""),
    code('''history = [bridge.ASHA, out["answer"]]
# What: The conversation so far: Asha's question and the answer. Why: a follow-up only makes sense with it.
for name, c in [("no rewrite", pipeline.Config(context=True)), ("rewrite", pipeline.TUNED)]:
    # What: Try the follow-up without and with query rewriting. Why: see what search does with "and will I be told?".
    o = pipeline.Pipeline(c).ask(bridge.ASHA_FOLLOW_UP, history)
    # What: Ask the follow-up with the history. Why: same question, different settings.
    print(f"{name:10} searched for: {o['query']!r}\\n           answer: {o['answer']}\\n")
    # What: Print what was searched for and the answer. Why: rewriting turns a vague follow-up into a searchable question.'''),
    md("""
## Part E · The bridge map

Every RAG concept builds on something from the LLM track. Keep this map open: each lab starts with its rows.
"""),
    code('''display(HTML(concepts.map_html()))
# What: Show the map linking each RAG concept to the LLM track. Why: build on what learners already know.
display(Markdown(concepts.bridge_table()))
# What: Show the same links as a table. Why: easy to scan and refer back to.'''),
    md("""
**How the two tracks fit together**

| The LLM track asked… | RAG asks… |
|---|---|
| Which model, which prompt? (LLM Labs 1-2) | Which documents, cut how? (Labs 1-2) |
| How many tokens, what cost? (LLM Lab 3) | How few tokens can carry the answer? (Labs 2, 5) |
| Is the answer grounded in the sources? (LLM Lab 6) | Did search find the right source, near the top? (Labs 5, 7) |
| A test set of answers (LLM Lab 1) | A test set of searches: hit rate, Recall@k, Precision@k, MRR, nDCG (Lab 7) |
"""),
    *playground("🌉 From LLM to RAG", "Type any question and compare the four ways side by side."),
    *quick_check(0),
    md("**Next:** Lab 1 · Collect & parse (`notebooks/01_collect_and_parse.ipynb`): what the assistant can read, "
       "and whether it's clean."),
]
