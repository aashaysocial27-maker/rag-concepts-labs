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
from raglab import answer, bridge, checks, concepts, measure, pipeline
MODEL = "haiku"          # any model from the LLM track: "haiku", "sonnet", "opus", "gpt", "gemini", ...'''),
    md("""
## Part A · Ask the model with no documents 🏷️ LLM 14: Hallucinations

This is the LLM track's starting point: a model on its own. It has never seen ExampleBank's policy.
"""),
    code('''from llmlab.providers import Request, run
r = run(MODEL, Request(system="You are ExampleBank's HelpDesk assistant. Be brief.", user=bridge.ASHA))
print(r.text)
print(f"\\n({r.provider}) Our policy says 5 working days. Fluent, confident and not our policy: LLM concept 14.")'''),
    md("""
## Part B · Put the whole library in the prompt 🏷️ LLM 4: Context window · LLM 12: Token pricing

The LLM track grounded answers by sending the documents. Why not send all of them? The course library is 21 short
excerpts; ExampleBank's real one is 2,400 documents, about **30,000 chunks**.
"""),
    code('''print(f"Course library: {bridge.library_tokens():,} tokens. Real library: about {bridge.scaled_library_tokens():,} tokens.")
display(pd.DataFrame(bridge.cost_table(MODEL)))'''),
    md("""
Even when a library fits the window, every question pays for all of it, and the model has to pick the current,
customer-facing policy out of old versions, drafts and staff notes.

**✏️ Exercise 1 (LLM 12).** Write `monthly(input_tokens, output_tokens, model, per_day)`: the cost of a month (30
days) of answers. Prices are on `models.get(model).price_in` and `.price_out`, in dollars per **million** tokens.
"""),
    code('''from llmlab import models

def monthly(input_tokens, output_tokens, model, per_day):
    m = models.get(model)
    return (input_tokens * m.price_in + output_tokens * m.price_out) / 1e6 * per_day * 30

monthly = checks.check_monthly(monthly)
print(f"RAG on {MODEL}, 905 tokens in, 120 out, 300,000 a day: ${monthly(905, 120, MODEL, 300_000):,.0f} a month")''',
         '''from llmlab import models

def monthly(input_tokens, output_tokens, model, per_day):
    m = models.get(model)
    raise NotImplementedError   # ✏️ dollars for a month: tokens × price per million, × answers a day × 30

monthly = checks.check_monthly(monthly)
print(f"RAG on {MODEL}, 905 tokens in, 120 out, 300,000 a day: ${monthly(905, 120, MODEL, 300_000):,.0f} a month")'''),
    md("""
## Part C · The LLM capstone's way 🏷️ LLM 15: Grounding · LLM Lab 6: search

The LLM capstone searched whole articles by keyword and sent the top 3. Here it is on ExampleBank, next to the other
ways. Look at **sources**: what did each way let the model read?
"""),
    code('''rows = bridge.four_ways(bridge.ASHA, MODEL)
display(pd.DataFrame(rows)[["way", "answer", "sources", "input tokens", "by"]])'''),
    md("""
Whole documents work on short excerpts, but at real size each is ~2,000 tokens, and nothing stops POL-12 **v6**
(7 days, superseded) from being one of the three. RAG sends a few small, current, customer-facing chunks instead.

## Part D · RAG: the seven steps on Asha's question

One function runs the whole pipeline. Each setting is a concept you'll study in Labs 1-7.
"""),
    code('''cfg = pipeline.TUNED
print(cfg.label())
p = pipeline.Pipeline(cfg)
out = p.ask(bridge.ASHA)
print("Step 4 · searched for:", out["query"])
display(pd.DataFrame([{"rank": i + 1, "chunk": h.chunk.label, "text": h.chunk.text[:110]} for i, h in enumerate(out["hits"])]))
print("Step 6 · answer:", out["answer"])
display(pd.DataFrame(answer.citations(out["raw"], out["context"])))'''),
    md("""
Now the follow-up. Search sees only *"and will I be told?"*: no bill, no duplicate, no payment. **Query rewriting**
(concept 16) uses the conversation, which the LLM track met as the context window holding the history (LLM 4).
"""),
    code('''history = [bridge.ASHA, out["answer"]]
for name, c in [("no rewrite", pipeline.Config(context=True)), ("rewrite", pipeline.TUNED)]:
    o = pipeline.Pipeline(c).ask(bridge.ASHA_FOLLOW_UP, history)
    print(f"{name:10} searched for: {o['query']!r}\\n           answer: {o['answer']}\\n")'''),
    md("""
## Part E · The bridge map

Every RAG concept builds on something from the LLM track. Keep this map open: each lab starts with its rows.
"""),
    code('''display(HTML(concepts.map_html()))
display(Markdown(concepts.bridge_table()))'''),
    md("""
**How the two tracks fit together**

| The LLM track asked… | RAG asks… |
|---|---|
| Which model, which prompt? (LLM Labs 1-2) | Which documents, cut how? (Labs 1-2) |
| How many tokens, what cost? (LLM Lab 3) | How few tokens can carry the answer? (Labs 2, 5) |
| Is the answer grounded in the sources? (LLM Lab 6) | Did search find the right source, near the top? (Labs 5, 7) |
| A test set of answers (LLM Lab 1) | A test set of searches: recall@k, MRR, nDCG (Lab 7) |
"""),
    *playground("🌉 From LLM to RAG", "Type any question and compare the four ways side by side."),
    *quick_check(0),
    md("**Next:** Lab 1 · Collect & parse (`notebooks/01_collect_and_parse.ipynb`): what the assistant can read, "
       "and whether it's clean."),
]
