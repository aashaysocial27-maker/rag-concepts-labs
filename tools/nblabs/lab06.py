"""Lab 6 · Answer & cite: concepts 13 (citations), 12 (agentic RAG) and 20 (GraphRAG)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md, playground, quick_check

NAME = "06_answer_and_cite"

CELLS = [
    md(f"""
# Lab 6 · Answer & cite

{colab_badge(NAME)}

**Time:** about 60 minutes · **Level:** beginner to advanced · **Runs:** free; a Claude key makes answers real

Search found the chunks. Now the model answers from them, says exactly where each claim came from, and, for
harder questions, decides for itself what to search next.
"""),
    concept_header(6),
    md("## Setup"),
    code(SETUP),
    code('''from IPython.display import Markdown, display
from llmlab import grounding
from raglab import answer, bridge, checks, measure, pipeline, store
MODEL = "haiku"
p = pipeline.Pipeline(pipeline.Config(**{**pipeline.TUNED.__dict__, "model": MODEL}))'''),
    md(f"""
## Part A · Answer with citations {concept_tag(13)}

The system prompt is the LLM track's grounding prompt (LLM 15), with ExampleBank's chunk IDs as sources:
"""),
    code('''print(answer.SYSTEM, "\\n")
out = p.ask(bridge.ASHA)
print("Model read:", ", ".join(c.label for c in out["context"]))
print("\\nAnswer:", out["answer"], f"\\n({out['provider']}, {out['input tokens']} tokens in)")
display(pd.DataFrame(answer.citations(out["raw"], out["context"])))'''),
    md("""
Each claim points at a chunk, and the table shows the sentence it came from: a customer or an agent can check it in
one click. Now the trap the LLM track taught: **a citation isn't proof**.

**✏️ Exercise 1.** Write `cited_ids(answer_text)`: the chunk IDs in square brackets, in order, without repeats.
(IDs are lowercase letters, digits and dashes, like `pol-12-v7-s3`.)
"""),
    code('''import re

def cited_ids(answer_text):
    return list(dict.fromkeys(re.findall(r"\\[([a-z0-9-]+)\\]", answer_text)))

cited_ids = checks.check_cited_ids(cited_ids)''',
         '''import re

def cited_ids(answer_text):
    raise NotImplementedError   # ✏️ re.findall(...) and drop repeats, keeping the order

cited_ids = checks.check_cited_ids(cited_ids)'''),
    code('''given = out["context"]
bad = ("Duplicate bill payments are reversed within 3 working days [pol-12-v7-s3]. "
       "Duplicate payments take 7 working days [pol-12-v6-s3].")
print("Cited:", cited_ids(bad))
display(pd.DataFrame(grounding.check_answer(bad, answer.docs_for(given))))
print("After the guard:", answer.labelled(grounding.guard(bad, answer.docs_for(given)), given))'''),
    md("""
The first claim cites the right chunk but the number is wrong; the second cites the superseded v6, which search
(with filters) never gave the model. Both are caught by checking the cited text, the guard from LLM Lab 6.

## Part B · Good search, good answers

The model can only be as right as what it reads. The same 40 questions, answered end to end by two pipelines. A
question counts as right when the answer contains the key fact.
"""),
    code('''careless = pipeline.Config(parser="naive", chunking="fixed", method="vector", filters=False, model=MODEL)
tuned = pipeline.Config(**{**pipeline.TUNED.__dict__, "model": MODEL})
rows = []
for name, c in [("careless", careless), ("tuned", tuned)]:
    pp = pipeline.Pipeline(c)
    right = dont_know = forbidden = 0
    for it in measure.GOLDEN:
        o = pp.ask(it["question"], it["history"])
        right += it["answer"] is None or it["answer"].lower() in o["answer"].lower()
        dont_know += "don't know" in o["answer"].lower()
        forbidden += any(c.doc in it["forbidden"] for c in o["context"])
    rows.append({"pipeline": name, "answers with the key fact": right, "said 'I don't know'": dont_know,
                 "read a forbidden chunk": forbidden, "of": len(measure.GOLDEN)})
display(pd.DataFrame(rows))'''),
    md(f"""
Without a key, the offline reader answers (it picks the best sentence; not a model). The difference between the
rows is search, not the model.

## Part C · Agentic RAG: let the model decide what to search {concept_tag(12)}

*"I paid PowerCo twice with my card: is that a dispute or a duplicate?"* has two parts, and the answer is spread
over POL-07 (disputes) and POL-12 (duplicates). An agent loops: **decide → search → read**, until its notes cover
the question. With a key, the model decides (structured output, LLM 9; thinking about retrieval, LLM 19); offline, a
simple policy does: one search per part, and a reworded second search when the first finds nothing good.
"""),
    code('''q = "I paid PowerCo twice with my card: is that a dispute or a duplicate?"
r = p.retriever
for who in (None, MODEL):
    run = answer.agent(q, r, model=who, where=store.CUSTOMER)
    print(f"===== decided by: {who or 'offline policy'}")
    display(pd.DataFrame([{k: v for k, v in s.items() if k != "part"} for s in run["steps"]]))
    final = answer.generate(q, run["chunks"], MODEL)
    print("Answer:", final["readable"], "\\n")'''),
    md("""
Each loop is another search, and with a model another call: more tokens and more waiting. Cap the steps
(`max_steps`), and use an agent for the questions that need it (several parts, or a first search that fails),
not for every *"what are your opening hours?"*.

## Part D · GraphRAG: follow the relationships 🏷️ Concept 20: GraphRAG

*"Which policies can lead to a refund?"* isn't answered by any one chunk: it's a list spread over the library.
Top-5 search returns the 5 most similar chunks, which may all come from one or two documents. A **graph** of
entities (Refund, Chargeback, Direct debit, Scam…) and the chunks that mention them answers it by following links.
"""),
    code('''chunks = p.chunks
g = answer.Graph(chunks)
display(pd.DataFrame(g.edges(min_count=2)).head(12))
q = "Which policies can lead to a refund?"
res = g.ask(q, store.CUSTOMER)
print("Entities in the question:", res["entities"])
display(pd.DataFrame([{"document": d, "chunks": ", ".join(ls)} for d, ls in res["documents"].items()]))
hits, _ = p.search(q)
print("Top-5 search instead:", ", ".join(h.chunk.label for h in hits))'''),
    code('''display(Markdown("```mermaid\\n" + g.mermaid("Refund") + "\\n```"))     # GitHub and Colab draw this'''),
    md("""
Here entities are found by a list of patterns. A real GraphRAG has a model extract entities and relationships
from every chunk (structured output, LLM 9) and summarises groups of them; that costs a model call per chunk at
indexing time, like contextual retrieval (Lab 2). With a key, try the model on three chunks:
"""),
    code('''for c in chunks[:3]:
    print(f"{c.label:16} rules: {answer.entities_in(c.text)}")
    print(f"{'':16} model: {answer.extract_llm(c, MODEL)}")'''),
    *playground("💬 6 · Answer & cite", "Answer with any pipeline, run the agent, and ask the graph."),
    md("""
## Questions to take back
1. Will customers (or agents) see the citations? Can they open the source in one click?
2. What happens when the guard removes every claim: who does the customer talk to next?
3. Which of our questions need several searches, or a list across many documents? How many, and is the extra
   time acceptable?
"""),
    *quick_check(6),
]
