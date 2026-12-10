"""Lab 6 · Answer & cite: concepts 17 (citations), 18 (agentic RAG) and 19 (GraphRAG)."""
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
# What: Load tools to show formatted text and tables in the notebook. Why: results are easier to judge when laid out clearly.
from llmlab import grounding
# What: Load the LLM track's answer checks. Why: the same citation checks, now on RAG answers.
from raglab import answer, bridge, checks, measure, pipeline, store
# What: Load the course helpers: answering, the bridge, checks, measuring, the pipeline and the store. Why: they let you write and check cited answers without the plumbing.
MODEL = "haiku"   # What: Choose the model that writes answers. Why: start cheap; good chunks let a small model do well.
p = pipeline.Pipeline(pipeline.Config(**{**pipeline.TUNED.__dict__, "model": MODEL}))
# What: Build the tuned pipeline with that model. Why: the best settings from Labs 1-5.'''),
    md(f"""
## Part A · Answer with citations {concept_tag(17)}

The system prompt is the LLM track's grounding prompt (LLM 22), with ExampleBank's chunk IDs as sources:
"""),
    code('''print(answer.SYSTEM, "\\n")   # What: Print the answering instructions. Why: they require a citation on every claim.
out = p.ask(bridge.ASHA)   # What: Ask Asha's question. Why: follow it to a cited answer.
print("Model read:", ", ".join(c.label for c in out["context"]))
# What: Print the chunks the model read. Why: the only sources it may cite.
print("\\nAnswer:", out["answer"], f"\\n({out['provider']}, {out['input tokens']} tokens in)")
# What: Print the answer, who wrote it and the tokens used. Why: see the citations, and the cost.
display(pd.DataFrame(answer.citations(out["raw"], out["context"])))
# What: Show each citation and whether its chunk supports it. Why: a citation is only worth something if the chunk says it.'''),
    md("""
Each claim points at a chunk, and the table shows the sentence it came from: a customer or an agent can check it in
one click. Now the trap the LLM track taught: **a citation isn't proof**.

**✏️ Exercise 1.** Write `cited_ids(answer_text)`: the chunk IDs in square brackets, in order, without repeats.
(IDs are lowercase letters, digits and dashes, like `pol-12-v7-s3`.)
"""),
    code('''import re   # What: Load the tool for text patterns. Why: to find citations in square brackets.

def cited_ids(answer_text):
    # What: Define a function that lists the chunk ids cited in an answer. Why: the first step in checking citations.
    return list(dict.fromkeys(re.findall(r"\\[([a-z0-9-]+)\\]", answer_text)))
    # What: Find every [id], drop repeats, keep the order. Why: each source checked once.

cited_ids = checks.check_cited_ids(cited_ids)   # What: Check your function. Why: the checks below depend on it.''',
         '''import re   # What: Load the tool for text patterns. Why: to find citations in square brackets.

def cited_ids(answer_text):
    # What: Define a function that lists the chunk ids cited in an answer. Why: the first step in checking citations.
    raise NotImplementedError   # ✏️ re.findall(...) and drop repeats, keeping the order
    # What: Your turn: list the cited ids. Why: the first step in checking citations.

cited_ids = checks.check_cited_ids(cited_ids)   # What: Check your function. Why: the checks below depend on it.'''),
    code('''given = out["context"]   # What: The chunks the model was given. Why: the only allowed sources.
bad = ("Duplicate bill payments are reversed within 3 working days [pol-12-v7-s3]. "
       "Duplicate payments take 7 working days [pol-12-v6-s3].")
# What: A made-up answer: a wrong number with a real citation, and a citation to an old policy. Why: see whether the checks catch both.
print("Cited:", cited_ids(bad))   # What: Print the cited ids. Why: what the answer claims as sources.
display(pd.DataFrame(grounding.check_answer(bad, answer.docs_for(given))))
# What: Check each claim against its source. Why: a program can flag the mistakes.
print("After the guard:", answer.labelled(grounding.guard(bad, answer.docs_for(given)), given))
# What: Print what the guard lets through. Why: customers only see claims the sources back up.'''),
    md("""
The first claim cites the right chunk but the number is wrong; the second cites the superseded v6, which search
(with filters) never gave the model. Both are caught by checking the cited text, the guard from LLM Lab 6.

## Part B · Good search, good answers

The model can only be as right as what it reads. The same 40 questions, answered end to end by two pipelines. A
question counts as right when the answer contains the key fact.
"""),
    code('''careless = pipeline.Config(parser="naive", chunking="fixed", method="vector", filters=False, model=MODEL)
# What: Careless settings: naive parsing, fixed chunks, meaning-only search, no filters. Why: what a quick first build often looks like.
tuned = pipeline.Config(**{**pipeline.TUNED.__dict__, "model": MODEL})
# What: The tuned settings. Why: the result of Labs 1-5.
rows = []   # What: Start an empty list of results. Why: one row per pipeline.
for name, c in [("careless", careless), ("tuned", tuned)]:
    # What: Try both pipelines. Why: same questions, same model.
    pp = pipeline.Pipeline(c)   # What: Build it. Why: ready to answer.
    right = dont_know = forbidden = 0
    # What: Start the counts at zero. Why: right answers, "I don't know"s and forbidden reads.
    for it in measure.GOLDEN:   # What: Go through every test question. Why: the whole test set.
        o = pp.ask(it["question"], it["history"])   # What: Ask it, with any conversation. Why: as a customer would.
        right += it["answer"] is None or it["answer"].lower() in o["answer"].lower()
        # What: Count it right if the key fact is in the answer, or none was needed. Why: the fact that matters to the customer.
        dont_know += "don't know" in o["answer"].lower()
        # What: Count the "I don't know"s. Why: honest refusals are better than wrong answers.
        forbidden += any(c.doc in it["forbidden"] for c in o["context"])
        # What: Count reads of chunks the customer mustn't see. Why: an old or internal policy reaching the model is a risk.
    rows.append({"pipeline": name, "answers with the key fact": right, "said 'I don't know'": dont_know,
                 "read a forbidden chunk": forbidden, "of": len(measure.GOLDEN)})
    # What: Record the counts. Why: one row per pipeline.
display(pd.DataFrame(rows))
# What: Show the table. Why: the tuned pipeline should be right more often and never read forbidden chunks.'''),
    md(f"""
Without a key, the offline reader answers (it picks the best sentence; not a model). The difference between the
rows is search, not the model.

## Part C · Agentic RAG: let the model decide what to search {concept_tag(18)}

*"I paid PowerCo twice with my card: is that a dispute or a duplicate?"* has two parts, and the answer is spread
over POL-07 (disputes) and POL-12 (duplicates). An agent loops: **decide → search → read**, until its notes cover
the question. With a key, the model decides (structured output, LLM 20; thinking about retrieval, LLM 3); offline, a
simple policy does: one search per part, and a reworded second search when the first finds nothing good.
"""),
    code('''q = "I paid PowerCo twice with my card: is that a dispute or a duplicate?"
# What: A question that needs more than one search. Why: is it a dispute or a duplicate? The answer depends on both policies.
r = p.retriever   # What: Get the search engine. Why: the agent calls it as a tool.
for who in (None, MODEL):
    # What: Let the offline policy decide, then the model. Why: compare simple rules with a model's choices.
    run = answer.agent(q, r, model=who, where=store.CUSTOMER)
    # What: Run the agent: it decides what to search for, step by step. Why: some questions need several searches.
    print(f"===== decided by: {who or 'offline policy'}")   # What: Print who decided. Why: rules or model.
    display(pd.DataFrame([{k: v for k, v in s.items() if k != "part"} for s in run["steps"]]))
    # What: Show each step it took. Why: see what it searched for and why.
    final = answer.generate(q, run["chunks"], MODEL)
    # What: Write the answer from the chunks it gathered. Why: the same answering step as before.
    print("Answer:", final["readable"], "\\n")   # What: Print the answer. Why: check it uses both policies.'''),
    md("""
Each loop is another search, and with a model another call: more tokens and more waiting. Cap the steps
(`max_steps`), and use an agent for the questions that need it (several parts, or a first search that fails),
not for every *"what are your opening hours?"*.

## Part D · GraphRAG: follow the relationships 🏷️ Concept 19: GraphRAG

*"Which policies can lead to a refund?"* isn't answered by any one chunk: it's a list spread over the library.
Top-5 search returns the 5 most similar chunks, which may all come from one or two documents. A **graph** of
entities (Refund, Chargeback, Direct debit, Scam…) and the chunks that mention them answers it by following links.
"""),
    code('''chunks = p.chunks   # What: Get all the chunks. Why: to build a graph from them.
g = answer.Graph(chunks)
# What: Build a graph of what the chunks mention and how they connect. Why: some questions are about links between policies.
display(pd.DataFrame(g.edges(min_count=2)).head(12))
# What: Show the 12 strongest links. Why: see what the graph captured.
q = "Which policies can lead to a refund?"
# What: A question about connections across policies. Why: hard for top-5 search.
res = g.ask(q, store.CUSTOMER)
# What: Ask the graph, customer chunks only. Why: it follows links instead of matching words.
print("Entities in the question:", res["entities"])
# What: Print what it found in the question. Why: the starting points.
display(pd.DataFrame([{"document": d, "chunks": ", ".join(ls)} for d, ls in res["documents"].items()]))
# What: Show the documents and chunks it reached. Why: every relevant policy, not just five chunks.
hits, _ = p.search(q)   # What: Search the normal way for comparison. Why: see what plain search misses.
print("Top-5 search instead:", ", ".join(h.chunk.label for h in hits))
# What: Print the top 5. Why: compare with the graph's list.'''),
    code('''display(Markdown("```mermaid\\n" + g.mermaid("Refund") + "\\n```"))     # GitHub and Colab draw this
# What: Draw the graph around "Refund". Why: a picture makes the links easy to check.'''),
    md("""
Here entities are found by a list of patterns. A real GraphRAG has a model extract entities and relationships
from every chunk (structured output, LLM 20) and summarises groups of them; that costs a model call per chunk at
indexing time, like contextual retrieval (Lab 2). With a key, try the model on three chunks:
"""),
    code('''for c in chunks[:3]:   # What: Take the first three chunks. Why: compare two ways of finding what they mention.
    print(f"{c.label:16} rules: {answer.entities_in(c.text)}")
    # What: Print what simple rules find. Why: cheap, but they miss things.
    print(f"{'':16} model: {answer.extract_llm(c, MODEL)}")
    # What: Print what the model finds. Why: better, at the cost of a call per chunk.'''),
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
