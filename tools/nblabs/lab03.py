"""Lab 3 · Embed & index: concepts 4, 5, 15, 6 and 7."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md, playground, quick_check

NAME = "03_embed_and_index"

CELLS = [
    md(f"""
# Lab 3 · Embed & index

{colab_badge(NAME)}

**Time:** about 50 minutes · **Level:** beginner to advanced · **Runs:** free; an OpenAI or Gemini key adds real
embeddings

Keyword search needs the customer's words to be in the document. Asha wrote *"charged twice"*; the policy says
*"duplicate payment"*. Embeddings turn meaning into numbers, so close meanings land close together.
"""),
    concept_header(3),
    md("## Setup"),
    code(SETUP),
    code('''import numpy as np   # What: Load numpy for maths on lists of numbers. Why: embeddings are lists of numbers.
from IPython.display import Markdown, display
# What: Load tools to show formatted text and tables in the notebook. Why: results are easier to judge when laid out clearly.
from raglab import bridge, checks, embed, index, pipeline, store
# What: Load the course helpers: the bridge, checks, embeddings, indexes, the pipeline and the vector store. Why: they let you search by meaning without building a database first.
EMBEDDING = embed.TOY            # or "embeddings: OpenAI" / "embeddings: Gemini" with a key
# What: Choose the embedding model: the free toy one, or a paid one with a key. Why: the toy model runs anywhere; real ones understand meaning far better.
print("Embedding models you can use now:", embed.available())
# What: Print the embedding models available now. Why: know which ones you can compare.'''),
    md(f"""
## Part A · Text in, numbers out {concept_tag(4)}

The offline **toy meaning** model is not a trained model: each dimension is a *meaning group* (refund, reversal and
*wapas* share one), plus hashed word and letter features. Real models learn hundreds of such directions from data.
"""),
    code('''texts = {"Asha": bridge.ASHA,
         "Hinglish": "paisa do baar kat gaya bijli bill ka, kab wapas milega?",
         "POL-12 §3": "Duplicate bill payments are reversed within 5 working days of your report.",
         "Branch hours": "Branches are open Monday to Friday 9:30am to 4:30pm."}
# What: Four short texts: Asha's question, a Hinglish one, the right policy line, and an unrelated one. Why: see whether meaning, not wording, brings them together.
V = embed.embed(list(texts.values()), EMBEDDING)
# What: Turn each text into a vector (an embedding). Why: search compares these numbers, not the words.
print("Each text is now a vector of", V.shape[1], "numbers. The first 8 of Asha's:", np.round(V[0][:8], 2))
# What: Print the vector length and the first 8 numbers of Asha's. Why: shows what an embedding actually is.
if EMBEDDING == embed.TOY:
    # What: With the toy model, explain what each vector stands for. Why: real embeddings can't be read; the toy's can.
    for name, t in texts.items():
        print(f"{name:13} means:", embed.explain(t))
        # What: Print each text's meaning according to the toy model. Why: see why similar texts get similar vectors.'''),
    md(f"""
## Part B · How close are two meanings? {concept_tag(5)}

**Cosine similarity**: the angle between two vectors. 1 = same direction, 0 = unrelated. It's the same dot product
attention uses to decide which tokens matter (LLM 3).

**✏️ Exercise 1.** Write `cosine(a, b)`: the dot product divided by the product of the two lengths.
"""),
    code('''def cosine(a, b):
    # What: Define cosine similarity: how alike two vectors point. Why: it's how meaning-based search ranks chunks.
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    # What: Make sure both are numpy arrays of decimals. Why: so the maths works on any list.
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    # What: Dot product divided by the two lengths. Why: gives 1 for the same meaning, 0 for unrelated, whatever the text length.

cosine = checks.check_cosine(cosine)   # What: Check your function. Why: the table below depends on it.
names = list(texts)   # What: Take the text names. Why: to label the table.
display(pd.DataFrame([[round(cosine(V[i], V[j]), 2) for j in range(len(V))] for i in range(len(V))],
                     index=names, columns=names))
# What: Show every pair's similarity as a table. Why: the right policy line should score highest against Asha's question.''',
         '''def cosine(a, b):
    # What: Define cosine similarity: how alike two vectors point. Why: it's how meaning-based search ranks chunks.
    raise NotImplementedError   # ✏️ a·b / (|a| × |b|)
    # What: Your turn: work out the cosine similarity. Why: it's how meaning-based search ranks chunks.

cosine = checks.check_cosine(cosine)   # What: Check your function. Why: the table below depends on it.
names = list(texts)   # What: Take the text names. Why: to label the table.
display(pd.DataFrame([[round(cosine(V[i], V[j]), 2) for j in range(len(V))] for i in range(len(V))],
                     index=names, columns=names))
# What: Show every pair's similarity as a table. Why: the right policy line should score highest against Asha's question.'''),
    md("""
Now the look-alikes. Which chunks are closest to Asha's question?
"""),
    code('''chunks, _ = pipeline.chunks_for(pipeline.Config())
# What: Get the chunks from the standard settings. Why: the pieces search will choose from.
pick = ["pol-12-v7-s3", "pol-12-v6-s3", "pol-12-v8-s3", "pol-07-v3-s2", "faq-33-v1-s2", "int-05-v1-s1", "faq-50-v2-s1"]
# What: Pick seven: the current policy, old and draft versions, and others. Why: a realistic mix of right and wrong candidates.
cand = [c for c in chunks if c.id in pick]   # What: Keep just those chunks. Why: a small set to look at closely.
q = embed.embed([bridge.ASHA], EMBEDDING)[0]   # What: Embed Asha's question. Why: to compare it with each chunk.
CV = embed.embed([c.text for c in cand], EMBEDDING)
# What: Embed the chunks. Why: same model, so the numbers are comparable.
display(pd.DataFrame([{"chunk": c.label, "status": c.meta["status"], "audience": c.meta["audience"],
                       "cosine": round(cosine(q, v), 3), "text": c.text[:90]} for c, v in zip(cand, CV)]
                     ).sort_values("cosine", ascending=False))
# What: Show each chunk's status, audience, similarity and text, best first. Why: old and staff-only versions score just as high; similarity alone can't tell them apart.'''),
    md("""
The superseded **v6** and the **draft v8** score as high as v7 (here even higher), and an FAQ about a different
question beats it too: they *mean* nearly the same thing, with a different number. Embeddings can't tell which version is current. That's metadata's job (filters, Lab 5).

One more weakness: codes. To the toy model, *"What does POL-07 say?"* and *"What does POL-12 say?"* are the same
vector (it ignores codes and numbers; real models often blur them). Keyword search (BM25, Lab 5) is the fix.
"""),
    code('''a, b = embed.embed(["What does POL-07 say?", "What does POL-12 say?"], EMBEDDING)
# What: Embed two questions that differ only in the policy number. Why: a test embeddings often fail.
print("cosine:", round(cosine(a, b), 3))
# What: Print how similar they look. Why: nearly identical scores show why exact codes need keyword search too.'''),
    md(f"""
## Part C · Fast search without checking every vector: HNSW {concept_tag(15)}

Brute force compares the question with every vector: fine for 100 chunks, slow for 30,000 at 10 questions a
second. **HNSW** builds layers of links: a few long-distance "motorway" links on top, every vector on the bottom
layer. A search walks greedily down. `ef` is how wide it looks at the bottom: higher is slower and more exact.
This one is written in plain Python to be read, not to be fast (building takes a few seconds).
"""),
    code('''display(pd.DataFrame(index.compare(3000, efs=(10, 20, 40, 80))))
# What: Compare exact search with an HNSW index at several settings, on 3,000 vectors. Why: indexes trade a little accuracy for a lot of speed.
h = index.HNSW(index.random_unit(3000))   # What: Build an HNSW index. Why: to look inside it.
print("Vectors on each layer, bottom first:", h.layers())
# What: Print how many vectors sit on each layer. Why: a few on top for big jumps, all on the bottom for the final search.'''),
    md("""
At `ef=10` it compares about 6% of the vectors and still finds about 90% of the true 10 nearest; at `ef=80`, about
23% and 98%. It's like
quantization in the LLM track (LLM 25): a little less exact for a lot faster. Test that the right chunk is still found.

## Part D · A vector database, with filters 🏷️ Concept 6: Vector databases

A vector database stores each chunk's vector next to its text and **metadata**, and searches both. Filter
*before* the vector search (pre-filter) and you get k allowed chunks. Filter *after* (post-filter) and the old
versions may have taken the top places, leaving you fewer.
"""),
    code('''db = store.VectorStore(chunks, EMBEDDING)
# What: Put the chunks in a vector store. Why: a store searches vectors and filters by details like status.
for mode in ("pre", "post"):
    # What: Try filtering before and after the search. Why: the order changes how many results you get.
    found = db.search(bridge.ASHA, k=5, where=store.CUSTOMER, filter_mode=mode)
    # What: Search for Asha's question, keeping only current, customer-facing chunks. Why: customers must never be quoted an old or internal policy.
    print(f"{mode}-filter: {len(found)} chunks:", ", ".join(c.label for c, _ in found))
    # What: Print how many chunks each way returns, and which. Why: filtering after can leave fewer than you asked for.
print("no filter:", ", ".join(f"{c.label} ({c.meta['status']}, {c.meta['audience']})" for c, _ in db.search(bridge.ASHA, k=5)))
# What: Print what an unfiltered search returns, with status and audience. Why: see the old and internal chunks a filter keeps out.'''),
    md(f"""
## Part E · pgvector: vector search inside PostgreSQL {concept_tag(7)}

ExampleBank already runs PostgreSQL. With the **pgvector** extension, vectors live in a column next to the rows
they describe; one SQL query filters by metadata and orders by distance, and an HNSW index makes it fast. Like
running an open model yourself (LLM 21): your data stays in your own database.
"""),
    code('''print(store.PGVECTOR_SQL)
# What: Print the SQL for the same search in Postgres with pgvector. Why: many teams use the database they already have.'''),
    md("Here's the same query on SQLite (built into Python), with a `cosine_distance` function standing in for "
       "pgvector's `<=>`:"),
    code('''conn = store.to_sqlite(db)
# What: Copy the store into a SQLite database. Why: a real database you can run here with no setup.
print(store.SQLITE_SQL, "\\n")   # What: Print the SQL query. Why: see the search as a database query.
for row in store.sql_search(conn, db, bridge.ASHA, k=5):
    # What: Run the search through SQLite. Why: same results, in a database.
    print(f"{row[2]:.3f}  {row[0]:18} {row[1][:80]}")
    # What: Print the score, chunk id and text of each result. Why: check it matches the store above.'''),
    md("Have a PostgreSQL with pgvector (for example a free Supabase or Neon database)? Put its URL in "
       "`DATABASE_URL` (Colab Secrets) and run this cell. Otherwise it's skipped."),
    code('''import os   # What: Load the tool for settings. Why: to read the database address.
url = os.environ.get("DATABASE_URL")
# What: Look for a Postgres address. Why: only run against a real database if you have one.
if url:   # What: If there is one, run the search on Postgres. Why: the real thing, if you have it.
    for row in store.postgres_search(url, db, bridge.ASHA):
        print(row)   # What: Print each result. Why: compare with SQLite.
else:
    print("No DATABASE_URL: skipped. The SQLite version above runs the same query.")
    # What: Otherwise say it was skipped. Why: so the learner knows the SQLite version did the same.'''),
    md("## Optional · Real embeddings\n\nWith an OpenAI or Gemini key, compare the toy model with a real one on "
       "the 40 test questions (embedding about 100 chunks costs a fraction of a cent)."),
    code('''real = [m for m in embed.available() if m != embed.TOY]
# What: List the real embedding models available. Why: compare them with the toy one.
cfgs = {"toy meaning, vector only": pipeline.Config(context=True, method="vector")}
# What: Settings for vector-only search with the toy model. Why: the baseline.
cfgs.update({f"{m}, vector only": pipeline.Config(context=True, method="vector", embedding=m) for m in real})
# What: Add the same settings for each real model. Why: only the embedding model differs.
display(pd.DataFrame(pipeline.compare(cfgs)))
# What: Run the test set on each and show the results. Why: pick the model from evidence.
if not real:   # What: If none are available, say how to add one. Why: so the learner can compare real models.
    print("No embedding key: only the toy model ran. Add OPENAI_API_KEY or GEMINI_API_KEY to compare.")'''),
    *playground("🧭 3 · Embed & index", "Compare any three texts, then race brute force against HNSW."),
    md("""
## Questions to take back
1. Which embedding model, and why? Did we test it on our own questions (Hinglish, codes, typos)?
2. Where will the vectors live: our existing database (pgvector) or a separate vector database? Who runs it?
3. What latency do we need at peak (10.5 questions a second), and does the index meet it without losing recall?
"""),
    *quick_check(3),
]
