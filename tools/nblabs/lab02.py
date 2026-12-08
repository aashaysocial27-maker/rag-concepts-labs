"""Lab 2 · Chunk: concepts 3 (chunking strategies), 19 (parent-child) and 18 (contextual retrieval)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md, playground, quick_check

NAME = "02_chunk"

CELLS = [
    md(f"""
# Lab 2 · Chunk

{colab_badge(NAME)}

**Time:** about 50 minutes · **Level:** beginner to intermediate · **Runs:** free; Part D can use a Claude key

Search doesn't return documents: it returns **chunks**. How you cut decides what can be found, how much the model
reads, and what each piece still means on its own.
"""),
    concept_header(2),
    md("## Setup"),
    code(SETUP),
    code('''from IPython.display import Markdown, display
# What: Load tools to show formatted text and tables in the notebook. Why: results are easier to judge when laid out clearly.
from raglab import bridge, checks, chunk, measure, pipeline
# What: Load the course helpers: the bridge, checks, chunking, measuring and the pipeline. Why: they let you try ways of cutting documents without the plumbing.
docs = pipeline.documents("careful")
# What: Get the bank's documents, parsed carefully (Lab 1). Why: chunking starts from clean text.
pol12 = next(d for d in docs if d.key == "pol-12-v7")
# What: Take the refund policy. Why: one real document to cut up and compare.
MODEL = "haiku"   # What: Choose the model that will write answers. Why: a cheap, fast one is enough here.'''),
    md(f"""
## Part A · Four ways to cut POL-12 {concept_tag(3)}

- **fixed**: every N words, whatever they say (with a little overlap);
- **sentence**: whole sentences packed up to about N words;
- **heading**: one chunk per section, as the author structured it;
- **whole document**: no cutting (what the LLM capstone did).
"""),
    code('''for strategy, size in [("fixed", 30), ("sentence", 30), ("heading", 0), ("whole document", 0)]:
    # What: Try four ways to cut it: fixed word counts, by sentence, by heading, and whole. Why: how you cut decides what search can find.
    chunks = chunk.make([pol12], strategy, size=size or 60)
    # What: Cut the policy that way. Why: same document, different pieces.
    print(f"===== {strategy}{f' ({size} words)' if size else ''}: {len(chunks)} chunks")
    # What: Print the way and how many pieces it made. Why: more pieces means smaller, more precise ones.
    for c in chunks[:6]:   # What: Look at the first six pieces. Why: enough to see where the cuts fall.
        print(f"  [{c.id}] {c.text[:230]!r}")
        # What: Print each piece's id and start. Why: spot pieces cut mid-sentence or mid-table.
    print()   # What: Print a blank line. Why: keeps each way separate.'''),
    md("""
Look where the fixed chunks start and end: in mid-sentence, with a heading (*§3 Timeline*) stuck in the middle and
the overlap repeating words. A fact near a boundary is only whole thanks to the overlap. Sentence chunks never cut a
sentence but ignore sections; heading chunks keep each section together, as the author wrote it.

**✏️ Exercise 1.** Write `split_by_heading(markdown)`: a list of `(heading, body)` pairs, starting a new piece at
each line that begins with `## `. Skip the `# ` title line; join a body's lines with `"\\n"` and strip it.
"""),
    code('''def split_by_heading(markdown):
    # What: Define cutting a document at each "## " heading. Why: a section usually answers one question, so it makes a good piece.
    out, head, body = [], "", []
    # What: Start with no pieces, no heading and no lines. Why: we build pieces line by line.
    for line in markdown.split("\\n"):
        # What: Go through the document line by line. Why: headings mark where pieces start.
        if line.startswith("## "):
            # What: A "## " line starts a new section. Why: that's where we cut.
            if body:   # What: If the previous section had text, save it as a piece. Why: so no text is lost.
                out.append((head, "\\n".join(body).strip()))
            head, body = line[3:].strip(), []
            # What: Start the new section with this heading. Why: the heading labels what the piece is about.
        elif line.startswith("# "):
            # What: Skip the document's title line. Why: it isn't part of any section.
            continue
        elif line.strip():
            # What: Keep any other non-empty line in the current section. Why: blank lines carry nothing.
            body.append(line)
    if body:   # What: After the last line, save the last section. Why: otherwise the end of the document would be lost.
        out.append((head, "\\n".join(body).strip()))
    return out   # What: Return the pieces. Why: each is a heading and its text.

split_by_heading = checks.check_split_by_heading(split_by_heading)
# What: Check your function. Why: the sizes below depend on it.
for head, body in split_by_heading(pol12.text):
    # What: Cut the refund policy by heading. Why: see the pieces it makes.
    print(f"{head:28} {len(body.split()):3} words")
    # What: Print each heading and its size in words. Why: sections that are too big or small are a problem for search.''',
         '''def split_by_heading(markdown):
    # What: Define cutting a document at each "## " heading. Why: a section usually answers one question, so it makes a good piece.
    raise NotImplementedError   # ✏️ a new (heading, body) piece at each '## ' line
    # What: Your turn: cut the document at each "## " heading. Why: a section usually answers one question, so it makes a good piece.

split_by_heading = checks.check_split_by_heading(split_by_heading)
# What: Check your function. Why: the sizes below depend on it.
for head, body in split_by_heading(pol12.text):
    # What: Cut the refund policy by heading. Why: see the pieces it makes.
    print(f"{head:28} {len(body.split()):3} words")
    # What: Print each heading and its size in words. Why: sections that are too big or small are a problem for search.'''),
    md(f"""
## Part B · Measure: what does each cut find, and what does it cost? {concept_tag(3)}

Recall@5 is the share of the 40 test questions where a chunk containing the answer is in the top 5 (Lab 7).
**Tokens read** is what the model reads per question: what you pay for (LLM 12).
"""),
    code('''cfgs = {s: pipeline.Config(chunking=s) for s in chunk.STRATEGIES}
# What: Settings for every chunking strategy. Why: compare them all on the same test.
cfgs.update({f"fixed, {n} words": pipeline.Config(chunking="fixed", size=n) for n in (20, 120)})
# What: Add fixed cuts of 20 and 120 words. Why: see what too small and too big do.
display(pd.DataFrame(pipeline.compare(cfgs)))
# What: Run the test set on each and show the results. Why: choose the cut from evidence, not habit.'''),
    md("""
Read the two columns together. Bigger pieces score higher recall almost by definition (a whole document always
"contains" the answer), but the model then reads far more, and at ExampleBank's real size (2,000-token documents)
that's the LLM capstone's bill. Very small pieces cut facts. The course documents are short excerpts, so differences
are smaller than on real policies; the method is what matters: **measure recall and tokens for each size**.

## Part C · Parent-child: search small, answer big {concept_tag(19)}

Children are single sentences (precise to search). Parents are pairs of sections, §1–§2, §3–§4, §5 (enough to
answer). Search finds the child; the model reads the parent.
"""),
    code('''p = pipeline.Pipeline(pipeline.Config(chunking="parent-child", rerank="offline"))   # rerank: Lab 5
# What: Use parent-child chunks: search small pieces, send their whole section. Why: precise search and full context together.
hits, _ = p.search(bridge.ASHA)   # What: Search for Asha's question. Why: a real question to follow.
print("Search found (children):")   # What: Say what search found. Why: the small pieces.
for h in hits[:3]:   # What: Look at the top three. Why: what ranked best.
    print(f"  {h.chunk.label:14} {h.chunk.text[:100]}")
    # What: Print each one's label and start. Why: see they're short and precise.
print("\\nThe model reads (parents):")   # What: Say what the model will read. Why: the bigger sections.
for c in p.context(hits)[:2]:   # What: Look at the top two sections sent. Why: the context the answer will use.
    print(f"  {c.label}:\\n    " + c.text.replace("\\n", "\\n    "))
    # What: Print each section in full. Why: the model gets the surrounding detail too.'''),
    md("""
The child sentence *"Duplicate bill payments are reversed within 5 working days of your report"* matched Asha's
question; its parent §3–§4 also holds **§4 Notification**, so the model can answer *"and will I be told?"* from what
it already has. That's LLM 4 again:
spend the context window on the right neighbourhood, not on the whole document.

## Part D · Contextual retrieval: give every chunk its context {concept_tag(18)}

§3 on its own says *"Duplicate bill payments are reversed…"*. It never mentions that it's about card and bill
payments taken twice, or which policy it is. Prefix each chunk with a line of context before indexing it.
"""),
    code('''plain = chunk.by_heading(pol12)   # What: Cut the refund policy by heading. Why: the plain pieces.
ctx = chunk.add_context(plain, docs)
# What: Add a short line of context to each piece about where it comes from. Why: a piece alone may not say which policy it belongs to.
s3 = next(c for c in ctx if c.id == "pol-12-v7-s3")   # What: Take section 3. Why: one to look at.
print(s3.search_text)   # What: Print the text search now sees. Why: the added context is part of what's searched.
rows = pipeline.compare({"heading": pipeline.Config(), "heading + context": pipeline.Config(context=True)})
# What: Run the test set without and with the added context. Why: measure whether it helps.
display(pd.DataFrame(rows))   # What: Show the results. Why: compare them.
before = pipeline.Pipeline(pipeline.Config()).evaluate()["rows"]
# What: Get each question's details without context. Why: to see which questions moved.
after = pipeline.Pipeline(pipeline.Config(context=True)).evaluate()["rows"]
# What: And with context. Why: same questions, compared one by one.
display(pd.DataFrame([{"question": a["question"], "rank without": a["first hit"], "rank with context": b["first hit"]}
                      for a, b in zip(before, after) if a["first hit"] != b["first hit"]]))
# What: Show the questions where the first right piece moved, and to which rank. Why: see exactly what context changed.'''),
    md("""
Most questions move up, one from *not found* to rank 2; a few move down (the prefix adds the same words to every
chunk of POL-12, so they compete with each other). That's why you measure the whole set, not one question.

Here the prefix is written by a rule (document, title, section). Anthropic's *contextual retrieval* has a model
write it from the whole document. That's one model call per chunk, 30,000 at ExampleBank, and each call sends the
whole document. **Prompt caching (LLM 10)** makes it affordable: the document goes first and is cached, so the
other chunks of the same document read it at the cached price.
"""),
    code('''for cached in (False, True):
    # What: Work out the cost of adding context, without and with caching. Why: it means one model call per piece, so cost matters.
    c = chunk.context_cost(chunk.make(docs, "heading"), docs, MODEL, cached=cached, scale_to=30_000)
    # What: Estimate tokens and cost for 30,000 pieces. Why: a realistic library size.
    print(f"{'with' if cached else 'without'} caching: {c['input tokens']:,} input tokens "
          f"({c['of which cached']:,} cached) · about ${c['cost']:,.2f} for 30,000 chunks")
    # What: Print the tokens, how many were cached and the cost. Why: caching the shared document makes it much cheaper.
print("(The course's documents are short; at the real 2,000 tokens a document, caching saves far more.)")
# What: Note that savings are larger for real documents. Why: so learners don't underestimate it.'''),
    md("With a key, let a model write the prefix for three chunks (about a cent):"),
    code('''few = chunk.add_context(plain[:3], docs, model=MODEL, limit=3)
# What: Ask the model to write context for three pieces. Why: see real context lines, at a small cost.
for c in few:   # What: Go through them. Why: read each one.
    print(f"[{c.id}] {c.prefix}")
    # What: Print the piece id and its added context. Why: check it's accurate and useful.'''),
    *playground("✂️ 2 · Chunk", "Change the strategy, the size and the prefix, and measure every strategy."),
    md("""
## Questions to take back
1. How are our documents structured (headings, tables, FAQs)? Does our chunking follow that structure?
2. When a chunk is found, does it make sense on its own? What would a context line add?
3. What do we pay per answer for the chunks we send, and what would a smaller k or smaller chunks change?
"""),
    *quick_check(2),
]
