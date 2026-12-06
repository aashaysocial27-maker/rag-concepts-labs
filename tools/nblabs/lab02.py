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
from raglab import bridge, checks, chunk, measure, pipeline
docs = pipeline.documents("careful")
pol12 = next(d for d in docs if d.key == "pol-12-v7")
MODEL = "haiku"'''),
    md(f"""
## Part A · Four ways to cut POL-12 {concept_tag(3)}

- **fixed**: every N words, whatever they say (with a little overlap);
- **sentence**: whole sentences packed up to about N words;
- **heading**: one chunk per section, as the author structured it;
- **whole document**: no cutting (what the LLM capstone did).
"""),
    code('''for strategy, size in [("fixed", 30), ("sentence", 30), ("heading", 0), ("whole document", 0)]:
    chunks = chunk.make([pol12], strategy, size=size or 60)
    print(f"===== {strategy}{f' ({size} words)' if size else ''}: {len(chunks)} chunks")
    for c in chunks[:6]:
        print(f"  [{c.id}] {c.text[:230]!r}")
    print()'''),
    md("""
Look where the fixed chunks start and end: in mid-sentence, with a heading (*§3 Timeline*) stuck in the middle and
the overlap repeating words. A fact near a boundary is only whole thanks to the overlap. Sentence chunks never cut a
sentence but ignore sections; heading chunks keep each section together, as the author wrote it.

**✏️ Exercise 1.** Write `split_by_heading(markdown)`: a list of `(heading, body)` pairs, starting a new piece at
each line that begins with `## `. Skip the `# ` title line; join a body's lines with `"\\n"` and strip it.
"""),
    code('''def split_by_heading(markdown):
    out, head, body = [], "", []
    for line in markdown.split("\\n"):
        if line.startswith("## "):
            if body:
                out.append((head, "\\n".join(body).strip()))
            head, body = line[3:].strip(), []
        elif line.startswith("# "):
            continue
        elif line.strip():
            body.append(line)
    if body:
        out.append((head, "\\n".join(body).strip()))
    return out

split_by_heading = checks.check_split_by_heading(split_by_heading)
for head, body in split_by_heading(pol12.text):
    print(f"{head:28} {len(body.split()):3} words")''',
         '''def split_by_heading(markdown):
    raise NotImplementedError   # ✏️ a new (heading, body) piece at each '## ' line

split_by_heading = checks.check_split_by_heading(split_by_heading)
for head, body in split_by_heading(pol12.text):
    print(f"{head:28} {len(body.split()):3} words")'''),
    md(f"""
## Part B · Measure: what does each cut find, and what does it cost? {concept_tag(3)}

Recall@5 is the share of the 40 test questions where a chunk containing the answer is in the top 5 (Lab 7).
**Tokens read** is what the model reads per question: what you pay for (LLM 12).
"""),
    code('''cfgs = {s: pipeline.Config(chunking=s) for s in chunk.STRATEGIES}
cfgs.update({f"fixed, {n} words": pipeline.Config(chunking="fixed", size=n) for n in (20, 120)})
display(pd.DataFrame(pipeline.compare(cfgs)))'''),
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
hits, _ = p.search(bridge.ASHA)
print("Search found (children):")
for h in hits[:3]:
    print(f"  {h.chunk.label:14} {h.chunk.text[:100]}")
print("\\nThe model reads (parents):")
for c in p.context(hits)[:2]:
    print(f"  {c.label}:\\n    " + c.text.replace("\\n", "\\n    "))'''),
    md("""
The child sentence *"Duplicate bill payments are reversed within 5 working days of your report"* matched Asha's
question; its parent §3–§4 also holds **§4 Notification**, so the model can answer *"and will I be told?"* from what
it already has. That's LLM 4 again:
spend the context window on the right neighbourhood, not on the whole document.

## Part D · Contextual retrieval: give every chunk its context {concept_tag(18)}

§3 on its own says *"Duplicate bill payments are reversed…"*. It never mentions that it's about card and bill
payments taken twice, or which policy it is. Prefix each chunk with a line of context before indexing it.
"""),
    code('''plain = chunk.by_heading(pol12)
ctx = chunk.add_context(plain, docs)
s3 = next(c for c in ctx if c.id == "pol-12-v7-s3")
print(s3.search_text)
rows = pipeline.compare({"heading": pipeline.Config(), "heading + context": pipeline.Config(context=True)})
display(pd.DataFrame(rows))
before = pipeline.Pipeline(pipeline.Config()).evaluate()["rows"]
after = pipeline.Pipeline(pipeline.Config(context=True)).evaluate()["rows"]
display(pd.DataFrame([{"question": a["question"], "rank without": a["first hit"], "rank with context": b["first hit"]}
                      for a, b in zip(before, after) if a["first hit"] != b["first hit"]]))'''),
    md("""
Most questions move up, one from *not found* to rank 2; a few move down (the prefix adds the same words to every
chunk of POL-12, so they compete with each other). That's why you measure the whole set, not one question.

Here the prefix is written by a rule (document, title, section). Anthropic's *contextual retrieval* has a model
write it from the whole document. That's one model call per chunk, 30,000 at ExampleBank, and each call sends the
whole document. **Prompt caching (LLM 10)** makes it affordable: the document goes first and is cached, so the
other chunks of the same document read it at the cached price.
"""),
    code('''for cached in (False, True):
    c = chunk.context_cost(chunk.make(docs, "heading"), docs, MODEL, cached=cached, scale_to=30_000)
    print(f"{'with' if cached else 'without'} caching: {c['input tokens']:,} input tokens "
          f"({c['of which cached']:,} cached) · about ${c['cost']:,.2f} for 30,000 chunks")
print("(The course's documents are short; at the real 2,000 tokens a document, caching saves far more.)")'''),
    md("With a key, let a model write the prefix for three chunks (about a cent):"),
    code('''few = chunk.add_context(plain[:3], docs, model=MODEL, limit=3)
for c in few:
    print(f"[{c.id}] {c.prefix}")'''),
    *playground("✂️ 2 · Chunk", "Change the strategy, the size and the prefix, and measure every strategy."),
    md("""
## Questions to take back
1. How are our documents structured (headings, tables, FAQs)? Does our chunking follow that structure?
2. When a chunk is found, does it make sense on its own? What would a context line add?
3. What do we pay per answer for the chunks we send, and what would a smaller k or smaller chunks change?
"""),
    *quick_check(2),
]
