"""Lab 1 · Collect & parse: concepts 1 (data collection & ingestion) and 2 (document parsing)."""
from nbcommon import SETUP, code, colab_badge, concept_header, concept_tag, md, playground, quick_check

NAME = "01_collect_and_parse"

CELLS = [
    md(f"""
# Lab 1 · Collect & parse

{colab_badge(NAME)}

**Time:** about 45 minutes · **Level:** beginner to intermediate · **Runs:** free, no key needed

*Garbage in, garbage out.* Before any model or vector, HelpDesk needs the right documents, current, and readable.
"""),
    concept_header(1),
    md("## Setup"),
    code(SETUP),
    code('''from IPython.display import Markdown, display
# What: Load tools to show formatted text and tables in the notebook. Why: results are easier to judge when laid out clearly.
from raglab import checks, ingest, measure, parse, pipeline
# What: Load the course helpers: checks, collecting, measuring, parsing and the pipeline. Why: they let you prepare the bank's documents without writing the plumbing.'''),
    md(f"""
## Part A · What's in the library? {concept_tag(1)}

Ingestion reads every file with its **metadata**: id, version, status, audience, product, date. Without it, search
can't tell POL-12 v7 (current) from v6 (superseded) or from the staff-only note.
"""),
    code('''library = ingest.collect()
# What: Collect every file in the bank's document library. Why: the assistant can only answer from what you give it.
report = pd.DataFrame(ingest.report(library))
# What: Make a table of each file: version, status, audience and more. Why: shows what's in the library before anything is searchable.
display(report)   # What: Show the table. Why: spot drafts, old versions and staff-only notes.
print(report["customers see it"].value_counts().to_dict())
# What: Count how many files customers should see. Why: only those should ever reach an answer.'''),
    md("""
**✏️ Exercise 1.** Write `customers_see(row, newest)`: True only if the file may be used to answer a customer. `row`
has `id`, `version`, `status`, `audience` and `duplicate_of`; `newest` maps each id to its newest approved version
(from `ingest.latest`).
"""),
    code('''def customers_see(row, newest):
    # What: Define which files customers may see. Why: an answer from a draft or an old policy is a wrong promise.
    return (row["status"] == "active" and row["audience"] == "customer"
            and newest.get(row["id"]) == row["version"] and not row.get("duplicate_of"))
    # What: Active, for customers, the newest version of its document, and not a duplicate. Why: each rule removes a way to quote the wrong policy.

customers_see = checks.check_customers_see(customers_see)
# What: Check your function. Why: the list below depends on it.
newest = ingest.latest(library)
# What: Find the newest version of each document. Why: older versions must be left out.
print("Searchable for customers:", sorted(s.label for s in library if customers_see(vars(s), newest)))
# What: Print the files customers can search. Why: check nothing old or internal slipped in.''',
         '''def customers_see(row, newest):
    # What: Define which files customers may see. Why: an answer from a draft or an old policy is a wrong promise.
    raise NotImplementedError   # ✏️ active, customer-facing, the newest version of its id, not a duplicate
    # What: Your turn: decide which files customers may see. Why: an answer from a draft or an old policy is a wrong promise.

customers_see = checks.check_customers_see(customers_see)
# What: Check your function. Why: the list below depends on it.
newest = ingest.latest(library)
# What: Find the newest version of each document. Why: older versions must be left out.
print("Searchable for customers:", sorted(s.label for s in library if customers_see(vars(s), newest)))
# What: Print the files customers can search. Why: check nothing old or internal slipped in.'''),
    md(f"""
## Part B · Keep it up to date {concept_tag(1)}

Policies change. A nightly job compares each file's **fingerprint** (a hash of its words) with yesterday's, and
re-parses and re-embeds only what changed. Here POL-12 v7 changes one number.
"""),
    code('''tomorrow = ingest.edited(library, "pol-12-v7.pdf.txt", "within 5 working days of your report",
                        "within 4 working days of your report")
# What: Make a copy of the library with one policy edited (5 days becomes 4). Why: policies change; the index must keep up.
for what, files in ingest.changes(library, tomorrow).items():
    # What: List what changed: new, edited, removed and unchanged files. Why: only changed files need work.
    print(f"{what:10} {len(files):3}  {', '.join(files[:4])}{' …' if len(files) > 4 else ''}")
    # What: Print each kind of change with a few file names. Why: see the size of the update at a glance.
print("\\nOnly one file to re-parse and re-embed, instead of", len(library))
# What: Print that only one file needs re-processing. Why: updating just the changes keeps the cost and time small.'''),
    md(f"""
## Part C · Parse the files {concept_tag(2)}

POL-12 v7 arrives as a two-column PDF with a header and footer on every page and a fee table. Web pages arrive
with menus and a cookie banner. Look at the raw file first.
"""),
    code('''src = next(s for s in library if s.file == "pol-12-v7.pdf.txt")
# What: Take the refund policy file. Why: a real document with a table in it.
print(src.raw)   # What: Print its raw text. Why: see what the parser has to work with.'''),
    md("""
A quick extractor takes every character in reading order: left column and right column **interleaved**, page
footers in mid-sentence, the table flattened. A careful parser drops headers and footers, reads one column then the
other, re-joins hyphenated words, keeps the headings as markdown and turns the table into rows.
"""),
    code('''for name in parse.PARSERS:   # What: Try each parser on it. Why: parsers differ in what they keep.
    d = parse.parse(src, name)   # What: Parse the file. Why: turn it into clean text.
    q = parse.quality(d)   # What: Measure how much survived intact. Why: lost sentences mean lost answers.
    print(f"===== {name}: {q['kept']}/{q['of']} sentences and table rows intact, {q['junk lines']} junk lines")
    # What: Print how many sentences and table rows survived, and the junk lines. Why: one line to compare parsers.
    print(d.text[:900], "\\n")   # What: Print the start of the parsed text. Why: read it yourself.'''),
    code('''rows = []   # What: Start an empty list of results. Why: one row per parser and file.
for name in parse.PARSERS:   # What: Try each parser. Why: compare them on the whole library.
    for r in parse.quality_table(parse.parse_all(library, name)):
        # What: Parse every file and measure it. Why: one file can hide problems others show.
        rows.append({"parser": name, **r})   # What: Record the parser and the scores. Why: one table for all.
q = pd.DataFrame(rows)   # What: Make a table. Why: easier to group and sort.
display(q.groupby("parser")[["intact", "junk lines"]].agg({"intact": "mean", "junk lines": "sum"}))
# What: Show each parser's average intact share and total junk. Why: pick the parser from evidence.
display(q[q["intact"] < 1].sort_values("intact"))
# What: Show the files that lost something, worst first. Why: see exactly what goes missing.'''),
    md(f"""
## Part D · Why it matters: search can only find what parsing kept {concept_tag(2)}

The same search, the same 40 test questions (Lab 7 explains the scores), with each parser.
"""),
    code('''rows = pipeline.compare({"naive parser": pipeline.Config(parser="naive"),
                         "careful parser": pipeline.Config(parser="careful")})
# What: Run the test questions with the naive and the careful parser. Why: measure how parsing changes the final answers.
display(pd.DataFrame(rows))   # What: Show the comparison. Why: better parsing should mean more right answers.
rep = pipeline.Pipeline(pipeline.Config(parser="naive")).evaluate()
# What: Run the test set with the naive parser and keep the details. Why: see where it fails.
display(pd.DataFrame(measure.by_kind(rep)))
# What: Show the results by kind of question. Why: table questions suffer most when tables are mangled.'''),
    md("""
With the naive parser, POL-12's sentences are mixed across columns: *"reversed within 5 working days"* no longer
exists anywhere, so no search method, embedding or model can find it. When answers to fee questions go wrong,
look here first.

**✏️ Try it.** Change one line of the PDF in `ingest.edited(...)` (for example, remove `Page 1 · Confidential`)
and re-run Part C's quality table. Which parser cares?
"""),
    *playground("📄 1 · Collect & parse", "Pick any file and switch the parser."),
    md("""
## Questions to take back
1. Who owns each source (policy library, website, wiki), and how quickly does a change reach HelpDesk?
2. Which documents must never reach a customer (drafts, staff notes, old versions)? Is that recorded as metadata?
3. Which of our documents are scans, two-column PDFs or tables? Have we looked at what the parser makes of them?
"""),
    *quick_check(1),
]
