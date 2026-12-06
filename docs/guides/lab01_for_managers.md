# Lab 1 · Collect & parse · a 15-minute guide for managers

**Concepts covered:** 1 Document ingestion · 2 Parsing
**You need:** the playground link. No code, no account.

## Why this matters to you
Search can only find what was read correctly. Real libraries are PDFs in two columns, web pages full of menus and
cookie banners, wiki pages, copies of copies, old versions and drafts. If the fee table comes out as scrambled
text, no model can answer a fee question, however good it is.

## 1 · The library (5 min) · concept 1
Open **📄 1 · Collect & parse**. The first table lists every document: version, status (active, superseded,
draft), audience (customer or internal) and whether customers' assistant may use it, and why not.
- POL-12 has three versions: v6 (superseded, 7 days), v7 (active, 5 days), v8 (a draft, 3 days, not approved).
- A copy of FAQ-12 was found twice; it's kept once.

> **Takeaway:** collecting is also deciding what the assistant may read. That decision is metadata: status,
> audience, version.

## 2 · A naive parser vs a careful one (8 min) · concept 2
Choose `pol-12-v7.pdf.txt` and switch **Parser** between *naive* and *careful*.
- Naive reads across both columns, so sentences from §1 and §3 interleave; page headers and footers land in the
  middle of the text; the fee table breaks.
- Careful keeps each column, drops headers and footers, joins hyphenated words and keeps the table as rows.
- The line above the text shows how many of the document's sentences survived intact.

## Questions to take back to your team
1. What formats are our documents in, and who checks that they parse correctly?
2. How do we know which version is current? Who marks drafts and internal notes?
3. When a document changes, how fast does the assistant see the change?
