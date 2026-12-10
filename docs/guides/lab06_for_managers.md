# Lab 6 · Answer & cite · a 15-minute guide for managers

**Concepts covered:** 17 Citations · 18 Agentic RAG · 19 GraphRAG
**You need:** the playground link. A Claude key (optional) makes the answers real.

## Why this matters to you
A customer (or an agent) should be able to check every claim. Citations make that possible, and an automatic
check catches a claim that cites the wrong source: a hallucination with a footnote.

## 1 · Answers with sources (6 min) · concept 17
Open **💬 6 · Answer & cite** and click **Answer**. Each claim ends with the piece it came from, and the table
shows the sentence that supports it. The second box shows the answer after the guard (LLM 22): unsupported
claims removed. Switch **Pipeline** to *Careless* and compare.

## 2 · Let the model decide what to search (5 min) · concept 18
Click **Run the agent** with *"I paid PowerCo twice with my card: is that a dispute or a duplicate?"*. It searches
once per part (duplicates, then disputes), then answers. Each loop is another search and, with a model, another
call: use agents for the questions that need them, with a cap on steps.

## 3 · Questions across the whole library (4 min) · concept 19
Click **Ask the graph** with *"Which policies can lead to a refund?"*. No single piece answers it. The graph
follows links between entities (Refund, Chargeback, Duplicate payment…) and lists every policy that mentions them.

## Questions to take back to your team
1. Will customers see the citations? Can they open the source in one click?
2. When the guard removes every claim, who does the customer talk to next?
3. Which questions need several searches, or a list across many documents?
