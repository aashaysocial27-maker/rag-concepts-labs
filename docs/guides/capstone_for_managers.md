# Capstone · Upgrade the assistant to RAG · a guide for managers

**You need:** the engineer's one-page summary from the capstone notebook (`08_capstone`), and 20 minutes.

The engineers take the LLM capstone's assistant (search whole articles, top 3, no filters), move it to
ExampleBank's library and upgrade it step by step. The notebook ends with a one-page summary. Read it with these
questions:

| On the page | Ask |
|---|---|
| Right chunk in the top k, with its range | Is the range above our bar, or only the middle number? |
| Right chunk first (MRR) | Does the model read the best source first? |
| Old, draft or internal text reached the model | Is it zero? If not, why not? |
| Answers with the key fact; claims supported | Were these measured with real models (see the small print)? |
| Cost a month at 300,000 a day | Which step adds the most? Would a smaller model pass? |
| Latency and requests in flight at the peak | Are these measured or assumed? |
| Weakest kinds of question | Who owns fixing them, and how will we know? |

Then ask the room: *which number on this page would change the decision if it were 10 points worse?*
