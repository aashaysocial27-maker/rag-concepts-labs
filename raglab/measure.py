"""Step 7 · Measure: concepts 20 (hit rate, Recall@K and Precision@K) and 21 (MRR and nDCG).

    from raglab import measure
    GOLDEN = measure.GOLDEN                                     # 40 questions, each with the text that answers it
    rep = measure.run(search_fn, k=5)                          # search_fn(item) -> list of chunks, best first
    measure.summary(rep)                                       # hit rate@k, Recall@k, Precision@k, MRR, nDCG@k
    measure.by_kind(rep)                                       # where it fails: tables? follow-ups? codes?
    measure.answer_correct(item, text)                         # does the answer state the reference fact?
    measure.diagnose(found, correct)                           # retrieval vs generation: which one to fix

Three search scores that are easy to mix up:
    hit rate@k   did at least one chunk with the answer make the top k?            (per question: yes or no)
    Recall@k     what share of ALL the relevant passages made the top k?           (per question: 0 to 1)
    Precision@k  what share of the top k chunks are relevant at all?               (per question: 0 to 1)

A chunk is relevant to a question when it comes from the right document and contains the key text (so the
labels survive any chunking). Each label has a grade: 2 = contains the answer, 1 = helps.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from llmlab.evals import wilson

from .text import norm

GOLDEN = [json.loads(line) for line in
          (Path(__file__).resolve().parent / "data" / "golden.jsonl").read_text(encoding="utf-8").splitlines()]
KINDS = sorted({g["kind"] for g in GOLDEN})


def grade(item: dict, chunk) -> int:
    """How relevant a chunk is to a golden item: 2, 1 or 0."""
    best = 0
    for doc, phrase, g in item["relevant"]:
        if chunk.doc == doc and norm(phrase) in norm(chunk.text):
            best = max(best, g)
    return best


def first_hit(item: dict, chunks) -> int | None:
    """Rank (from 1) of the first chunk with the answer (grade 2, or the best grade the item has)."""
    top = max(g for _, _, g in item["relevant"])
    return next((i + 1 for i, c in enumerate(chunks) if grade(item, c) >= top), None)


def hit_at(item: dict, chunks, k: int) -> bool:
    """Concept 20, hit rate: is a chunk with the answer in the top k? (Often loosely called "recall@k".)"""
    r = first_hit(item, chunks)
    return r is not None and r <= k


recall_at = hit_at  # the old name, kept so older notebooks still run; it measures a hit, not recall


def recall_k(item: dict, chunks, k: int) -> float:
    """Concept 20, Recall@k: the share of the item's relevant passages that appear in the top k."""
    top = chunks[:k]
    found = sum(any(c.doc == doc and norm(phrase) in norm(c.text) for c in top) for doc, phrase, _ in item["relevant"])
    return found / len(item["relevant"])


def precision_k(item: dict, chunks, k: int) -> float:
    """Concept 20, Precision@k: the share of the top k chunks that are relevant (grade 1 or 2). Divides by k, so
    with one relevant passage and k=5 the best possible is 0.2: precision rewards sending fewer, better chunks."""
    return sum(grade(item, c) > 0 for c in chunks[:k]) / k


def reciprocal_rank(item: dict, chunks) -> float:
    """Concept 21: 1 / rank of the first chunk with the answer (0 if it isn't found)."""
    r = first_hit(item, chunks)
    return 1 / r if r else 0.0


def ndcg_at(item: dict, chunks, k: int) -> float:
    """Concept 21: graded gain, discounted by position, divided by the best possible order."""
    gains = [grade(item, c) for c in chunks[:k]]
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted((g for _, _, g in item["relevant"]), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def forbidden_in(item: dict, chunks, k: int) -> list[str]:
    """Chunks in the top k that must never reach a customer for this question (old, draft or internal)."""
    return [c.label for c in chunks[:k] if c.doc in item.get("forbidden", [])]


def run(search, k: int = 5, items=None, depth: int = 20) -> dict:
    """search(item) -> chunks, best first. Scores every item; keeps the top `depth` for MRR."""
    rows = []
    for it in items or GOLDEN:
        found = list(search(it))[:depth]
        rows.append({"id": it["id"], "kind": it["kind"], "question": it["question"],
                     "first hit": first_hit(it, found), f"hit@{k}": hit_at(it, found, k),
                     f"recall@{k}": recall_k(it, found, k), f"precision@{k}": precision_k(it, found, k),
                     "rr": reciprocal_rank(it, found), f"ndcg@{k}": ndcg_at(it, found, k),
                     "forbidden": forbidden_in(it, found, k), "top": [c.label for c in found[:3]]})
    return {"k": k, "rows": rows}


def summary(rep: dict) -> dict:
    k, rows = rep["k"], rep["rows"]
    n = len(rows)
    hits = sum(r[f"hit@{k}"] for r in rows)
    lo, hi = wilson(hits, n)
    return {f"hit rate@{k}": hits / n, "range": f"{lo:.0%}–{hi:.0%}", "hit rate@1": sum(r["first hit"] == 1 for r in rows) / n,
            f"recall@{k}": sum(r[f"recall@{k}"] for r in rows) / n,
            f"precision@{k}": sum(r[f"precision@{k}"] for r in rows) / n,
            "MRR": sum(r["rr"] for r in rows) / n, f"nDCG@{k}": sum(r[f"ndcg@{k}"] for r in rows) / n,
            "questions with forbidden chunks": sum(bool(r["forbidden"]) for r in rows), "n": n}


def by_kind(rep: dict) -> list[dict]:
    k = rep["k"]
    out = []
    for kind in KINDS:
        rs = [r for r in rep["rows"] if r["kind"] == kind]
        if rs:
            out.append({"kind": kind, "n": len(rs), f"hit rate@{k}": sum(r[f"hit@{k}"] for r in rs) / len(rs),
                        f"recall@{k}": sum(r[f"recall@{k}"] for r in rs) / len(rs),
                        "MRR": sum(r["rr"] for r in rs) / len(rs),
                        "forbidden": sum(bool(r["forbidden"]) for r in rs)})
    return out


def misses(rep: dict) -> list[dict]:
    k = rep["k"]
    return [{"id": r["id"], "kind": r["kind"], "question": r["question"], "first hit": r["first hit"],
             "top 3": " · ".join(r["top"])} for r in rep["rows"] if not r[f"hit@{k}"]]


def mrr_example(ranks=(2, 1, 4, None, 3)) -> dict:
    """The deck's example: five questions, the right chunk at ranks 2, 1, 4, not found, 3."""
    rr = [1 / r if r else 0 for r in ranks]
    return {"ranks": ["not found" if r is None else r for r in ranks], "1/rank": [round(x, 2) for x in rr],
            "MRR": round(sum(rr) / len(rr), 2)}


def librarian_example() -> dict:
    """The worked example: 3 relevant documents (grades 2, 1, 1); the top 5 holds a stale policy, the current
    policy (2), branch hours, the dispute FAQ (1) and loan rates. One relevant document was never retrieved."""
    top = [("Refund policy 2022 (stale)", 0), ("Refund policy 2024", 2), ("Branch opening hours", 0),
           ("Card dispute FAQ", 1), ("Home loan rates", 0)]
    relevant_grades = [2, 1, 1]
    gains = [g for _, g in top]
    k = len(top)
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(sorted(relevant_grades, reverse=True)[:k]))
    first = next(i + 1 for i, g in enumerate(gains) if g > 0)
    return {"top 5": [f"{i + 1}. {t} ({g})" for i, (t, g) in enumerate(top)],
            "hit@5": True, "recall@5": round(sum(g > 0 for g in gains) / len(relevant_grades), 2),
            "precision@5": round(sum(g > 0 for g in gains) / k, 2), "reciprocal rank": round(1 / first, 2),
            "nDCG@5": round(dcg / idcg, 2), "DCG": round(dcg, 2), "ideal DCG": round(idcg, 2)}


def answer_correct(item: dict, answer_text: str) -> bool | None:
    """Answer correctness: does the answer state the reference fact? None when the item has no reference answer.
    Different from faithfulness (does the answer match the chunks it read?): an answer can be faithful to a stale
    chunk and still be wrong."""
    if item.get("answer") is None:
        return None
    return norm(item["answer"]) in norm(answer_text)


DIAGNOSIS = {
    (True, True): ("Working", "The evidence was found and the answer is right."),
    (True, False): ("Fix generation", "The right chunk was in the top k but the answer is wrong: check the prompt, "
                    "the chunk order, citations and faithfulness (Lab 6)."),
    (False, True): ("Lucky, not grounded", "Right answer without the evidence: from memory or a stale chunk. It "
                    "will fail on the next policy change. Fix retrieval (Labs 1-5)."),
    (False, False): ("Fix retrieval first", "Nothing useful was found, so no model could answer. Start with "
                     "parsing, chunking, search and filters (Labs 1-5)."),
}


def diagnose(found: bool, correct: bool) -> tuple[str, str]:
    """The 2x2: did search find the evidence (hit@k)? Is the answer correct? Says which half to fix."""
    return DIAGNOSIS[(bool(found), bool(correct))]
