"""Checks for the ✏️ exercises. Each prints ✅ or ❌ with a hint and returns the function to use next: yours if it
passed, else the reference one, so "Run all" always works and later cells still teach."""
from __future__ import annotations

import math
import re

import numpy as np

from llmlab import models


def _ok(msg):
    print("✅", msg)


def _fail(msg, hint):
    print("❌", msg)
    print("   Hint:", hint)
    print("   Using the reference version so the rest of the notebook runs.")


def _safe(fn, *a):
    try:
        return fn(*a), None
    except NotImplementedError:
        return None, "not written yet (it raises NotImplementedError)"
    except Exception as e:  # show learners their error without stopping the notebook
        return None, f"{type(e).__name__}: {e}"


def _run(fn, ref, cases, name, hint, close=None):
    for args in cases:
        got, err = _safe(fn, *args)
        want = ref(*args)
        same = (abs(got - want) <= close if close is not None and isinstance(got, (int, float)) and got is not None
                else got == want)
        if err or not same:
            _fail(f"{name}{args if len(str(args)) < 120 else ''}: " + (err or f"got {got!r}, expected {want!r}"), hint)
            return ref
    _ok(f"{name} works on {len(cases)} cases.")
    return fn


# ------------------------------------------------------------------ Lab 0
def ref_monthly(input_tokens, output_tokens, model, per_day):
    m = models.get(model)
    return (input_tokens * m.price_in + output_tokens * m.price_out) / 1e6 * per_day * 30


def check_monthly(fn):
    return _run(fn, ref_monthly, [(905, 120, "haiku", 300_000), (6105, 120, "sonnet", 1000), (0, 50, "opus", 10)],
                "monthly", "price_in and price_out are dollars per MILLION tokens; a month is 30 days.", close=0.01)


# ------------------------------------------------------------------ Lab 1
def ref_customers_see(row: dict, newest: dict) -> bool:
    return (row["status"] == "active" and row["audience"] == "customer" and newest.get(row["id"]) == row["version"]
            and not row.get("duplicate_of"))


def check_customers_see(fn):
    newest = {"POL-12": "v7"}
    base = dict(id="POL-12", version="v7", status="active", audience="customer", duplicate_of=None)
    cases = [(base, newest), ({**base, "version": "v6", "status": "superseded"}, newest),
             ({**base, "version": "v6"}, newest), ({**base, "audience": "internal"}, newest),
             ({**base, "duplicate_of": "faq-12-v2.html"}, newest), ({**base, "status": "draft", "version": "v8"}, newest)]
    return _run(fn, ref_customers_see, cases, "customers_see",
                "Four tests: status is 'active', audience is 'customer', it's the newest version of its id, and it "
                "isn't a duplicate. (One case is marked active but isn't the newest version.)")


# ------------------------------------------------------------------ Lab 2
def ref_split_by_heading(markdown: str) -> list[tuple[str, str]]:
    out, head, body = [], "", []
    for line in markdown.split("\n"):
        if line.startswith("## "):
            if body:
                out.append((head, "\n".join(body).strip()))
            head, body = line[3:].strip(), []
        elif line.startswith("# "):
            continue
        elif line.strip():
            body.append(line)
    if body:
        out.append((head, "\n".join(body).strip()))
    return out


def check_split_by_heading(fn):
    md = "# Title\n## §1 Scope\nCovers A.\nAnd B.\n## §2 Fees\nItem | Fee\nX | Free\n"
    return _run(fn, ref_split_by_heading, [(md,), ("# T\n## Only\nOne line.",), ("## A\na\n## B\nb",)],
                "split_by_heading", "Start a new piece at each line beginning '## '; skip the '# ' title line; "
                "join the body lines with '\\n' and strip them.")


# ------------------------------------------------------------------ Lab 3
def ref_cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def check_cosine(fn):
    return _run(fn, ref_cosine, [([1, 0], [1, 0]), ([1, 0], [0, 1]), ([1, 2, 3], [2, 4, 6]), ([1, 2], [-1, 0.5]),
                                 ([3, 4], [4, 3])], "cosine",
                "dot product of a and b, divided by (length of a × length of b). np.dot and np.linalg.norm help.",
                close=1e-6)


# ------------------------------------------------------------------ Lab 4
def check_rewrite(fn):
    """Behavioural: your rewrite must make search find the answer to three follow-ups."""
    from . import measure, pipeline
    from . import rewrite as R
    items = [g for g in measure.GOLDEN if g["history"]]
    p = pipeline.Pipeline(pipeline.Config(context=True))

    def found(f):
        ok = 0
        for it in items:
            q, err = _safe(f, it["question"], it["history"])
            if err:
                return None, err
            hits, _ = p.search(q)
            ok += measure.hit_at(it, [h.chunk for h in hits], 5)
        return ok, None

    mine, err = found(fn)
    base, _ = found(lambda q, h: q)
    if err or mine is None or mine < len(items):
        _fail(f"rewrite: search found {mine if mine is not None else 0}/{len(items)} follow-ups (unrewritten: "
              f"{base}/{len(items)})" + (f"; {err}" if err else ""),
              "Take the subject from the customer's earlier message (history[-2]) and put it into the question.")
        return R.rewrite_offline
    _ok(f"rewrite: search now finds {mine}/{len(items)} follow-ups (unrewritten: {base}/{len(items)}).")
    return fn


# ------------------------------------------------------------------ Lab 5
def ref_rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    score = {}
    for ranking in rankings:
        for r, cid in enumerate(ranking):
            score[cid] = score.get(cid, 0) + 1 / (k + r + 1)
    return sorted(score, key=lambda c: (-score[c], c))


def check_rrf(fn):
    cases = [([["a", "b", "c"], ["c", "a", "d"]],), ([["x"], ["y"]],), ([["a", "b"], ["b", "a"], ["b", "c"]],)]
    hint = ("For each list, a chunk at position r (0 = first) earns 1/(60 + r + 1); add up its points across lists; "
            "sort by points, highest first (ties: alphabetical).")
    for (rk,) in cases:
        got, err = _safe(fn, rk)
        if err or got is None or list(got) != ref_rrf(rk):
            _fail(f"rrf({rk}): " + (err or f"got {got}, expected {ref_rrf(rk)}"), hint)
            return ref_rrf
    _ok("rrf works on 3 cases.")
    return fn


# ------------------------------------------------------------------ Lab 6
def ref_cited_ids(answer: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"\[([a-z0-9-]+)\]", answer)))


def check_cited_ids(fn):
    return _run(fn, ref_cited_ids, [("Reversed within 5 days [pol-12-v7-s3]. SMS [pol-12-v7-s4].",),
                                    ("No citations here.",), ("Twice [faq-12-v2-s1] and again [faq-12-v2-s1].",),
                                    ("Fee [POL-12 v7 §5] is a label, not an ID.",)],
                "cited_ids", "re.findall(r'\\[([a-z0-9-]+)\\]', answer), keeping the first of any repeats, in order.")


# ------------------------------------------------------------------ Lab 7
def ref_hit_rate_at_k(first_hits: list, k: int) -> float:
    return sum(1 for r in first_hits if r is not None and r <= k) / len(first_hits)


ref_recall_at_k = ref_hit_rate_at_k  # the old name


def ref_recall_at_k_true(grades: list, n_relevant: int) -> float:
    return sum(g > 0 for g in grades) / n_relevant


def ref_precision_at_k(grades: list) -> float:
    return sum(g > 0 for g in grades) / len(grades)


def ref_mrr(first_hits: list) -> float:
    return sum(1 / r for r in first_hits if r) / len(first_hits)


def check_hit_rate_at_k(fn):
    return _run(fn, ref_hit_rate_at_k, [([2, 1, 4, None, 3], 1), ([2, 1, 4, None, 3], 3), ([1, 1], 5), ([None], 5)],
                "hit_rate_at_k", "Count the questions whose first right chunk is at rank k or better (None = not "
                "found), divided by the number of questions.", close=1e-9)


check_recall_at_k = check_hit_rate_at_k  # the old name


def check_recall_at_k_true(fn):
    return _run(fn, ref_recall_at_k_true, [([0, 2, 0, 1, 0], 3), ([2, 0, 0], 1), ([0, 0, 0], 2), ([1, 1, 2, 0, 0], 4)],
                "recall_at_k", "Count the relevant chunks (grade above 0) in the top k, divided by how many relevant "
                "passages exist in total, found or not.", close=1e-9)


def check_precision_at_k(fn):
    return _run(fn, ref_precision_at_k, [([0, 2, 0, 1, 0],), ([2, 0, 0],), ([0, 0, 0],), ([1, 1, 2, 0, 0],)],
                "precision_at_k", "Count the relevant chunks (grade above 0) in the top k, divided by k (the length "
                "of the list).", close=1e-9)


def check_mrr(fn):
    return _run(fn, ref_mrr, [([2, 1, 4, None, 3],), ([1, 1, 1],), ([None, None],), ([5],)], "mrr",
                "Average of 1/rank over the questions; a question whose answer wasn't found adds 0.", close=1e-9)


def same(a, b) -> bool:
    return math.isclose(a, b, rel_tol=1e-9)
