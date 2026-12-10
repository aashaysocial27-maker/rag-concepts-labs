"""The RAG engine, the lessons the notebooks teach, the exercise checks and the playground, all offline."""
import os

os.environ.setdefault("LLMLAB_OFFLINE", "1")
os.environ["LLMLAB_NO_PROMPT"] = "1"
os.environ["LLMLAB_NO_LAUNCH"] = "1"

import pytest  # noqa: E402

from raglab import (answer, bridge, checks, chunk, concepts, corpus_data, embed, index, ingest, measure,  # noqa: E402
                    parse, pipeline, quiz, retrieve, rewrite, sources, store)


# ------------------------------------------------------------------ the course itself
def test_concepts_and_bridge():
    concepts.check()
    assert all(concepts.LLM_BRIDGE.get(i) for i in range(1, 22)), "every RAG concept names the LLM concepts it builds on"
    assert "From the LLM track" in concepts.from_llm_box(17)


def test_sources_are_built_from_the_corpus():
    assert sources.up_to_date(), "run: python -m raglab.sources"


def test_golden_labels_point_at_real_text():
    texts = {corpus_data.doc_key(d): corpus_data.clean_text(d) for d in corpus_data.DOCS}
    assert len(measure.GOLDEN) == 40
    for it in measure.GOLDEN:
        for doc, phrase, grade in it["relevant"]:
            assert phrase in texts[doc], (it["id"], doc, phrase)
            assert grade in (1, 2)
        for doc in it["forbidden"]:
            assert doc in texts or doc.split("-v")[0], doc


def test_quiz():
    for lab in range(0, 8):
        assert len(quiz.QUIZ[lab]) == 3
        assert quiz.check(lab, quiz.answers(lab)) == 3


# ------------------------------------------------------------------ the exercise checks
@pytest.mark.parametrize("check,ref,wrong", [
    (checks.check_monthly, checks.ref_monthly, lambda *a: 0),
    (checks.check_customers_see, checks.ref_customers_see, lambda *a: True),
    (checks.check_split_by_heading, checks.ref_split_by_heading, lambda m: []),
    (checks.check_cosine, checks.ref_cosine, lambda a, b: 0.0),
    (checks.check_rrf, checks.ref_rrf, lambda r, k=60: []),
    (checks.check_cited_ids, checks.ref_cited_ids, lambda a: []),
    (checks.check_hit_rate_at_k, checks.ref_hit_rate_at_k, lambda h, k: 0.0),
    (checks.check_recall_at_k_true, checks.ref_recall_at_k_true, lambda g, n: 0.0),
    (checks.check_precision_at_k, checks.ref_precision_at_k, lambda g: 0.0),
    (checks.check_mrr, checks.ref_mrr, lambda h: 0.0),
])
def test_checks_accept_the_reference_and_replace_a_wrong_answer(check, ref, wrong):
    assert check(ref) is ref
    assert check(wrong) is ref


def test_rewrite_check():
    assert checks.check_rewrite(lambda q, h: q) is not None


# ------------------------------------------------------------------ Lab 1
def test_ingest_dedupes_and_marks_what_customers_see():
    rows = {r["file"]: r for r in ingest.report(ingest.collect())}
    assert rows["pol-12-v7.pdf.txt"]["customers see it"] == "yes"
    assert rows["pol-12-v6.pdf.txt"]["customers see it"] == "no"
    assert "duplicate" in rows["faq-12-copy-v2.html"]["why not"]


def test_careful_parser_beats_naive():
    lib = ingest.collect()
    careful = [parse.quality(d) for d in parse.parse_all(lib, "careful")]
    naive = [parse.quality(d) for d in parse.parse_all(lib, "naive")]
    assert all(q["intact"] == 1.0 and q["junk lines"] == 0 for q in careful)
    assert sum(q["junk lines"] for q in naive) > 20
    assert min(q["intact"] for q in naive) == 0.0


# ------------------------------------------------------------------ Labs 2-3
def test_chunking_and_parents():
    docs = pipeline.documents("careful")
    heads = chunk.make(docs, "heading")
    assert any(c.label == "POL-12 v7 §3" for c in heads)
    kids = chunk.make(docs, "parent-child")
    assert all(c.parent for c in kids)
    assert chunk.add_context(heads[:3], docs)[0].prefix.startswith("[From ")


def test_toy_embeddings_find_meaning():
    a, b, c = embed.embed([bridge.ASHA, "Duplicate bill payments are reversed within 5 working days.",
                           "Branches are open Monday to Friday."], embed.TOY)
    assert embed.cosine(a, b) > embed.cosine(a, c)


def test_hnsw_compares_few_and_finds_most():
    rows = index.compare(2000, efs=(10, 80))
    assert rows[1]["share of the library"] < 0.15 and rows[-1]["recall@10 vs exact"] >= 0.9


# ------------------------------------------------------------------ Labs 4-5
def test_rewrite_follow_up():
    q, who = rewrite.rewrite(bridge.ASHA_FOLLOW_UP, [bridge.ASHA, "Reversed within 5 working days."])
    assert "duplicate" in q.lower() and "bill" in q.lower()


def test_filters_keep_out_old_draft_and_internal():
    p = pipeline.Pipeline(pipeline.Config(context=True, rewrite="offline", filters=False))
    q = "Is the reversal time for double bill payments going down to 3 days?"
    assert p.retriever.search(q, "hybrid", 5)[0].chunk.meta["status"] == "draft"
    for h in p.retriever.search(q, "hybrid", 5, where=store.CUSTOMER):
        assert store.matches(h.chunk, store.CUSTOMER)


def test_reranker_puts_notification_first():
    r = pipeline.Pipeline(pipeline.TUNED).retriever
    q = "Will I be told about a duplicate bill payment?"
    assert r.search(q, "hybrid", 5, where=store.CUSTOMER, rerank="offline")[0].chunk.label == "POL-12 v7 §4"


def test_rrf_ties_and_order():
    assert checks.ref_rrf([["a", "b"], ["b", "a"]]) == ["a", "b"]
    assert checks.ref_rrf([["x", "a"], ["a"]])[0] == "a"


# ------------------------------------------------------------------ Labs 6-7 and the capstone: the lessons hold
def test_answers_cite_and_guard():
    p = pipeline.Pipeline(pipeline.TUNED)
    o = p.ask(bridge.ASHA)
    assert "5 working days" in o["answer"] and o["checks"] and all(c["ok"] for c in o["checks"])
    assert checks.ref_cited_ids("x [pol-12-v7-s3] y [pol-12-v7-s3] [faq-33-v1-s2]") == ["pol-12-v7-s3", "faq-33-v1-s2"]


def test_pipeline_lessons():
    s = dict(zip(("capstone", "baseline", "tuned"),
                 pipeline.compare({"capstone": pipeline.LLM_CAPSTONE, "baseline": pipeline.BASELINE,
                                   "tuned": pipeline.TUNED})))
    assert s["tuned"]["hit rate@5"] > s["baseline"]["hit rate@5"]
    assert s["tuned"]["MRR"] > s["capstone"]["MRR"]
    assert s["capstone"]["questions with forbidden chunks"] > 0
    assert s["tuned"]["questions with forbidden chunks"] == 0
    assert s["tuned"]["tokens read per question"] < s["capstone"]["tokens read per question"]


def test_mrr_example_matches_the_decks():
    assert round(measure.mrr_example()["MRR"], 2) == 0.42


def test_bridge_costs():
    rows = {r["way"].split(":")[0]: r for r in bridge.cost_table("haiku", bridge.PER_DAY)}
    assert any("no" in r["fits the context window"] for r in rows.values())


def test_agent_and_graph():
    r = pipeline.Pipeline(pipeline.TUNED).retriever
    run = answer.agent("I paid PowerCo twice with my card: is that a dispute or a duplicate?", r,
                       where=store.CUSTOMER)
    docs = {c.doc for c in run["chunks"]}
    assert {"pol-12-v7", "pol-07-v3"} <= docs
    g = answer.Graph(pipeline.Pipeline(pipeline.TUNED).chunks)
    res = g.ask("Which policies can lead to a refund?", store.CUSTOMER)
    assert len(res["documents"]) >= 4 and "POL-12" in res["documents"]


# ------------------------------------------------------------------ the playground
def test_playground_builds_and_views_run():
    from raglab import playground as pg
    pg.build_ui()
    t, c = pg.bridge_view(bridge.ASHA, "haiku", bridge.PER_DAY, {})
    assert len(t) == 4
    raw, text, info = pg.parse_view("pol-12-v7.pdf.txt", "careful")
    assert "14/14" in info
    info, t = pg.search_view(bridge.ASHA_FOLLOW_UP, bridge.ASHA, "hybrid", True, "offline", "off", "offline", 5, True,
                             embed.TOY, {})
    assert t.iloc[0]["chunk"] == "POL-12 v7 §4"


def test_librarian_example_and_three_search_scores():
    ex = measure.librarian_example()
    assert (ex["recall@5"], ex["precision@5"], ex["reciprocal rank"], ex["nDCG@5"]) == (0.67, 0.4, 0.5, 0.56)
    s = measure.summary(pipeline.Pipeline(pipeline.TUNED).evaluate())
    assert 0 < s["precision@5"] < s["recall@5"] <= 1   # one or two relevant passages per question and k=5: precision is capped


def test_answer_correctness_and_diagnosis():
    item = measure.GOLDEN[0]
    assert measure.answer_correct(item, "Refunds take 5 working days.") is True
    assert measure.answer_correct(item, "Refunds take 10 working days.") is False
    assert measure.diagnose(True, False)[0] == "Fix generation"
    assert measure.diagnose(False, True)[0] == "Lucky, not grounded"
