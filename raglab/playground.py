"""The RAG Concepts Playground: change one step of the pipeline, see what search finds and what the model says.

    from raglab.playground import launch
    launch()            # in Colab: prints a public link to share; elsewhere http://127.0.0.1:7860

Tabs follow the seven steps of the RAG decks, plus the bridge from the LLM track. Every tab names the concepts it
covers and the LLM concepts they build on.
"""
from __future__ import annotations

import os
import sys
import warnings
from dataclasses import replace

import pandas as pd

from llmlab import keys, models, providers

from . import answer as A
from . import bridge, chunk, concepts, embed, index, ingest, measure, parse
from . import pipeline as P
from . import store

warnings.filterwarnings("ignore", message=".*IProgress not found.*")
CSS = ".gradio-container {max-width: 1250px !important}"


def _df(rows) -> pd.DataFrame:
    return pd.DataFrame(rows) if rows else pd.DataFrame({"": ["(nothing)"]})


def _err(e: Exception) -> str:
    return f"⚠️ {type(e).__name__}: {e}"


def header(lab: int) -> str:
    title, q, ids, _ = concepts.LABS[lab]
    chips = "".join(concepts.chip(i) for i in ids)
    return (f"<div style='font:600 15px system-ui'>Step {lab} · {title} <i style='font-weight:400;color:#555'>"
            f"{q}</i></div><div>{chips}</div>")


def history_list(text: str) -> list[str] | None:
    lines = [ln.strip() for ln in (text or "").split("\n") if ln.strip()]
    return lines or None


# ------------------------------------------------------------------ views (plain functions: tested without a browser)
def bridge_view(question, model, per_day, session=None):
    try:
        rows = bridge.four_ways(question, model, session)
        return _df(rows), _df(bridge.cost_table(model, int(per_day)))
    except Exception as e:
        return _df([{"error": _err(e)}]), _df([])


def parse_view(file, parser):
    lib = {s.file: s for s in ingest.collect()}
    s = lib[file]
    d = parse.parse(s, parser)
    q = parse.quality(d)
    summary = (f"**{q['doc']}** · {q['kept']}/{q['of']} of the author's sentences and table rows intact "
               f"({q['intact']:.0%}) · {q['junk lines']} junk lines (headers, footers, banners) got through")
    broken = "\n".join(f"- {b}" for b in q["broken"][:6])
    return s.raw[:3000], d.text[:3000], summary + ("\n\n**Broken or lost:**\n" + broken if broken else "")


def chunk_view(key, strategy, size, context):
    cfg = P.Config(chunking=strategy, size=int(size), context=bool(context))
    ch, parents = P.chunks_for(cfg)
    rows = [{"id": c.id, "label": c.label, "words": len(c.text.split()), "tokens": c.tokens,
             "parent": c.parent or "", "prefix": c.prefix, "text": c.text} for c in ch if c.doc == key]
    return _df(rows), f"{len(ch)} chunks in the library · {sum(c.tokens for c in ch):,} tokens in all"


def chunk_compare_view(k):
    cfgs = {s: P.Config(chunking=s) for s in chunk.STRATEGIES}
    cfgs["heading + context"] = P.Config(context=True)
    return _df(P.compare(cfgs, int(k)))


def cosine_view(a, b, c, model, session=None):
    try:
        v = embed.embed([a, b, c], model, session)
        rows = [{"pair": "A · B", "cosine": round(embed.cosine(v[0], v[1]), 3)},
                {"pair": "A · C", "cosine": round(embed.cosine(v[0], v[2]), 3)},
                {"pair": "B · C", "cosine": round(embed.cosine(v[1], v[2]), 3)}]
        meaning = ""
        if model == embed.TOY:
            meaning = "  \n".join(f"**{n}:** " + ", ".join(f"{g} {w}" for g, w in embed.explain(t))
                                  for n, t in zip("ABC", [a, b, c]))
        return _df(rows), meaning
    except Exception as e:
        return _df([{"error": _err(e)}]), ""


def hnsw_view(n):
    return _df(index.compare(int(n), efs=(10, 40, 80)))


def search_view(question, history, method, filters, rewrite, hyde, rerank, k, context, emb, session=None):
    try:
        cfg = P.Config(context=bool(context), method=method, filters=bool(filters), embedding=emb,
                       rewrite=None if rewrite == "off" else rewrite, hyde=None if hyde == "off" else hyde,
                       rerank=None if rerank == "off" else rerank, k=int(k))
        hits, qi = P.Pipeline(cfg, session).search(question, history_list(history))
        info = (f"**Searched for:** {qi['query']}  \n<sub>{qi['rewritten by']}</sub>"
                + (f"\n\n**HyDE pretend answer (searched by vector):** {qi['hyde']}  \n<sub>{qi['hyde by']}</sub>"
                   if qi["hyde"] else ""))
        from .retrieve import table
        return info, _df(table(hits))
    except Exception as e:
        return _err(e), _df([])


def answer_view(question, history, model, setting, session=None):
    try:
        cfg = replace(SETTINGS[setting], model=model)
        o = P.Pipeline(cfg, session).ask(question, history_list(history))
        cites = A.citations(o["raw"], o["context"])
        info = (f"**Searched for:** {o['query']} · **read:** {', '.join(c.label for c in o['context'])}  \n"
                f"<sub>Answered by {o['provider']} · {o['input tokens']} tokens in, {o['output tokens']} out · "
                f"${o['cost']:.5f}</sub>")
        return o["answer"], o["guarded"], info, _df(cites)
    except Exception as e:
        return _err(e), "", "", _df([])


def agent_view(question, model, session=None):
    try:
        r = A.agent(question, P.Pipeline(P.Config(context=True), session).retriever,
                    model=None if model == "offline policy" else model, where=store.CUSTOMER, session=session)
        return _df([{k: v for k, v in s.items() if k != "part"} for s in r["steps"]])
    except Exception as e:
        return _df([{"error": _err(e)}])


def graph_view(question):
    g = A.Graph(P.chunks_for(P.Config())[0])
    r = g.ask(question, store.CUSTOMER)
    rows = [{"document": d, "chunks": ", ".join(ls)} for d, ls in r["documents"].items()]
    es = ", ".join(r["entities"]) or "none found"
    hits, _ = P.Pipeline(P.Config(context=True)).search(question)
    top = ", ".join(h.chunk.label for h in hits)
    return (f"**Entities in the question:** {es}  \n**Top-5 search instead:** {top}", _df(rows),
            "```mermaid\n" + g.mermaid(r["entities"][0] if r["entities"] else None) + "\n```")


SETTINGS = {
    "LLM capstone: whole documents, keyword, no filters": P.LLM_CAPSTONE,
    "Baseline: heading chunks, hybrid, filters": P.BASELINE,
    "Tuned: + context, rewrite, rerank": P.TUNED,
    "Tuned, parent-child chunks": replace(P.TUNED, chunking="parent-child"),
    "Careless: naive parsing, fixed chunks, vector, no filters": P.Config(parser="naive", chunking="fixed",
                                                                         method="vector", filters=False),
}


def measure_view(picked, k):
    cfgs = {n: SETTINGS[n] for n in picked} or {"Baseline": P.BASELINE}
    rows = P.compare(cfgs, int(k))
    last = list(cfgs.values())[-1]
    rep = P.Pipeline(replace(last, k=int(k))).evaluate(k=int(k))
    return _df(rows), _df(measure.by_kind(rep)), _df(measure.misses(rep))


# ------------------------------------------------------------------ the app
def build_ui():
    import gradio as gr

    model_choices = [(m.label, m.key) for m in models.MODELS.values() if m.provider in ("claude", "openai",
                                                                                        "gemini", "xai")]
    files = [s.file for s in ingest.collect() if s.file != "manifest.json"]
    keys_docs = [d.key for d in P.documents()]
    with gr.Blocks(title="RAG Concepts Playground") as demo:
        gr.HTML('<div style="font:700 24px system-ui;margin:4px 0">🔎 RAG Concepts Playground</div>'
                '<div style="font:14px system-ui;color:#4b5563">ExampleBank\'s HelpDesk assistant, step by step. '
                'Change one step and see what search finds and what the model says. Concepts are numbered as in '
                'the RAG decks; "LLM n" is concept n of the LLM track.</div>')
        status = gr.Markdown(f"**Answering now:** {providers.mode()}")
        session = gr.State({})
        with gr.Accordion("🔑 API keys (optional): Claude, OpenAI, Gemini, Grok", open=False):
            gr.Markdown("Keys typed here stay in **this browser tab only**, in memory. Without a key, the offline "
                        "reader answers (it picks the best sentence: not a model). An OpenAI or Gemini key also "
                        "unlocks real embeddings.")
            with gr.Row():
                boxes = {p: gr.Textbox(type="password", label=f"{keys.PROVIDERS[p][2]} key") for p in keys.PROVIDERS}
            use = gr.Button("Use these keys", variant="primary")

            def apply_keys(sess, *vals):
                sess = dict(sess or {})
                for p, v in zip(keys.PROVIDERS, vals):
                    if v and v.strip():
                        sess[p] = v.strip()
                return sess, f"**Answering now:** {providers.mode(sess)}"
            use.click(apply_keys, [session, *boxes.values()], [session, status])
        with gr.Accordion("🗺️ Bridge map: the 21 RAG concepts and the LLM concepts they build on", open=False):
            gr.HTML(concepts.map_html())
            gr.Markdown(concepts.bridge_table())

        with gr.Tab("🌉 From LLM to RAG"):
            gr.Markdown(f"**Lab 0.** {bridge.POWERCO_STORY} The same question, four ways.")
            with gr.Row():
                bq = gr.Textbox(bridge.ASHA, label="Customer's question", scale=3)
                bm = gr.Dropdown(model_choices, value="haiku", label="Model", scale=1)
                bd = gr.Number(bridge.PER_DAY, label="Questions a day", precision=0, scale=1)
            bb = gr.Button("Answer four ways", variant="primary")
            bt = gr.Dataframe(label="Answers", wrap=True)
            bc = gr.Dataframe(label="At ExampleBank's real size (30,000 chunks): tokens and cost (LLM 12, 13)")
            bb.click(bridge_view, [bq, bm, bd, session], [bt, bc])

        with gr.Tab("📄 1 · Collect & parse"):
            gr.HTML(header(1))
            gr.Markdown(concepts.from_llm_box(1, 2))
            gr.Dataframe(_df(ingest.report(ingest.collect())), label="The library: what customers' assistant may "
                         "use, and why not", wrap=True)
            with gr.Row():
                pf = gr.Dropdown(files, value="pol-12-v7.pdf.txt", label="File")
                pp = gr.Radio(parse.PARSERS, value="naive", label="Parser")
            pq = gr.Markdown()
            with gr.Row():
                praw = gr.Textbox(label="The file as received", lines=22)
                ptext = gr.Textbox(label="Parsed text (markdown)", lines=22)
            for c in (pf, pp):
                c.change(parse_view, [pf, pp], [praw, ptext, pq])
            demo.load(parse_view, [pf, pp], [praw, ptext, pq])

        with gr.Tab("✂️ 2 · Chunk"):
            gr.HTML(header(2))
            gr.Markdown(concepts.from_llm_box(3, 4, 5))
            with gr.Row():
                cd = gr.Dropdown(keys_docs, value="pol-12-v7", label="Document")
                cs = gr.Radio(chunk.STRATEGIES, value="heading", label="Strategy")
                cz = gr.Slider(15, 150, 60, step=5, label="Words per chunk (fixed, sentence)")
                cx = gr.Checkbox(False, label="Contextual prefix (5)")
            cinfo = gr.Markdown()
            ct = gr.Dataframe(wrap=True)
            for c in (cd, cs, cz, cx):
                c.change(chunk_view, [cd, cs, cz, cx], [ct, cinfo])
            demo.load(chunk_view, [cd, cs, cz, cx], [ct, cinfo])
            ck = gr.Slider(1, 10, 5, step=1, label="k")
            cb = gr.Button("Measure every strategy on the 40 test questions")
            cr = gr.Dataframe()
            cb.click(chunk_compare_view, ck, cr)

        with gr.Tab("🧭 3 · Embed & index"):
            gr.HTML(header(3))
            gr.Markdown(concepts.from_llm_box(6, 7, 8, 10))
            with gr.Row():
                ea = gr.Textbox(bridge.ASHA, label="A")
                eb = gr.Textbox("Duplicate bill payments are reversed within 5 working days of your report.", label="B")
                ec = gr.Textbox("Branches are open Monday to Friday 9:30am to 4:30pm.", label="C")
            em = gr.Dropdown(embed.MODELS, value=embed.TOY, label="Embedding model (real ones need a key)")
            eb_btn = gr.Button("Compare meanings", variant="primary")
            et = gr.Dataframe()
            ex = gr.Markdown()
            eb_btn.click(cosine_view, [ea, eb, ec, em, session], [et, ex])
            gr.Markdown("**HNSW (8):** how many vectors each search compares with the question, and how often it "
                        "still finds the true 10 nearest. Building takes a few seconds.")
            hn = gr.Slider(500, 5000, 3000, step=500, label="Vectors in the library")
            hb = gr.Button("Brute force vs HNSW")
            ht = gr.Dataframe()
            hb.click(hnsw_view, hn, ht)
            gr.Code(store.PGVECTOR_SQL, language="sql", label="The same in PostgreSQL with pgvector (10)")

        with gr.Tab("🔎 4-5 · Rewrite, retrieve & rank"):
            gr.HTML(header(4) + header(5))
            gr.Markdown(concepts.from_llm_box(11, 12, 13, 14, 15, 16))
            sq = gr.Textbox(bridge.ASHA_FOLLOW_UP, label="Customer's message")
            sh = gr.Textbox(bridge.ASHA + "\nDuplicate bill payments are reversed within 5 working days of your "
                            "report [POL-12 v7 §3].", lines=2, label="Conversation so far (customer, assistant, "
                                                                     "... one per line; empty for none)")
            offline_or_models = ["off", "offline"] + [k for _, k in model_choices]
            with gr.Row():
                sm = gr.Radio(["bm25", "vector", "hybrid"], value="hybrid", label="Search (13, 14)")
                sf = gr.Checkbox(True, label="Filters: active, customer-facing only (15)")
                sx = gr.Checkbox(True, label="Contextual prefix (5)")
                sk = gr.Slider(1, 10, 5, step=1, label="k")
            with gr.Row():
                sr = gr.Dropdown(offline_or_models, value="off", label="Rewrite the query (11)")
                sy = gr.Dropdown(offline_or_models, value="off", label="HyDE (12)")
                sre = gr.Dropdown(offline_or_models, value="off", label="Rerank (16)")
                se = gr.Dropdown(embed.MODELS, value=embed.TOY, label="Embedding model")
            sb = gr.Button("Search", variant="primary")
            si = gr.Markdown()
            st = gr.Dataframe(wrap=True)
            sb.click(search_view, [sq, sh, sm, sf, sr, sy, sre, sk, sx, se, session], [si, st])

        with gr.Tab("💬 6 · Answer & cite"):
            gr.HTML(header(6))
            gr.Markdown(concepts.from_llm_box(17, 18, 19))
            aq = gr.Textbox(bridge.ASHA, label="Customer's message")
            ah = gr.Textbox("", lines=2, label="Conversation so far (one message per line)")
            with gr.Row():
                am = gr.Dropdown(model_choices, value="haiku", label="Model")
                aset = gr.Dropdown(list(SETTINGS), value="Tuned: + context, rewrite, rerank", label="Pipeline")
            ab = gr.Button("Answer", variant="primary")
            ainfo = gr.Markdown()
            with gr.Row():
                aa = gr.Textbox(label="Answer", lines=4)
                ag = gr.Textbox(label="After the citation guard (only supported claims)", lines=4)
            ac = gr.Dataframe(label="Citations (17): each claim and the sentence it came from", wrap=True)
            ab.click(answer_view, [aq, ah, am, aset, session], [aa, ag, ainfo, ac])
            gr.Markdown("**Agentic RAG (18):** the model (or the offline policy) decides what to search, and when "
                        "it has enough.")
            with gr.Row():
                gq = gr.Textbox("I paid PowerCo twice with my card: is that a dispute or a duplicate?",
                                label="Question", scale=3)
                gm = gr.Dropdown(["offline policy"] + [k for _, k in model_choices], value="offline policy",
                                 label="Who decides", scale=1)
            gb = gr.Button("Run the agent")
            gt = gr.Dataframe(wrap=True)
            gb.click(agent_view, [gq, gm, session], gt)
            gr.Markdown("**GraphRAG (19):** entities and the chunks that mention them.")
            rq = gr.Textbox("Which policies can lead to a refund?", label="Question")
            rb = gr.Button("Ask the graph")
            ri = gr.Markdown()
            rt = gr.Dataframe(wrap=True)
            rg = gr.Markdown()
            rb.click(graph_view, rq, [ri, rt, rg])

        with gr.Tab("📏 7 · Measure"):
            gr.HTML(header(7))
            gr.Markdown(concepts.from_llm_box(20, 21))
            mp = gr.CheckboxGroup(list(SETTINGS), value=list(SETTINGS)[:3], label="Pipelines to compare")
            mk = gr.Slider(1, 10, 5, step=1, label="k")
            mb = gr.Button("Measure on the 40 test questions", variant="primary")
            mt = gr.Dataframe(label="hit rate@k, Recall@k, Precision@k, MRR, nDCG@k, forbidden chunks, tokens read")
            with gr.Row():
                mkind = gr.Dataframe(label="By kind of question (last pipeline ticked)")
                mmiss = gr.Dataframe(label="Questions it missed (last pipeline ticked)", wrap=True)
            mb.click(measure_view, [mp, mk], [mt, mkind, mmiss])
        gr.Markdown("<sub>ExampleBank, PowerCo, Asha and every policy are invented for teaching. The offline reader, "
                    "toy embeddings and offline reranker are fixed rules, not models: they show the direction of "
                    "each effect. Add keys for real answers and embeddings.</sub>")
    return demo


def launch(share: bool | None = None, port: int | None = None, password: str | None = None, **kw):
    """Start the playground. In Colab, share=True by default and a public link is printed."""
    import gradio as gr
    demo = build_ui()
    if os.environ.get("LLMLAB_NO_LAUNCH") == "1":        # CI: build the app to test it, don't serve it
        print("Playground built (not launched: LLMLAB_NO_LAUNCH=1).")
        return demo
    if share is None:
        share = "google.colab" in sys.modules
    auth = ("learner", password) if password else None
    from llmlab.guide import HEAD
    demo.launch(share=share, server_port=port, auth=auth, prevent_thread_lock=True, css=CSS, head=HEAD,
                theme=gr.themes.Soft(), quiet=True, **kw)
    if not share:
        print(f"Playground running at http://127.0.0.1:{port or os.environ.get('GRADIO_SERVER_PORT', 7860)}")
    return demo
