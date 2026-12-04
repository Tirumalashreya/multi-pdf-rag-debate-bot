"""Gradio UI and persistent multi-user pipeline for the Multi-PDF RAG Debate Bot."""

import logging
import time

import gradio as gr

from evaluator import evaluate_answer, evaluate_format, summarize_retrieval
from ingest import collection_name_for_pdf, ingest_pdf
from responder import process
from retriever import retrieve_with_scores

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def run(query, pdf_a, pdf_b):
    if not query or not query.strip():
        return "Please enter a query."
    if pdf_a is None or pdf_b is None:
        return "Please upload both Paper A and Paper B."

    path_a = pdf_a.name if hasattr(pdf_a, "name") else str(pdf_a)
    path_b = pdf_b.name if hasattr(pdf_b, "name") else str(pdf_b)

    t0 = time.perf_counter()
    col_a = collection_name_for_pdf(path_a, prefix="paper")
    col_b = collection_name_for_pdf(path_b, prefix="paper")
    info_a = ingest_pdf(path_a, col_a)
    info_b = ingest_pdf(path_b, col_b)
    ingest_sec = round(time.perf_counter() - t0, 2)

    t1 = time.perf_counter()
    scored_a = retrieve_with_scores(query, col_a)
    scored_b = retrieve_with_scores(query, col_b)
    ret_sec = round(time.perf_counter() - t1, 2)

    chunks_a = [doc for doc, _ in scored_a]
    chunks_b = [doc for doc, _ in scored_b]
    scores_a = [s for _, s in scored_a]
    scores_b = [s for _, s in scored_b]

    t2 = time.perf_counter()
    result = process(query, chunks_a, chunks_b, scores_a=scores_a, scores_b=scores_b)
    gen_sec = round(time.perf_counter() - t2, 2)

    answer = result["answer"]
    structured = result.get("structured")

    ret_eval = summarize_retrieval(scored_a, scored_b)
    fmt_eval = evaluate_format(answer, structured=structured)
    faith_eval = evaluate_answer(
        structured["answer"] if structured else answer,
        chunks_a + chunks_b,
    )

    warnings = info_a["warnings"] + info_b["warnings"]
    warning_block = ("\nWarnings:\n- " + "\n- ".join(warnings) + "\n") if warnings else ""

    logger.info(
        "Query complete | ingest=%.2fs (cached=%s/%s) | retrieval=%.2fs | gen=%.2fs | grounded=%s",
        ingest_sec, info_a["cached"], info_b["cached"], ret_sec, gen_sec, faith_eval["grounded"],
    )

    return f"""
====================
FINAL RESULT
====================

{answer}
{warning_block}
====================
RAG EVALUATION
====================
Ingestion & Cache:
- Paper A: {info_a['chunks']} chunks (cached={info_a['cached']}) | Paper B: {info_b['chunks']} chunks (cached={info_b['cached']})
- Latency: ingest={ingest_sec}s, hybrid retrieval+rerank={ret_sec}s, generation={gen_sec}s

Retrieval (Hybrid Dense+BM25 -> CrossEncoder logits):
- Paper A top/mean: {ret_eval['paper_a_top_score']} / {ret_eval['paper_a_mean_score']}
- Paper B top/mean: {ret_eval['paper_b_top_score']} / {ret_eval['paper_b_mean_score']}
- Low-evidence abstention triggered: {result.get('abstained', False)}

Structured Output (Pydantic Validation):
- Passed: {fmt_eval['format_ok']} (Answer={fmt_eval['has_answer']}, Contradiction={fmt_eval['has_contradiction']}, Confidence={fmt_eval['has_confidence']}, Citations={fmt_eval['has_citations']})

Groundedness / Hallucination ({faith_eval['method']}):
- Grounded: {faith_eval['grounded']}
- Hallucination: {faith_eval['hallucination']}
- Score: {faith_eval['score']}
- Reason: {faith_eval['reason']}
"""


iface = gr.Interface(
    fn=run,
    inputs=[
        gr.Textbox(label="Query"),
        gr.File(label="Upload Paper A"),
        gr.File(label="Upload Paper B"),
    ],
    outputs="text",
    title="Multi-PDF Debate Bot (Final)",
)

if __name__ == "__main__":
    iface.launch(server_name="127.0.0.1", server_port=7860)
