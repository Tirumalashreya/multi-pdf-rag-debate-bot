"""Offline evaluation suite for the Multi-PDF RAG Debate Bot."""

import json
import logging
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from evaluator import evaluate_answer, evaluate_format, summarize_retrieval
from ingest import collection_name_for_pdf, ingest_pdf
from responder import process
from retriever import retrieve_with_scores


def keyword_recall(chunks, expected_keywords):
    if not expected_keywords:
        return 1.0
    combined = " ".join(c.page_content.lower() for c in chunks)
    hits = sum(1 for kw in expected_keywords if kw.lower() in combined)
    return round(hits / len(expected_keywords), 3)


def check_abstention(result: dict, ret_eval: dict) -> bool:
    if result.get("abstained"):
        return True
    text = (result.get("answer") or "").lower()
    return ("not enough evidence" in text) or ret_eval["low_evidence"]


def run_eval(
    pdf_a: str = "temp_a.pdf",
    pdf_b: str = "temp_b.pdf",
    dataset_path: str = "eval_dataset.json",
    output_path: str = "eval_results.json",
):
    t0 = time.perf_counter()
    col_a = collection_name_for_pdf(pdf_a, prefix="paper")
    col_b = collection_name_for_pdf(pdf_b, prefix="paper")
    info_a = ingest_pdf(pdf_a, col_a)
    info_b = ingest_pdf(pdf_b, col_b)
    ingest_sec = round(time.perf_counter() - t0, 2)

    with open(dataset_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    results = []
    for case in cases:
        q = case["query"]

        t_ret = time.perf_counter()
        scored_a = retrieve_with_scores(q, col_a)
        scored_b = retrieve_with_scores(q, col_b)
        ret_sec = round(time.perf_counter() - t_ret, 2)

        chunks_a = [doc for doc, _ in scored_a]
        chunks_b = [doc for doc, _ in scored_b]
        scores_a = [s for _, s in scored_a]
        scores_b = [s for _, s in scored_b]

        t_gen = time.perf_counter()
        gen_result = process(q, chunks_a, chunks_b, scores_a=scores_a, scores_b=scores_b)
        gen_sec = round(time.perf_counter() - t_gen, 2)

        answer = gen_result["answer"]
        structured = gen_result.get("structured")

        ret_summary = summarize_retrieval(scored_a, scored_b)
        fmt = evaluate_format(answer, structured=structured)
        faith = evaluate_answer(
            structured["answer"] if structured else answer,
            chunks_a + chunks_b,
        )

        recall_a = keyword_recall(chunks_a, case["expected_keywords_a"])
        recall_b = keyword_recall(chunks_b, case["expected_keywords_b"])
        abstain_ok = check_abstention(gen_result, ret_summary) if case["expect_abstain"] else None

        results.append({
            "id": case["id"],
            "query": q,
            "expect_abstain": case["expect_abstain"],
            "abstained": gen_result.get("abstained", False),
            "keyword_recall_a": recall_a,
            "keyword_recall_b": recall_b,
            "retrieval": ret_summary,
            "format": fmt,
            "faithfulness": faith,
            "abstention_passed": abstain_ok,
            "latency_sec": {
                "retrieval": ret_sec,
                "generation": gen_sec,
            },
            "answer_preview": answer[:300],
        })

    in_scope = [r for r in results if not r["expect_abstain"]]
    abstain_cases = [r for r in results if r["expect_abstain"]]

    summary = {
        "ingest_sec": ingest_sec,
        "cached": {"a": info_a["cached"], "b": info_b["cached"]},
        "total_cases": len(results),
        "avg_keyword_recall_a": round(sum(r["keyword_recall_a"] for r in in_scope) / len(in_scope), 3),
        "avg_keyword_recall_b": round(sum(r["keyword_recall_b"] for r in in_scope) / len(in_scope), 3),
        "format_pass_rate": round(sum(1 for r in results if r["format"]["format_ok"]) / len(results), 3),
        "citation_presence_rate": round(
            sum(1 for r in in_scope if r["format"].get("has_citations")) / max(1, len(in_scope)),
            3,
        ),
        "eval_parse_rate": round(sum(1 for r in results if r["faithfulness"]["parse_ok"]) / len(results), 3),
        "avg_faithfulness_score": round(
            sum(r["faithfulness"]["score"] for r in results if r["faithfulness"]["parse_ok"])
            / max(1, sum(1 for r in results if r["faithfulness"]["parse_ok"])),
            3,
        ),
        "abstention_pass_rate": round(
            sum(1 for r in abstain_cases if r["abstention_passed"]) / max(1, len(abstain_cases)),
            3,
        ),
    }

    report = {"summary": summary, "cases": results}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== RAG EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return report


if __name__ == "__main__":
    run_eval()
