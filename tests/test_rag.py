"""Unit tests for Multi-PDF RAG Debate Bot system design invariants."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document

from evaluator import _strip_json_fences, evaluate_format, summarize_retrieval
from ingest import _detect_section, collection_name_for_pdf
from responder import calibrate_confidence, parse_debate_response, process
from retriever import expand_query, reciprocal_rank_fusion


def test_collection_name_is_deterministic_and_unique():
    col_a = collection_name_for_pdf("temp_a.pdf", prefix="paper")
    col_b = collection_name_for_pdf("temp_b.pdf", prefix="paper")
    assert col_a == collection_name_for_pdf("temp_a.pdf", prefix="paper")
    assert col_a != col_b
    assert col_a.startswith("paper_")


def test_section_detection():
    assert _detect_section("3. Methodology\nWe train a classifier...", "Body") == "3. Methodology"
    assert _detect_section("This continues the previous paragraph.", "Methods") == "Methods"


def test_rrf_fuses_dense_and_sparse():
    d1 = Document(page_content="dense only doc", metadata={"page": 1, "chunk_id": 0})
    shared = Document(page_content="shared important doc", metadata={"page": 2, "chunk_id": 1})
    s1 = Document(page_content="sparse only doc", metadata={"page": 3, "chunk_id": 2})

    fused = reciprocal_rank_fusion([d1, shared], [s1, shared], limit=3)
    assert fused[0].page_content == "shared important doc"
    assert len(fused) == 3


def test_query_expansion():
    expanded = expand_query("clinical contradiction detection")
    assert "medical" in expanded
    assert "discrepancy" in expanded


def test_pydantic_parse_and_fences():
    raw = """```json
    {"answer": "Paper A uses rules.", "contradiction": "YES", "confidence": 0.85, "citations": ["Paper A | Page 1 | Chunk 0"]}
    ```"""
    parsed = parse_debate_response(_strip_json_fences(raw))
    assert parsed.contradiction == "yes"
    assert parsed.confidence == 0.85
    assert parsed.citations == ["Paper A | Page 1 | Chunk 0"]

    nested = '{"answer": "Both compare methods.", "contradiction": "no", "confidence": 0.7, "citations": [["Paper A", "Page 1", "Chunk 0"]]}'
    parsed_nested = parse_debate_response(nested)
    assert parsed_nested.citations == ["Paper A | Page 1 | Chunk 0"]


def test_low_evidence_abstention_without_llm():
    d = [Document(page_content="unrelated text", metadata={"page": 1, "chunk_id": 0})]
    res = process("quantum computing", d, d, scores_a=[-8.5], scores_b=[-9.1])
    assert res["abstained"] is True
    assert res["structured"]["confidence"] == 0.0
    assert res["structured"]["contradiction"] == "unclear"
    fmt = evaluate_format(res["answer"], structured=res["structured"])
    assert fmt["format_ok"] is True


def test_confidence_calibration_bounded():
    conf = calibrate_confidence(0.95, [-5.0], [-5.0])
    assert 0.0 <= conf <= 1.0
    assert conf < 0.5  # weak retrieval lowers overconfident LLM score


def test_summarize_retrieval_low_evidence():
    d = Document(page_content="text", metadata={})
    s = summarize_retrieval([(d, -4.0)], [(d, -3.5)], min_relevance=-2.0)
    assert s["low_evidence"] is True
