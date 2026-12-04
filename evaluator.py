"""Online and offline RAG evaluation helpers (Gemini Flash + local CrossEncoder fallback)."""

import json
import os
import re
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from models import get_reranker

load_dotenv()


class EvalResult(BaseModel):
    """Structured schema for groundedness and hallucination evaluation."""

    grounded: Literal["yes", "no"] = "no"
    hallucination: Literal["yes", "no"] = "yes"
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    method: str = "gemini"
    parse_ok: bool = True


def _strip_json_fences(raw_text: str) -> str:
    text = (raw_text or "").strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        return match.group(1).strip()
    return text


def evaluate_format(answer: str, structured: dict | None = None) -> dict:
    """Validate that the comparison output satisfies the required structure."""
    if structured is not None:
        has_ans = bool((structured.get("answer") or "").strip())
        has_contra = structured.get("contradiction") in ("yes", "no", "unclear")
        conf = structured.get("confidence")
        has_conf = isinstance(conf, (int, float)) and 0.0 <= float(conf) <= 1.0
        has_cites = isinstance(structured.get("citations"), list)
        return {
            "format_ok": has_ans and has_contra and has_conf,
            "has_answer": has_ans,
            "has_contradiction": has_contra,
            "has_confidence": has_conf,
            "has_citations": has_cites,
        }

    text = (answer or "").lower()
    has_answer = "answer:" in text
    has_contradiction = "contradiction:" in text
    has_confidence = "confidence:" in text
    is_error = "llm failed" in text or not text.strip()
    return {
        "format_ok": has_answer and has_contradiction and has_confidence and not is_error,
        "has_answer": has_answer,
        "has_contradiction": has_contradiction,
        "has_confidence": has_confidence,
        "has_citations": "citations:" in text,
    }


def summarize_retrieval(scored_a, scored_b, min_relevance: float = -2.0) -> dict:
    """Summarize CrossEncoder reranker scores for both papers."""
    scores_a = [s for _, s in scored_a]
    scores_b = [s for _, s in scored_b]
    top_a = max(scores_a) if scores_a else -99.0
    top_b = max(scores_b) if scores_b else -99.0
    mean_a = sum(scores_a) / len(scores_a) if scores_a else -99.0
    mean_b = sum(scores_b) / len(scores_b) if scores_b else -99.0
    return {
        "paper_a_top_score": round(top_a, 3),
        "paper_a_mean_score": round(mean_a, 3),
        "paper_b_top_score": round(top_b, 3),
        "paper_b_mean_score": round(mean_b, 3),
        "low_evidence": top_a < min_relevance and top_b < min_relevance,
    }


def _local_groundedness_eval(answer: str, chunks) -> dict:
    """Deterministic local faithfulness scorer using CrossEncoder sentence-to-chunk support."""
    body = answer or ""
    if "not enough evidence" in body.lower():
        return EvalResult(
            grounded="yes",
            hallucination="no",
            score=1.0,
            reason="Abstained safely due to insufficient retrieved evidence.",
            method="local_crossencoder",
            parse_ok=True,
        ).model_dump()

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", body)
        if len(s.strip()) > 20 and not s.strip().lower().startswith(("contradiction:", "confidence:", "citations:"))
    ]
    if not sentences or not chunks:
        return EvalResult(
            grounded="no",
            hallucination="yes",
            score=0.0,
            reason="No factual claims or chunks available for groundedness check.",
            method="local_crossencoder",
            parse_ok=True,
        ).model_dump()

    reranker = get_reranker()
    supported = 0
    for sent in sentences[:8]:
        pairs = [(sent, c.page_content) for c in chunks]
        best_logit = float(max(reranker.predict(pairs)))
        if best_logit > -2.5:
            supported += 1

    ratio = round(supported / len(sentences[:8]), 3)
    is_grounded = ratio >= 0.6
    return EvalResult(
        grounded="yes" if is_grounded else "no",
        hallucination="no" if is_grounded else "yes",
        score=ratio,
        reason=f"Local CrossEncoder check: {supported}/{len(sentences[:8])} claims supported by chunks.",
        method="local_crossencoder",
        parse_ok=True,
    ).model_dump()


def evaluate_answer(answer: str, chunks) -> dict:
    """Evaluate answer groundedness using Gemini Flash when configured, else local CrossEncoder."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return _local_groundedness_eval(answer, chunks)

    context = "\n\n".join([c.page_content for c in chunks])

    prompt = f"""
You are a strict RAG faithfulness evaluator.
Check whether the Answer is strictly supported by the retrieved Context.

Answer:
{answer}

Context:
{context}

Return ONLY valid JSON:
{{
  "grounded": "yes" or "no",
  "hallucination": "yes" or "no",
  "score": float between 0.0 and 1.0,
  "reason": "short explanation"
}}
"""

    try:
        client = genai.Client(api_key=api_key)
        res = client.models.generate_content(
            model="models/gemini-flash-latest",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        cleaned = _strip_json_fences(res.text)
        data = json.loads(cleaned)
        if "grounded" in data:
            data["grounded"] = str(data["grounded"]).strip().lower()
        if "hallucination" in data:
            data["hallucination"] = str(data["hallucination"]).strip().lower()
        validated = EvalResult(**data, method="gemini", parse_ok=True)
        return validated.model_dump()
    except Exception as exc:
        local = _local_groundedness_eval(answer, chunks)
        local["reason"] = f"{local['reason']} (Gemini unavailable: {str(exc)[:80]})"
        return local
