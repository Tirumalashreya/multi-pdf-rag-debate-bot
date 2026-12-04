"""Structured Pydantic response generation with low-evidence abstention and retry repair."""

import json
import logging
import math
import os
import re
from typing import Literal

from langchain_ollama import OllamaLLM
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
MIN_RELEVANCE_THRESHOLD = float(os.getenv("MIN_RELEVANCE_THRESHOLD", "-2.0"))


class DebateResponse(BaseModel):
    """Strict output schema for cross-paper comparison responses."""

    answer: str = Field(min_length=15)
    contradiction: Literal["yes", "no", "unclear"] = "unclear"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    citations: list[str] = Field(default_factory=list)


def _get_llm() -> OllamaLLM:
    return OllamaLLM(model=OLLAMA_MODEL, format="json", temperature=0.1)


def _format_chunks(chunks, label: str) -> str:
    formatted = []
    for c in chunks:
        page = c.metadata.get("page", "?")
        chunk_id = c.metadata.get("chunk_id", "?")
        section = c.metadata.get("section", "Body")
        formatted.append(f"[{label} | Page {page} | Chunk {chunk_id} | {section}]\n{c.page_content}")
    return "\n\n".join(formatted)


def _extract_json_str(raw: str) -> str:
    text = (raw or "").strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fenced:
        return fenced.group(1).strip()
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        return text[brace_start : brace_end + 1]
    return text


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(x, 10.0), -10.0)))


def calibrate_confidence(llm_conf: float, scores_a: list[float], scores_b: list[float]) -> float:
    """Blend LLM self-reported confidence with CrossEncoder retrieval relevance."""
    top_scores = [s for s in (max(scores_a, default=-5.0), max(scores_b, default=-5.0))]
    retrieval_conf = sum(_sigmoid(s) for s in top_scores) / len(top_scores)
    blended = 0.55 * retrieval_conf + 0.45 * min(max(llm_conf, 0.0), 1.0)
    return round(blended, 3)


def parse_debate_response(raw_text: str) -> DebateResponse:
    """Parse and Pydantic-validate the LLM JSON output."""
    cleaned = _extract_json_str(raw_text)
    data = json.loads(cleaned)
    if "contradiction" in data:
        val = str(data["contradiction"]).strip().lower()
        data["contradiction"] = val if val in ("yes", "no", "unclear") else "unclear"
    if "citations" in data:
        raw_cites = data["citations"]
        if isinstance(raw_cites, str):
            data["citations"] = [raw_cites]
        elif isinstance(raw_cites, list):
            normalized = []
            for item in raw_cites:
                if isinstance(item, str):
                    normalized.append(item)
                elif isinstance(item, list):
                    normalized.append(" | ".join(str(x).strip("/") for x in item if str(x).strip()))
                elif isinstance(item, dict):
                    normalized.append(" | ".join(f"{k}: {v}" for k, v in item.items()))
                else:
                    normalized.append(str(item))
            data["citations"] = [c for c in normalized if c]
    return DebateResponse(**data)


def format_debate_text(parsed: DebateResponse) -> str:
    """Render a validated DebateResponse into clean readable text."""
    cites = ", ".join(parsed.citations) if parsed.citations else "None cited"
    return (
        f"Answer:\n{parsed.answer}\n\n"
        f"Contradiction: {parsed.contradiction}\n"
        f"Confidence: {parsed.confidence}\n"
        f"Citations: {cites}"
    )


def process(
    query: str,
    chunks_a,
    chunks_b,
    scores_a: list[float] | None = None,
    scores_b: list[float] | None = None,
) -> dict:
    """Generate a grounded comparison using Ollama with abstention and Pydantic validation."""
    top_a = max(scores_a) if scores_a else 0.0
    top_b = max(scores_b) if scores_b else 0.0

    # Pre-LLM abstention guardrail when neither paper has relevant chunks
    if scores_a is not None and scores_b is not None:
        if top_a < MIN_RELEVANCE_THRESHOLD and top_b < MIN_RELEVANCE_THRESHOLD:
            abstain = DebateResponse(
                answer="Not enough evidence in the uploaded papers to answer this question reliably.",
                contradiction="unclear",
                confidence=0.0,
                citations=[],
            )
            return {"answer": format_debate_text(abstain), "structured": abstain.model_dump(), "abstained": True}

    context_a = _format_chunks(chunks_a, "Paper A")
    context_b = _format_chunks(chunks_b, "Paper B")

    base_prompt = f"""You are comparing TWO research papers strictly from the provided excerpts.

Rules:
- Answer the user's Question directly using ONLY facts present in Paper A and Paper B.
- Cite supporting evidence inline using tags like [Paper A | Page X | Chunk Y] or [Paper B | Page X | Chunk Y].
- Do NOT invent details, numbers, or contradictions not supported by the excerpts.
- If the excerpts lack evidence for the question, state "Not enough evidence".

Paper A excerpts:
{context_a}

Paper B excerpts:
{context_b}

Question:
{query}

Return ONLY a flat JSON object with these exact 4 keys (do NOT nest lists inside citations):
{{
  "answer": "A detailed multi-sentence comparison of Paper A and Paper B citing [Paper A | Page X | Chunk Y] and [Paper B | Page X | Chunk Y].",
  "contradiction": "yes" | "no" | "unclear",
  "confidence": 0.75,
  "citations": ["Paper A | Page 1 | Chunk 0", "Paper B | Page 1 | Chunk 2"]
}}
"""

    llm = _get_llm()
    prompt = base_prompt
    last_err = None

    for attempt in range(3):
        try:
            raw = llm.invoke(prompt)
            parsed = parse_debate_response(raw)
            if scores_a is not None and scores_b is not None:
                parsed.confidence = calibrate_confidence(parsed.confidence, scores_a, scores_b)
            return {
                "answer": format_debate_text(parsed),
                "structured": parsed.model_dump(),
                "abstained": False,
            }
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_err = exc
            logger.warning("Structured output validation failed (attempt %d/3): %s", attempt + 1, exc)
            prompt = (
                f"{base_prompt}\n\nPrevious response failed JSON/schema validation ({exc}). "
                "Respond with ONLY valid JSON matching the exact keys."
            )
        except Exception as exc:
            logger.error("LLM invocation error: %s", exc)
            return {
                "answer": f"LLM failed — check Ollama or model '{OLLAMA_MODEL}' ({exc})",
                "structured": None,
                "abstained": False,
            }

    fallback = DebateResponse(
        answer=f"Model returned malformed structured output after 3 attempts ({last_err}).",
        contradiction="unclear",
        confidence=0.0,
        citations=[],
    )
    return {"answer": format_debate_text(fallback), "structured": fallback.model_dump(), "abstained": False}
