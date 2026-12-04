"""Standalone passage-level contradiction detector with Pydantic validation."""

import json
import os
from typing import Literal

from langchain_ollama import OllamaLLM
from pydantic import BaseModel, Field

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")


class ContradictionResult(BaseModel):
    contradiction: Literal["yes", "no", "unclear"] = "unclear"
    explanation: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


def detect_contradiction(docA: str, docB: str) -> dict:
    """Compare two passages and return a Pydantic-validated contradiction assessment."""
    llm = OllamaLLM(model=OLLAMA_MODEL, format="json", temperature=0.0)
    prompt = f"""You are an expert in contradiction detection.
Compare the two passages carefully.

Passage A:
{docA}

Passage B:
{docB}

Return ONLY valid JSON:
{{
  "contradiction": "yes" | "no" | "unclear",
  "explanation": "short explanation",
  "confidence": float between 0.0 and 1.0
}}
"""
    try:
        raw = llm.invoke(prompt)
        data = json.loads(raw)
        if "contradiction" in data:
            val = str(data["contradiction"]).strip().lower()
            data["contradiction"] = val if val in ("yes", "no", "unclear") else "unclear"
        return ContradictionResult(**data).model_dump()
    except Exception as exc:
        return ContradictionResult(
            contradiction="unclear",
            explanation=f"Detection failed: {exc}",
            confidence=0.0,
        ).model_dump()
