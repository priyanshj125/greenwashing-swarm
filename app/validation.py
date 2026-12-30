"""Strict JSON parsing, Pydantic validation, and bounded repair prompt builder."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from app.exceptions import OutputValidationError
from app.schemas import ModelOutput

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def parse_llm_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        raise OutputValidationError("LLM returned empty response.")
    match = _FENCE_RE.search(text)
    if match:
        text = match.group(1)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise OutputValidationError(f"Malformed JSON from model: {exc}") from exc
    if not isinstance(parsed, dict):
        raise OutputValidationError("Model output JSON must be an object.")
    return parsed


def validate_model_output(payload: dict[str, Any]) -> ModelOutput:
    try:
        return ModelOutput.model_validate(payload)
    except ValidationError as exc:
        raise OutputValidationError(f"Schema validation failed: {exc.error_count()} error(s)") from exc


def build_repair_prompt(error_reason: str) -> str:
    return (
        "REPAIR REQUIRED: Your previous response failed strict schema or citation verification.\n"
        f"Error: {error_reason}\n"
        "Return ONLY valid JSON matching the ModelOutput schema with exact verbatim quotes "
        "copied from the provided <doc> chunks and human_review_required=true."
    )
