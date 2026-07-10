"""LLM-driven structured extraction of the six metadata fields.

All of the actual field identification/understanding is delegated to the
local LLM (see prompts.py + ollama_client.py) - per the assignment's "no
rule-based/regex" constraint. The only post-processing done here is
whitespace trimming of the model's own JSON string values, which is output
hygiene, not extraction logic.
"""
from __future__ import annotations

from .ollama_client import DEFAULT_MODEL, chat_json
from .prompts import FIELDS, SYSTEM_PROMPT, build_user_prompt


def extract_fields(document_text: str, model: str = DEFAULT_MODEL) -> dict:
    user_prompt = build_user_prompt(document_text)
    result = chat_json(SYSTEM_PROMPT, user_prompt, model=model)

    cleaned = {}
    for field in FIELDS:
        value = result.get(field, "")
        cleaned[field] = str(value).strip() if value is not None else ""
    return cleaned
