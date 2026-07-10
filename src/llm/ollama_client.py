"""Thin wrapper around a local Ollama server's chat API."""
from __future__ import annotations

import json

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "mistral"


def chat_json(system_prompt: str, user_prompt: str, model: str = DEFAULT_MODEL, temperature: float = 0.0) -> dict:
    """Send a chat request to Ollama and parse the reply as JSON.

    Uses Ollama's `format: "json"` mode, which constrains sampling to valid
    JSON, so no post-hoc string wrangling is needed to locate the payload.
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "format": "json",
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": 8192},
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=300)
    response.raise_for_status()
    content = response.json()["message"]["content"]
    return json.loads(content)
