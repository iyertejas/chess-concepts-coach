"""Minimal LLM client. Any callable ``prompt -> text`` works wherever an LLM is needed."""

from __future__ import annotations

import os
from typing import Callable

import requests

LLM = Callable[[str], str]

DEFAULT_MODEL = "claude-sonnet-5-5"


class MissingAPIKey(RuntimeError):
    pass


class AnthropicLLM:
    """Client for the Anthropic Messages API (needs ANTHROPIC_API_KEY)."""

    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 max_tokens: int = 512, timeout: float = 60.0):
        self.model = model or os.environ.get("CHESSCOACH_MODEL", DEFAULT_MODEL)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise MissingAPIKey("Set ANTHROPIC_API_KEY to use an LLM.")
        self.max_tokens = max_tokens
        self.timeout = timeout

    def __call__(self, prompt: str) -> str:
        response = requests.post(
            self.url,
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": self.model, "max_tokens": self.max_tokens,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=self.timeout,
        )
        response.raise_for_status()
        blocks = response.json().get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
