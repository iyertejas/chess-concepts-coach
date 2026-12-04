"""Minimal LLM client. Any callable ``prompt -> text`` works wherever an LLM is needed."""

from __future__ import annotations

import os
import re
import time
from typing import Callable

import requests

LLM = Callable[[str], str]

DEFAULT_MODEL = "claude-sonnet-5-5"

# Status codes worth retrying: rate limit, overloaded, transient server errors.
_RETRY_STATUS = {429, 500, 502, 503, 529}


class MissingAPIKey(RuntimeError):
    pass


def thinking_off(model: str) -> dict | None:
    """Request field that turns off up-front thinking, which otherwise uses up ``max_tokens``.

    Haiku 5.5 accepts ``disabled``; Sonnet 5.5 rejects it and takes ``between_tools`` instead
    (without tools the reply is then plain text).
    """
    if "haiku" in model:
        return {"type": "disabled"}
    if "sonnet" in model:
        return {"type": "between_tools"}
    return None


class AnthropicLLM:
    """Client for the Anthropic Messages API (needs ANTHROPIC_API_KEY).

    Retries rate-limit and server errors with exponential backoff, and counts the tokens used
    in ``input_tokens`` and ``output_tokens``.
    """

    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 max_tokens: int = 1024, timeout: float = 60.0, max_retries: int = 5, thinking: bool = False):
        self.model = model or os.environ.get("CHESSCOACH_MODEL", DEFAULT_MODEL)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise MissingAPIKey("Set ANTHROPIC_API_KEY to use an LLM.")
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.thinking = thinking
        self.input_tokens = 0
        self.output_tokens = 0

    def __call__(self, prompt: str) -> str:
        payload = {"model": self.model, "max_tokens": self.max_tokens,
                   "messages": [{"role": "user", "content": prompt}]}
        if not self.thinking and (off := thinking_off(self.model)) is not None:
            payload["thinking"] = off
        for attempt in range(self.max_retries + 1):
            response = requests.post(
                self.url,
                headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                         "content-type": "application/json"},
                json=payload,
                timeout=self.timeout,
            )
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                retry_after = response.headers.get("retry-after")
                time.sleep(float(retry_after) if retry_after else 2.0 * 2 ** attempt)
                continue
            response.raise_for_status()
            data = response.json()
            usage = data.get("usage", {})
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0)
            return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        raise RuntimeError("unreachable")


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class OpenAICompatibleLLM:
    """Client for any server with the OpenAI chat-completions interface.

    That covers open-weight models served locally or on a GPU by Ollama
    (``http://localhost:11434/v1``), llama.cpp's server, vLLM and LM Studio. Reasoning
    models' ``<think>...</think>`` sections are removed from the reply.
    """

    def __init__(self, base_url: str, model: str, api_key: str | None = None, max_tokens: int = 1024,
                 timeout: float = 120.0, max_retries: int = 3, temperature: float = 0.2):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key or os.environ.get("CHESSCOACH_LLM_API_KEY", "none")
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self.input_tokens = 0
        self.output_tokens = 0

    def __call__(self, prompt: str) -> str:
        payload = {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                   "messages": [{"role": "user", "content": prompt}]}
        for attempt in range(self.max_retries + 1):
            response = requests.post(self.url, headers={"Authorization": f"Bearer {self.api_key}"},
                                     json=payload, timeout=self.timeout)
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                time.sleep(2.0 * 2 ** attempt)
                continue
            response.raise_for_status()
            data = response.json()
            usage = data.get("usage") or {}
            self.input_tokens += usage.get("prompt_tokens", 0)
            self.output_tokens += usage.get("completion_tokens", 0)
            text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            return _THINK.sub("", text).strip()
        raise RuntimeError("unreachable")


def make_llm(model: str, llm_url: str | None = None, **kwargs) -> LLM:
    """An open-model client if ``llm_url`` (or $CHESSCOACH_LLM_URL) is set, otherwise the Anthropic API."""
    url = llm_url or os.environ.get("CHESSCOACH_LLM_URL")
    if url:
        return OpenAICompatibleLLM(url, model, **kwargs)
    return AnthropicLLM(model=model, **kwargs)
