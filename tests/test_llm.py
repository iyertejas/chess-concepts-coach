import pytest

from chesscoach import llm as llm_module
from chesscoach.llm import AnthropicLLM, MissingAPIKey


class FakeResponse:
    def __init__(self, status_code, data=None, headers=None):
        self.status_code, self._data, self.headers = status_code, data or {}, headers or {}

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_retries_rate_limits_and_counts_tokens(monkeypatch):
    responses = [FakeResponse(429, headers={"retry-after": "0"}),
                 FakeResponse(200, {"content": [{"type": "text", "text": "hello"}],
                                    "usage": {"input_tokens": 12, "output_tokens": 3}})]
    monkeypatch.setattr(llm_module.requests, "post", lambda *a, **k: responses.pop(0))
    client = AnthropicLLM(api_key="test")
    assert client("hi") == "hello"
    assert (client.input_tokens, client.output_tokens) == (12, 3)


def test_missing_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingAPIKey):
        AnthropicLLM()


def test_thinking_is_switched_off_per_model(monkeypatch):
    sent = []

    def post(url, json, **kwargs):
        sent.append(json)
        return FakeResponse(200, {"content": [{"type": "text", "text": "ok"}]})

    monkeypatch.setattr(llm_module.requests, "post", post)
    AnthropicLLM(model="claude-haiku-5-5", api_key="k")("x")
    AnthropicLLM(model="claude-sonnet-5-5", api_key="k")("x")
    AnthropicLLM(model="claude-sonnet-5-5", api_key="k", thinking=True)("x")
    assert sent[0]["thinking"] == {"type": "disabled"}
    assert sent[1]["thinking"] == {"type": "between_tools"}
    assert "thinking" not in sent[2]


def test_openai_compatible_client_strips_thinking(monkeypatch):
    from chesscoach.llm import OpenAICompatibleLLM

    sent = []

    def post(url, json, headers, **kwargs):
        sent.append((url, json))
        return FakeResponse(200, {"choices": [{"message": {"content": "<think>hmm</think>\nAnswer."}}],
                                  "usage": {"prompt_tokens": 7, "completion_tokens": 2}})

    monkeypatch.setattr(llm_module.requests, "post", post)
    client = OpenAICompatibleLLM("http://localhost:11434/v1/", "qwen2.5:7b-instruct")
    assert client("hi") == "Answer."
    assert sent[0][0] == "http://localhost:11434/v1/chat/completions"
    assert sent[0][1]["model"] == "qwen2.5:7b-instruct"
    assert (client.input_tokens, client.output_tokens) == (7, 2)


def test_make_llm_chooses_backend(monkeypatch):
    from chesscoach.llm import OpenAICompatibleLLM, make_llm

    monkeypatch.delenv("CHESSCOACH_LLM_URL", raising=False)
    assert isinstance(make_llm("claude-haiku-5-5", api_key="k"), AnthropicLLM)
    assert isinstance(make_llm("qwen", llm_url="http://x/v1"), OpenAICompatibleLLM)
    monkeypatch.setenv("CHESSCOACH_LLM_URL", "http://y/v1")
    assert isinstance(make_llm("qwen"), OpenAICompatibleLLM)


def test_cli_requires_model_with_llm_url(tmp_path, capsys):
    from chesscoach.cli import main

    src = tmp_path / "c.jsonl"
    src.write_text("")
    assert main(["extract", str(src), str(tmp_path / "o.jsonl"), "--llm-url", "http://x/v1"]) == 2
    assert "--model" in capsys.readouterr().err
