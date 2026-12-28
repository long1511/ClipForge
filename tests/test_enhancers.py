import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from clipforge.enhancers import ClaudeEnhancer, EnhanceError, GeminiEnhancer, OpenAIEnhancer


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def fake_claude(stop_reason="end_turn", text="A rainy alley, slow dolly in."):
    msgs = FakeMessages(SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)]))
    return SimpleNamespace(beta=SimpleNamespace(messages=msgs)), msgs


def test_claude_request_shape_and_text_extraction():
    client, msgs = fake_claude()
    out = asyncio.run(ClaudeEnhancer(client=client).enhance("Mai runs in the rain"))
    assert out == "A rainy alley, slow dolly in."
    kw = msgs.kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert kw["messages"] == [{"role": "user", "content": "Mai runs in the rain"}]
    assert kw["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in kw["betas"]
    assert "temperature" not in kw and "thinking" not in kw


def test_claude_refusal_raises():
    client, _ = fake_claude(stop_reason="refusal", text="")
    with pytest.raises(EnhanceError):
        asyncio.run(ClaudeEnhancer(client=client).enhance("x"))


def test_openai_and_gemini_rest_calls():
    seen = []

    def handler(req: httpx.Request):
        seen.append(req)
        if "openai" in req.url.host:
            return httpx.Response(200, json={"choices": [{"message": {"content": "  \"OpenAI prompt\" "}}]})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "Gemini "}, {"text": "prompt"}]}}]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(OpenAIEnhancer("sk-1", http=http).enhance("p")) == "OpenAI prompt"
    assert asyncio.run(GeminiEnhancer("g-1", http=http).enhance("p")) == "Gemini prompt"
    assert seen[0].headers["authorization"] == "Bearer sk-1"
    assert seen[1].headers["x-goog-api-key"] == "g-1"
    assert json.loads(seen[1].content)["contents"][0]["parts"][0]["text"] == "p"


def test_rest_enhancer_errors():
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(EnhanceError):
        asyncio.run(OpenAIEnhancer("k", http=http).enhance("p"))
    empty = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"candidates": []})))
    with pytest.raises(EnhanceError):
        asyncio.run(GeminiEnhancer("k", http=empty).enhance("p"))
