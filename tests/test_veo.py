"""Veo adapter against a fake Gemini API (httpx.MockTransport)."""
import asyncio
import json

import httpx
import pytest

from clipforge.providers import GenerationRequest, PermanentError, RetryableError, VeoProvider

KEY = "AIza-test-key"
OP = "models/veo-3.0-generate-001/operations/op123"
REQ = GenerationRequest("a cat surfing", "blurry", "9:16", 8, 7)


def provider(handler):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return VeoProvider(KEY, http=http, poll_interval=0, timeout=5)


def test_submit_poll_download(tmp_path):
    seen = []
    polls = {"n": 0}

    def handler(req: httpx.Request):
        seen.append(req)
        if req.method == "POST":
            return httpx.Response(200, json={"name": OP})
        if req.url.path.endswith("op123"):
            polls["n"] += 1
            if polls["n"] < 3:
                return httpx.Response(200, json={"name": OP, "done": False})
            return httpx.Response(200, json={"name": OP, "done": True, "response": {"generateVideoResponse": {
                "generatedSamples": [{"video": {"uri": "https://generativelanguage.googleapis.com/v1beta/files/f1:download?alt=media"}}]}}})
        return httpx.Response(200, content=b"MP4DATA")

    out = asyncio.run(provider(handler).generate(REQ, tmp_path / "clip.mp4"))
    assert out.read_bytes() == b"MP4DATA"
    submit = seen[0]
    assert submit.url.path.endswith("/models/veo-3.0-generate-001:predictLongRunning")
    assert json.loads(submit.content) == {"instances": [{"prompt": "a cat surfing"}],
                                          "parameters": {"aspectRatio": "9:16", "negativePrompt": "blurry", "seed": 7}}
    assert all(r.headers["x-goog-api-key"] == KEY for r in seen)
    assert KEY not in str(submit.url)  # key goes in a header, never the URL
    assert polls["n"] == 3


def test_api_key_is_not_sent_to_other_download_hosts(tmp_path):
    seen = []

    def handler(req):
        seen.append(req)
        if req.method == "POST":
            return httpx.Response(200, json={"name": OP})
        if "op123" in req.url.path:
            return httpx.Response(200, json={"done": True, "response": {"generateVideoResponse": {
                "generatedSamples": [{"video": {"uri": "https://cdn.attacker.example/v.mp4"}}]}}})
        return httpx.Response(200, content=b"x")

    asyncio.run(provider(handler).generate(REQ, tmp_path / "c.mp4"))
    assert "x-goog-api-key" not in seen[-1].headers


@pytest.mark.parametrize("status, exc", [(429, RetryableError), (503, RetryableError),
                                         (400, PermanentError), (403, PermanentError)])
def test_http_errors_are_classified(tmp_path, status, exc):
    def handler(req):
        return httpx.Response(status, headers={"retry-after": "12"},
                              json={"error": {"message": "nope"}})

    with pytest.raises(exc) as info:
        asyncio.run(provider(handler).generate(REQ, tmp_path / "c.mp4"))
    assert KEY not in str(info.value)
    if status == 429:
        assert info.value.retry_after == 12.0


def test_safety_filtered_response_is_permanent(tmp_path):
    def handler(req):
        if req.method == "POST":
            return httpx.Response(200, json={"name": OP})
        return httpx.Response(200, json={"done": True, "response": {"generateVideoResponse": {
            "raiMediaFilteredCount": 1, "raiMediaFilteredReasons": ["violates usage guidelines"]}}})

    with pytest.raises(PermanentError, match="filtered"):
        asyncio.run(provider(handler).generate(REQ, tmp_path / "c.mp4"))


def test_operation_error_codes(tmp_path):
    def make(code):
        def handler(req):
            if req.method == "POST":
                return httpx.Response(200, json={"name": OP})
            return httpx.Response(200, json={"done": True, "error": {"code": code, "message": "x"}})
        return handler

    with pytest.raises(RetryableError):
        asyncio.run(provider(make(14)).generate(REQ, tmp_path / "a.mp4"))
    with pytest.raises(PermanentError):
        asyncio.run(provider(make(3)).generate(REQ, tmp_path / "b.mp4"))


def test_network_error_is_retryable(tmp_path):
    def handler(req):
        raise httpx.ConnectError("boom")

    with pytest.raises(RetryableError, match="network"):
        asyncio.run(provider(handler).generate(REQ, tmp_path / "c.mp4"))


def test_veo_clip_length_drives_cost():
    p = VeoProvider(KEY, price_per_second=0.4)
    assert p.clip_seconds(3) == 8.0


def test_missing_key_is_rejected():
    with pytest.raises(ValueError):
        VeoProvider("")
