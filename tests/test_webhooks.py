import asyncio

import httpx
import pytest

from clipforge import webhooks

HOSTS = ("hooks.example.com", "n8n", "localhost")


@pytest.mark.parametrize("url, ok", [
    ("https://hooks.example.com/x", True),
    ("http://hooks.example.com/x", False),     # public host needs https
    ("http://n8n:5678/webhook/done", True),    # compose service name
    ("http://localhost:5678/x", True),
    ("https://evil.example/x", False),
    ("https://hooks.example.com.evil.example/x", False),
    ("ftp://n8n/x", False),
    ("not a url", False),
])
def test_callback_allowlist(url, ok):
    assert webhooks.callback_allowed(url, HOSTS) is ok


def test_verify_rejects_missing_and_malformed_headers():
    body = b"{}"
    assert not webhooks.verify("s", None, "sha256=x", body)
    assert not webhooks.verify("s", "abc", "sha256=x", body)
    assert not webhooks.verify("", "1", webhooks.sign("", "1", body), body)
    assert webhooks.verify("s", "1000", webhooks.sign("s", "1000", body), body, now=1100)
    assert not webhooks.verify("s", "1000", webhooks.sign("s", "1000", body), body, now=1400)


def test_send_callback_retries_server_errors_but_not_client_errors():
    statuses = iter([503, 500, 200])
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(next(statuses))

    async def no_sleep(_):
        return None

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(webhooks.send_callback(http, "https://h/x", "s", {"a": 1}, sleep=no_sleep))
    assert len(calls) == 3

    calls.clear()
    http4 = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: calls.append(r) or httpx.Response(404)))
    assert not asyncio.run(webhooks.send_callback(http4, "https://h/x", "s", {"a": 1}, sleep=no_sleep))
    assert len(calls) == 1
