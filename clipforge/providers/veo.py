"""Veo 3 through the Gemini API (long-running operation: submit, poll, download).

Endpoint shapes follow the public Gemini API docs for `predictLongRunning`.
The tests run this adapter against recorded-style responses via
httpx.MockTransport; a real run needs GEMINI_API_KEY and is billed by Google.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .base import GenerationRequest, PermanentError, RetryableError

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
# google.rpc.Code values that are worth retrying: DEADLINE_EXCEEDED, RESOURCE_EXHAUSTED,
# INTERNAL, UNAVAILABLE
RETRYABLE_RPC = {4, 8, 13, 14}


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("retry-after")
    try:
        return float(value) if value else None
    except ValueError:
        return None


def _raise_for(resp: httpx.Response, what: str) -> None:
    if resp.status_code < 400:
        return
    try:
        message = resp.json().get("error", {}).get("message", "")
    except ValueError:
        message = ""
    text = f"veo {what} failed: HTTP {resp.status_code} {message[:200]}".strip()
    if resp.status_code in RETRYABLE_STATUS:
        raise RetryableError(text, retry_after=_retry_after(resp))
    raise PermanentError(text)


class VeoProvider:
    name = "veo"
    CLIP_SECONDS = 8.0  # Veo 3 returns fixed-length 8 second clips

    def __init__(self, api_key: str, model: str = "veo-3.0-generate-001",
                 price_per_second: float = 0.40, http: httpx.AsyncClient | None = None,
                 poll_interval: float = 10.0, timeout: float = 600.0, base_url: str = BASE_URL):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for the veo provider")
        self._key = api_key
        self.model = model
        self.price_per_second = price_per_second
        self._http = http or httpx.AsyncClient(timeout=60.0)
        self.poll_interval = poll_interval
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")

    def clip_seconds(self, requested: float) -> float:
        return self.CLIP_SECONDS

    @property
    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self._key}

    async def generate(self, req: GenerationRequest, out_path: Path) -> Path:
        params: dict = {"aspectRatio": req.aspect_ratio}
        if req.negative_prompt:
            params["negativePrompt"] = req.negative_prompt
        if req.seed:
            params["seed"] = req.seed
        body = {"instances": [{"prompt": req.prompt}], "parameters": params}
        try:
            resp = await self._http.post(f"{self.base_url}/models/{self.model}:predictLongRunning",
                                         json=body, headers=self._headers)
            _raise_for(resp, "submit")
            op_name = resp.json()["name"]
            op = await self._wait(op_name)
            uri = self._video_uri(op)
            await self._download(uri, out_path)
        except httpx.TimeoutException as exc:
            raise RetryableError("veo request timed out") from exc
        except httpx.TransportError as exc:
            raise RetryableError(f"veo network error: {type(exc).__name__}") from exc
        return out_path

    async def _wait(self, op_name: str) -> dict:
        deadline = time.monotonic() + self.timeout
        while True:
            resp = await self._http.get(f"{self.base_url}/{op_name}", headers=self._headers)
            _raise_for(resp, "poll")
            op = resp.json()
            if op.get("done"):
                return op
            if time.monotonic() > deadline:
                raise RetryableError(f"veo operation not done after {self.timeout:.0f}s")
            await asyncio.sleep(self.poll_interval)

    @staticmethod
    def _video_uri(op: dict) -> str:
        if "error" in op:
            err = op["error"]
            text = f"veo operation error {err.get('code')}: {str(err.get('message', ''))[:200]}"
            if err.get("code") in RETRYABLE_RPC:
                raise RetryableError(text)
            raise PermanentError(text)
        result = op.get("response", {}).get("generateVideoResponse", {})
        samples = result.get("generatedSamples") or []
        if not samples:
            reasons = result.get("raiMediaFilteredReasons") or ["no video returned"]
            raise PermanentError("veo filtered the request: " + "; ".join(map(str, reasons))[:300])
        uri = samples[0].get("video", {}).get("uri")
        if not uri:
            raise PermanentError("veo response has no video uri")
        return uri

    async def _download(self, uri: str, out_path: Path) -> None:
        host = (urlparse(uri).hostname or "").lower()
        if urlparse(uri).scheme != "https":
            raise PermanentError("veo returned a non-https download uri")
        # Only send the API key to Google hosts, never to whatever host a response names.
        headers = self._headers if host.endswith(".googleapis.com") else {}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".part")
        async with self._http.stream("GET", uri, headers=headers, follow_redirects=True) as resp:
            if resp.status_code >= 400:
                await resp.aread()
                _raise_for(resp, "download")
            with tmp.open("wb") as fh:
                async for chunk in resp.aiter_bytes():
                    fh.write(chunk)
        tmp.replace(out_path)
