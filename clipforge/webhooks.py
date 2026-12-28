"""Signed webhooks for n8n / Make: verify inbound requests, sign outbound callbacks."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from urllib.parse import urlparse

import httpx

log = logging.getLogger("clipforge.webhooks")
TOLERANCE_SECONDS = 300


def sign(secret: str, timestamp: str, body: bytes) -> str:
    mac = hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256)
    return "sha256=" + mac.hexdigest()


def verify(secret: str, timestamp: str | None, signature: str | None, body: bytes,
           now: float | None = None) -> bool:
    if not secret or not timestamp or not signature:
        return False
    try:
        ts = int(timestamp)
    except ValueError:
        return False
    if abs((now or time.time()) - ts) > TOLERANCE_SECONDS:
        return False
    return hmac.compare_digest(sign(secret, timestamp, body), signature)


def callback_allowed(url: str, allowed_hosts: tuple[str, ...]) -> bool:
    """Callbacks go only to hosts on the allowlist (no SSRF into the internal network)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host or host not in allowed_hosts:
        return False
    if parsed.scheme == "https":
        return True
    # Plain http only for local hosts and single-label names (docker compose services like "n8n").
    return parsed.scheme == "http" and (host in ("localhost", "127.0.0.1") or "." not in host)


async def send_callback(http: httpx.AsyncClient, url: str, secret: str, payload: dict,
                        attempts: int = 3, sleep=asyncio.sleep) -> bool:
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    for i in range(attempts):
        ts = str(int(time.time()))
        headers = {"Content-Type": "application/json", "X-ClipForge-Timestamp": ts,
                   "X-ClipForge-Signature": sign(secret, ts, body)}
        try:
            resp = await http.post(url, content=body, headers=headers, follow_redirects=False)
            if resp.status_code < 300:
                return True
            if resp.status_code < 500 and resp.status_code != 429:
                log.warning("callback rejected with HTTP %d, not retrying", resp.status_code)
                return False
        except httpx.HTTPError as exc:
            log.warning("callback attempt %d failed: %s", i + 1, type(exc).__name__)
        await sleep(2 ** i)
    return False
