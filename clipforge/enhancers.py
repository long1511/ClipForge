"""Optional LLM step: rewrite a scene prompt into a richer cinematic prompt.

Claude goes through the official `anthropic` SDK; OpenAI and Gemini through
their REST APIs with httpx. A failed or refused enhancement never fails a job:
the pipeline falls back to the original prompt.
"""
from __future__ import annotations

import os
from typing import Any, Protocol

import httpx

SYSTEM = (
    "You rewrite short scene descriptions into prompts for a text-to-video model. "
    "Keep every character description, name and line of dialogue exactly as given. "
    "Add camera movement, lighting and sound only where it fits the scene. "
    "Answer with the prompt only, at most 120 words, no preamble."
)
MAX_OUTPUT_CHARS = 2000


class EnhanceError(Exception):
    pass


class PromptEnhancer(Protocol):
    name: str

    async def enhance(self, prompt: str) -> str: ...


def _clean(text: str) -> str:
    text = text.strip().strip('"').strip()
    if not text:
        raise EnhanceError("empty enhancement")
    return text[:MAX_OUTPUT_CHARS]


class ClaudeEnhancer:
    name = "claude"

    def __init__(self, client: Any = None, model: str = "claude-opus-5-5"):
        if client is None:
            import anthropic  # imported lazily: only needed when this enhancer is used

            client = anthropic.AsyncAnthropic()
        self.client = client
        self.model = model

    async def enhance(self, prompt: str) -> str:
        resp = await self.client.beta.messages.create(
            model=self.model,
            max_tokens=1024,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise EnhanceError("claude declined to rewrite the prompt")
        return _clean("".join(b.text for b in resp.content if getattr(b, "type", "") == "text"))


class OpenAIEnhancer:
    name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", http: httpx.AsyncClient | None = None,
                 base_url: str = "https://api.openai.com/v1"):
        self._key = api_key
        self.model = model
        self._http = http or httpx.AsyncClient(timeout=60.0)
        self.base_url = base_url.rstrip("/")

    async def enhance(self, prompt: str) -> str:
        resp = await self._http.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self._key}"},
            json={"model": self.model,
                  "messages": [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": prompt}]},
        )
        if resp.status_code >= 400:
            raise EnhanceError(f"openai HTTP {resp.status_code}")
        return _clean(resp.json()["choices"][0]["message"]["content"] or "")


class GeminiEnhancer:
    name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", http: httpx.AsyncClient | None = None,
                 base_url: str = "https://generativelanguage.googleapis.com/v1beta"):
        self._key = api_key
        self.model = model
        self._http = http or httpx.AsyncClient(timeout=60.0)
        self.base_url = base_url.rstrip("/")

    async def enhance(self, prompt: str) -> str:
        resp = await self._http.post(
            f"{self.base_url}/models/{self.model}:generateContent",
            headers={"x-goog-api-key": self._key},
            json={"systemInstruction": {"parts": [{"text": SYSTEM}]},
                  "contents": [{"role": "user", "parts": [{"text": prompt}]}]},
        )
        if resp.status_code >= 400:
            raise EnhanceError(f"gemini HTTP {resp.status_code}")
        candidates = resp.json().get("candidates") or []
        if not candidates:
            raise EnhanceError("gemini returned no candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        return _clean("".join(p.get("text", "") for p in parts))


def build_enhancer(kind: str) -> PromptEnhancer | None:
    if kind in ("", "none"):
        return None
    if kind == "claude":
        return ClaudeEnhancer(model=os.environ.get("CLAUDE_MODEL", "claude-opus-5-5"))
    if kind == "openai":
        return OpenAIEnhancer(os.environ["OPENAI_API_KEY"], os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    if kind == "gemini":
        return GeminiEnhancer(os.environ["GEMINI_API_KEY"], os.environ.get("GEMINI_TEXT_MODEL", "gemini-2.5-flash"))
    raise ValueError(f"unknown PROMPT_ENHANCER {kind!r}")
