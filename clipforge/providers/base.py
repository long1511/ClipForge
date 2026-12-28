"""Common interface for video generation providers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    negative_prompt: str
    aspect_ratio: str  # "16:9" | "9:16"
    duration_s: float
    seed: int


class ProviderError(Exception):
    """Base class. Messages must never contain API keys or request headers."""


class RetryableError(ProviderError):
    """Rate limit, timeout or server error: worth trying again later."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class PermanentError(ProviderError):
    """Bad request or safety filter: the same request will fail again."""


class VideoProvider(Protocol):
    name: str
    model: str
    price_per_second: float

    def clip_seconds(self, requested: float) -> float:
        """Seconds the provider will actually generate (and bill) for a request."""

    async def generate(self, req: GenerationRequest, out_path: Path) -> Path:
        """Write the clip to out_path and return it."""
