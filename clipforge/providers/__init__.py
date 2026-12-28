from __future__ import annotations

from ..config import Settings
from .base import GenerationRequest, PermanentError, ProviderError, RetryableError, VideoProvider
from .mock import MockProvider
from .veo import VeoProvider

__all__ = ["GenerationRequest", "PermanentError", "ProviderError", "RetryableError",
           "VideoProvider", "MockProvider", "VeoProvider", "build_provider"]


def build_provider(settings: Settings) -> VideoProvider:
    if settings.provider == "mock":
        return MockProvider(settings.ffmpeg, settings.mock_price_per_second)
    if settings.provider == "veo":
        return VeoProvider(settings.gemini_api_key, settings.veo_model, settings.veo_price_per_second)
    raise ValueError(f"unknown VIDEO_PROVIDER {settings.provider!r}")
