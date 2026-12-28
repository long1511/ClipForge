"""Offline provider: renders test-pattern clips with ffmpeg.

Lets the whole pipeline (retries, QC, cache, budget, render) run in CI without
an API key. Tests can script failures per scene with `plan`.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from .. import ffmpeg
from .base import GenerationRequest, PermanentError, RetryableError

SIZES = {"16:9": "320x180", "9:16": "180x320"}


class MockProvider:
    name = "mock"
    model = "mock-testsrc"

    def __init__(self, ffmpeg_bin: str = "ffmpeg", price_per_second: float = 0.01,
                 delay: float = 0.0):
        self.ffmpeg_bin = ffmpeg_bin
        self.price_per_second = price_per_second
        self.delay = delay
        # substring of prompt -> list of outcomes consumed in order:
        # "ok" | "black" | "short" | "portrait" | "silent" | "retryable" | "blocked"
        self.plan: dict[str, list[str]] = {}
        self.calls: list[GenerationRequest] = []
        self.in_flight = 0
        self.max_in_flight = 0

    def clip_seconds(self, requested: float) -> float:
        return float(requested)

    def _next_outcome(self, prompt: str) -> str:
        for marker, outcomes in self.plan.items():
            if marker in prompt and outcomes:
                return outcomes.pop(0)
        return "ok"

    async def generate(self, req: GenerationRequest, out_path: Path) -> Path:
        self.calls.append(req)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            outcome = self._next_outcome(req.prompt)
            if outcome == "retryable":
                raise RetryableError("mock 429 rate limited", retry_after=0.0)
            if outcome == "blocked":
                raise PermanentError("mock safety filter blocked the prompt")
            await self._render(req, out_path, outcome)
            return out_path
        finally:
            self.in_flight -= 1

    async def _render(self, req: GenerationRequest, out: Path, outcome: str) -> None:
        size = SIZES["9:16" if outcome == "portrait" else req.aspect_ratio]
        dur = 1.0 if outcome == "short" else req.duration_s
        # Different seeds give visibly different clips, like a real model.
        source = (f"color=c=black:size={size}:rate=24:duration={dur}" if outcome == "black"
                  else f"testsrc2=size={size}:rate=24:duration={dur}")
        cmd = [self.ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "lavfi", "-i", source]
        if outcome != "silent":
            freq = 220 + (req.seed % 10) * 55
            cmd += ["-f", "lavfi", "-i", f"sine=frequency={freq}:duration={dur}"]
        cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
        if outcome != "silent":
            cmd += ["-c:a", "aac", "-shortest"]
        cmd.append(str(out))
        out.parent.mkdir(parents=True, exist_ok=True)
        await ffmpeg.run(cmd, timeout=60)
