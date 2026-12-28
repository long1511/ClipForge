"""Job pipeline: prompt -> generate -> QC -> (regenerate) -> render -> export.

Scenes of one job run in parallel, limited by a semaphore and a per-minute
rate limiter. Every generation reserves its estimated cost against the job
budget first, so parallel scenes can never overspend it together.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from . import qc, render
from .config import Settings
from .db import Database
from .enhancers import EnhanceError, PromptEnhancer
from .prompts import (DEFAULT_TEMPLATE, TemplateError, clip_cache_key, enhance_cache_key,
                      render_scene)
from .providers import GenerationRequest, PermanentError, RetryableError, VideoProvider

log = logging.getLogger("clipforge.pipeline")
Sleep = Callable[[float], Awaitable[None]]


class Budget:
    def __init__(self, limit: float):
        self.limit = limit
        self.spent = 0.0
        self.reserved = 0.0
        self._lock = asyncio.Lock()

    async def reserve(self, amount: float) -> bool:
        async with self._lock:
            if self.spent + self.reserved + amount > self.limit + 1e-9:
                return False
            self.reserved += amount
            return True

    async def settle(self, amount: float, charged: bool) -> None:
        async with self._lock:
            self.reserved -= amount
            if charged:
                self.spent += amount


class RateLimiter:
    """Spaces out calls so at most `per_minute` start in any 60 second window."""

    def __init__(self, per_minute: int, sleep: Sleep = asyncio.sleep, clock=time.monotonic):
        self.interval = 60.0 / per_minute if per_minute > 0 else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()
        self._sleep = sleep
        self._clock = clock

    async def acquire(self) -> None:
        if not self.interval:
            return
        async with self._lock:
            now = self._clock()
            wait = self._next - now
            self._next = max(now, self._next) + self.interval
        if wait > 0:
            await self._sleep(wait)


@dataclass
class SceneOutcome:
    scene_id: str
    position: int
    ok: bool
    prompt: str
    path: str | None = None
    has_audio: bool = False
    cost_usd: float = 0.0
    attempts: int = 0
    cached: bool = False
    error: str | None = None
    qc_issues: list[str] = field(default_factory=list)


@dataclass
class Engine:
    settings: Settings
    db: Database
    provider: VideoProvider
    enhancer: PromptEnhancer | None = None
    sleep: Sleep = asyncio.sleep
    on_finished: Callable[[str], Awaitable[None]] | None = None
    limiter: RateLimiter | None = None

    def __post_init__(self) -> None:
        if self.limiter is None:
            self.limiter = RateLimiter(self.settings.requests_per_minute, self.sleep)

    # ---- prompts ----------------------------------------------------------------
    def scene_prompts(self, storyboard: dict) -> list[str]:
        template = DEFAULT_TEMPLATE
        if storyboard.get("template_name"):
            row = self.db.latest_template(storyboard["template_name"])
            if row is None:
                raise TemplateError(f"template {storyboard['template_name']!r} not found")
            template = row["body"]
        ids = sorted({cid for sc in storyboard["scenes"] for cid in sc["character_ids"]})
        characters = self.db.characters_by_ids(ids)
        return [render_scene(template, storyboard, sc, characters) for sc in storyboard["scenes"]]

    async def _enhanced(self, prompt: str) -> str:
        if self.enhancer is None:
            return prompt
        key = enhance_cache_key(f"{self.enhancer.name}:{getattr(self.enhancer, 'model', '')}", prompt)
        cached = self.db.cached_prompt(key)
        if cached:
            return cached
        try:
            better = await self.enhancer.enhance(prompt)
        except (EnhanceError, Exception) as exc:  # noqa: BLE001 - never fail a job here
            log.warning("prompt enhancement failed, using original prompt: %s", type(exc).__name__)
            return prompt
        self.db.put_prompt_cache(key, better)
        return better

    def estimate_cost(self, storyboard: dict) -> float:
        per = self.provider.price_per_second
        return round(sum(per * self.provider.clip_seconds(sc["duration"]) for sc in storyboard["scenes"]), 4)

    # ---- generation -------------------------------------------------------------
    async def _generate_with_retry(self, req: GenerationRequest, out: Path) -> Path:
        attempts = self.settings.max_retries + 1
        for i in range(attempts):
            await self.limiter.acquire()  # type: ignore[union-attr]
            try:
                return await self.provider.generate(req, out)
            except RetryableError as exc:
                if i == attempts - 1:
                    raise
                backoff = min(60.0, 2.0 ** i) + random.uniform(0, 0.5)
                delay = exc.retry_after if exc.retry_after is not None else backoff
                log.info("retryable provider error (%s), retry %d in %.1fs", exc, i + 1, delay)
                await self.sleep(delay)
        raise AssertionError("unreachable")

    async def _scene(self, job_id: str, storyboard: dict, scene: dict, base_prompt: str,
                     budget: Budget, sem: asyncio.Semaphore) -> SceneOutcome:
        s = self.settings
        out = SceneOutcome(scene["id"], scene["position"], ok=False, prompt=base_prompt)
        prompt = await self._enhanced(base_prompt) if storyboard.get("enhance") else base_prompt
        out.prompt = prompt
        expected = min(scene["duration"], self.provider.clip_seconds(scene["duration"]))

        for qc_try in range(s.qc_retries + 1):
            seed = storyboard.get("seed", 0) + qc_try
            key = clip_cache_key(self.provider.name, self.provider.model, prompt,
                                 storyboard.get("negative_prompt", ""), storyboard["aspect_ratio"], seed)
            hit = self.db.cached_clip(key)
            if hit:
                self.db.add_clip(job_id=job_id, scene_id=scene["id"], attempt=qc_try, seed=seed,
                                 cache_key=key, status="cached", path=hit["path"])
                out.ok, out.path, out.has_audio, out.cached = True, hit["path"], bool(hit["has_audio"]), True
                return out

            cost = round(self.provider.price_per_second * self.provider.clip_seconds(scene["duration"]), 4)
            if not await budget.reserve(cost):
                out.error = "budget_exceeded"
                return out
            path = s.clips_dir / f"{key[:24]}.mp4"
            req = GenerationRequest(prompt, storyboard.get("negative_prompt", ""),
                                    storyboard["aspect_ratio"], scene["duration"], seed)
            out.attempts += 1
            try:
                async with sem:
                    await self._generate_with_retry(req, path)
            except (PermanentError, RetryableError) as exc:
                await budget.settle(cost, charged=False)
                self.db.add_clip(job_id=job_id, scene_id=scene["id"], attempt=qc_try, seed=seed,
                                 cache_key=key, status="error", error=str(exc)[:500])
                out.error = f"{'blocked' if isinstance(exc, PermanentError) else 'gave_up'}: {exc}"[:500]
                return out
            await budget.settle(cost, charged=True)
            out.cost_usd += cost

            report = await qc.check_clip(s.ffmpeg, s.ffprobe, path, expected, storyboard["aspect_ratio"])
            self.db.add_clip(job_id=job_id, scene_id=scene["id"], attempt=qc_try, seed=seed,
                             cache_key=key, status="ok" if report.ok else "qc_failed",
                             path=str(path), cost_usd=cost, qc=report.to_dict())
            if report.ok:
                self.db.put_clip_cache(key, str(path), report.has_audio)
                out.ok, out.path, out.has_audio, out.qc_issues = True, str(path), report.has_audio, []
                return out
            out.qc_issues = report.issues
            log.info("scene %s failed QC (%s), regenerating with a new seed", scene["id"], report.issues)

        out.error = "qc_failed: " + "; ".join(out.qc_issues)
        return out

    # ---- job --------------------------------------------------------------------
    async def run_job(self, job_id: str) -> dict:
        job = self.db.job(job_id)
        if job is None:
            raise KeyError(job_id)
        storyboard = self.db.storyboard(job["storyboard_id"])
        self.db.update_job(job_id, status="running", error=None)
        started = time.monotonic()
        try:
            prompts = self.scene_prompts(storyboard)  # type: ignore[arg-type]
        except TemplateError as exc:
            self.db.update_job(job_id, status="failed", error=str(exc))
            return await self._finish(job_id)

        budget = Budget(job["budget_usd"])
        sem = asyncio.Semaphore(self.settings.max_concurrency)
        outcomes = await asyncio.gather(*(
            self._scene(job_id, storyboard, sc, p, budget, sem)  # type: ignore[index]
            for sc, p in zip(storyboard["scenes"], prompts)  # type: ignore[index]
        ))
        outcomes = sorted(outcomes, key=lambda o: o.position)
        report = {
            "scenes": [o.__dict__ for o in outcomes],
            "spent_usd": round(budget.spent, 4),
            "budget_usd": job["budget_usd"],
            "generations": sum(o.attempts for o in outcomes),
            "cache_hits": sum(o.cached for o in outcomes),
        }
        failed = [o for o in outcomes if not o.ok]
        if failed:
            report["seconds"] = round(time.monotonic() - started, 2)
            self.db.update_job(job_id, status="failed", spent_usd=budget.spent, report=report,
                               error=f"{len(failed)} scene(s) failed: {failed[0].error}"[:500])
            return await self._finish(job_id)

        clips = [render.ClipInput(Path(o.path), sc["duration"], o.has_audio, sc.get("dialogue", ""))  # type: ignore[arg-type]
                 for o, sc in zip(outcomes, storyboard["scenes"])]  # type: ignore[index]
        out = self.settings.outputs_dir / f"{job_id}.mp4"
        srt = self.settings.outputs_dir / f"{job_id}.srt"
        try:
            await render.render_final(self.settings.ffmpeg, clips, out, storyboard["aspect_ratio"],  # type: ignore[index]
                                      self.settings.output_height)
            await render.thumbnail(self.settings.ffmpeg, out, out.with_suffix(".jpg"))
        except Exception as exc:  # noqa: BLE001
            self.db.update_job(job_id, status="failed", spent_usd=budget.spent, report=report,
                               error=f"render failed: {exc}"[:500])
            return await self._finish(job_id)
        srt.write_text(render.build_srt(clips), encoding="utf-8")
        report["seconds"] = round(time.monotonic() - started, 2)
        self.db.update_job(job_id, status="done", spent_usd=budget.spent, report=report,
                           output_path=str(out), subtitles_path=str(srt))
        return await self._finish(job_id)

    async def _finish(self, job_id: str) -> dict:
        if self.on_finished:
            try:
                await self.on_finished(job_id)
            except Exception:  # noqa: BLE001 - a callback problem must not change the job result
                log.exception("on_finished hook failed for job %s", job_id)
        return self.db.job(job_id)  # type: ignore[return-value]


class Worker:
    """Background loop that claims queued jobs one at a time."""

    def __init__(self, engine: Engine, idle_sleep: float = 0.2):
        self.engine = engine
        self.idle_sleep = idle_sleep
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()

    def start(self) -> None:
        requeued = self.engine.db.requeue_interrupted()
        if requeued:
            log.info("requeued %d job(s) interrupted by a restart", requeued)
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            await self._task

    async def _loop(self) -> None:
        while not self._stop.is_set():
            job_id = self.engine.db.claim_next_job()
            if job_id is None:
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=self.idle_sleep)
                except asyncio.TimeoutError:
                    pass
                continue
            try:
                await self.engine.run_job(job_id)
            except Exception as exc:  # noqa: BLE001
                log.exception("job %s crashed", job_id)
                self.engine.db.update_job(job_id, status="failed", error=f"crashed: {type(exc).__name__}")
