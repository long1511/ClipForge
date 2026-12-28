import asyncio
from pathlib import Path

import pytest

from clipforge.pipeline import Budget, Engine, RateLimiter

from .conftest import make_storyboard, needs_ffmpeg, with_settings

pytestmark = needs_ffmpeg


def run(engine: Engine, sid: str, budget: float = 5.0) -> dict:
    jid = engine.db.add_job(sid, budget, None)
    return asyncio.run(engine.run_job(jid))


def test_happy_path_renders_video_subtitles_and_report(engine, db, provider):
    sid = make_storyboard(db, scenes=2)
    db.execute("UPDATE scenes SET dialogue = 'Hello' WHERE position = 1")
    job = run(engine, sid)
    assert job["status"] == "done", job["error"]
    assert Path(job["output_path"]).is_file() and Path(job["output_path"]).with_suffix(".jpg").is_file()
    assert "Hello" in Path(job["subtitles_path"]).read_text(encoding="utf-8")
    assert len(provider.calls) == 2
    assert job["spent_usd"] == pytest.approx(2 * 1.5 * 0.10)
    assert job["report"]["generations"] == 2 and job["report"]["cache_hits"] == 0


def test_rate_limit_error_is_retried_with_backoff(engine, db, provider, sleep):
    sid = make_storyboard(db, scenes=1)
    provider.plan = {"scene-0": ["retryable", "retryable", "ok"]}
    job = run(engine, sid)
    assert job["status"] == "done"
    assert len(provider.calls) == 3
    assert sleep.calls == [0.0, 0.0]  # provider's retry_after wins over computed backoff
    assert job["spent_usd"] == pytest.approx(0.15)  # failed submits are not charged


def test_gives_up_after_max_retries(engine, db, provider):
    sid = make_storyboard(db, scenes=1)
    provider.plan = {"scene-0": ["retryable"] * 10}
    job = run(engine, sid)
    assert job["status"] == "failed" and "gave_up" in job["error"]
    assert len(provider.calls) == engine.settings.max_retries + 1
    assert job["spent_usd"] == 0


def test_qc_failure_regenerates_with_new_seed(engine, db, provider):
    sid = make_storyboard(db, scenes=1)
    provider.plan = {"scene-0": ["black", "ok"]}
    job = run(engine, sid)
    assert job["status"] == "done"
    assert [c.seed for c in provider.calls] == [0, 1]
    clips = db.clips_for_job(job["id"])
    assert [c["status"] for c in clips] == ["qc_failed", "ok"]
    assert job["spent_usd"] == pytest.approx(0.30)  # the black clip was still billed


def test_qc_failing_every_time_fails_the_job(engine, db, provider):
    sid = make_storyboard(db, scenes=1)
    provider.plan = {"scene-0": ["black", "black"]}
    job = run(engine, sid)
    assert job["status"] == "failed" and "qc_failed" in job["error"]
    assert job["output_path"] is None


def test_safety_block_is_not_retried(engine, db, provider):
    sid = make_storyboard(db, scenes=2)
    provider.plan = {"scene-1": ["blocked"]}
    job = run(engine, sid)
    assert job["status"] == "failed" and "blocked" in job["error"]
    assert sum("scene-1" in c.prompt for c in provider.calls) == 1


def test_budget_stops_generation_before_overspending(engine, db, provider):
    sid = make_storyboard(db, scenes=4, duration=2.0)  # 0.20 per scene
    job = run(engine, sid, budget=0.45)
    assert job["status"] == "failed"
    assert len(provider.calls) == 2
    assert job["spent_usd"] <= 0.45
    errors = [s["error"] for s in job["report"]["scenes"]]
    assert errors.count("budget_exceeded") == 2


def test_second_run_reuses_cached_clips_for_free(engine, db, provider):
    sid = make_storyboard(db, scenes=2)
    assert run(engine, sid)["status"] == "done"
    again = run(engine, make_storyboard(db, scenes=2))  # same prompts, same seed
    assert again["status"] == "done"
    assert len(provider.calls) == 2
    assert again["spent_usd"] == 0 and again["report"]["cache_hits"] == 2


def test_scenes_run_in_parallel_up_to_the_limit(engine, db, provider):
    provider.delay = 0.2
    with_settings(engine, max_concurrency=2)
    job = run(engine, make_storyboard(db, scenes=5, duration=1.0))
    assert job["status"] == "done"
    assert provider.max_in_flight == 2


def test_enhancer_result_is_cached_and_failure_falls_back(engine, db, provider):
    class Enhancer:
        name, model, calls = "fake", "v1", 0

        async def enhance(self, prompt):
            Enhancer.calls += 1
            if "scene-1" in prompt:
                raise RuntimeError("provider down")
            return "ENHANCED " + prompt

    engine.enhancer = Enhancer()
    sid = make_storyboard(db, scenes=2, enhance=True)
    job = run(engine, sid)
    assert job["status"] == "done"
    prompts = sorted(c.prompt for c in provider.calls)
    assert prompts[0].startswith("ENHANCED ") and not prompts[1].startswith("ENHANCED ")
    run(engine, make_storyboard(db, scenes=2, enhance=True))
    assert Enhancer.calls == 3  # scene-0 came from the prompt cache the second time


def test_budget_reservations_are_atomic():
    async def scenario():
        b = Budget(1.0)
        results = await asyncio.gather(*(b.reserve(0.3) for _ in range(5)))
        return results, b

    results, b = asyncio.run(scenario())
    assert results.count(True) == 3 and b.reserved == pytest.approx(0.9)


def test_rate_limiter_spaces_out_calls():
    waits = []

    async def fake_sleep(s):
        waits.append(round(s, 2))

    async def scenario():
        rl = RateLimiter(per_minute=30, sleep=fake_sleep, clock=lambda: 100.0)
        for _ in range(3):
            await rl.acquire()

    asyncio.run(scenario())
    assert waits == [2.0, 4.0]
