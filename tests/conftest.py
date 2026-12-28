import asyncio
import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from clipforge.config import Settings
from clipforge.db import Database
from clipforge.pipeline import Engine, RateLimiter
from clipforge.providers import MockProvider

FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE_BIN", "ffprobe")
HAS_FFMPEG = bool(shutil.which(FFMPEG) and shutil.which(FFPROBE))
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


class FakeSleep:
    def __init__(self):
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)
        await asyncio.sleep(0)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(data_dir=tmp_path / "data", ffmpeg=FFMPEG, ffprobe=FFPROBE, api_key="test-key",
                 webhook_secret="hook-secret", callback_allowed_hosts=("hooks.example.com",),
                 max_concurrency=2, requests_per_minute=0, max_retries=2, qc_retries=1,
                 output_height=180)
    s.ensure_dirs()
    return s


@pytest.fixture
def db(settings):
    d = Database(settings.db_path)
    yield d
    d.close()


@pytest.fixture
def provider(settings):
    return MockProvider(settings.ffmpeg, price_per_second=0.10)


@pytest.fixture
def sleep():
    return FakeSleep()


@pytest.fixture
def engine(settings, db, provider, sleep):
    return Engine(settings, db, provider, sleep=sleep, limiter=RateLimiter(0, sleep))


def make_storyboard(db: Database, scenes: int = 2, duration: float = 1.5, **extra) -> str:
    mai = db.one("SELECT * FROM characters WHERE name = 'Mai'") or db.add_character(
        "Mai", "a young woman with short black hair and a red raincoat")
    data = {"title": "t", "style": "cinematic", "aspect_ratio": "16:9", "negative_prompt": "",
            "seed": 0, **extra}
    rows = [{"action": f"scene-{i} Mai walks", "camera": "wide shot", "duration": duration,
             "character_ids": [mai["id"]]} for i in range(scenes)]
    return db.add_storyboard(data, rows)


def with_settings(engine: Engine, **changes) -> Engine:
    engine.settings = replace(engine.settings, **changes)
    return engine
