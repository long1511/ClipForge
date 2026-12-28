"""Runtime settings, read once from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    api_key: str = ""
    webhook_secret: str = ""
    callback_allowed_hosts: tuple[str, ...] = ()
    provider: str = "mock"  # mock | veo
    gemini_api_key: str = ""
    veo_model: str = "veo-3.0-generate-001"
    veo_price_per_second: float = 0.40
    mock_price_per_second: float = 0.01
    enhancer: str = "none"  # none | claude | openai | gemini
    max_concurrency: int = 3
    requests_per_minute: int = 10
    max_retries: int = 3
    qc_retries: int = 1
    output_height: int = 720

    @property
    def db_path(self) -> Path:
        return self.data_dir / "clipforge.db"

    @property
    def clips_dir(self) -> Path:
        return self.data_dir / "clips"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @classmethod
    def from_env(cls) -> "Settings":
        hosts = tuple(h.strip().lower() for h in _env("CALLBACK_ALLOWED_HOSTS").split(",") if h.strip())
        return cls(
            data_dir=Path(_env("CLIPFORGE_DATA_DIR", "./data")).resolve(),
            ffmpeg=_env("FFMPEG_BIN", "ffmpeg"),
            ffprobe=_env("FFPROBE_BIN", "ffprobe"),
            api_key=_env("CLIPFORGE_API_KEY"),
            webhook_secret=_env("WEBHOOK_SECRET"),
            callback_allowed_hosts=hosts,
            provider=_env("VIDEO_PROVIDER", "mock"),
            gemini_api_key=_env("GEMINI_API_KEY"),
            veo_model=_env("VEO_MODEL", "veo-3.0-generate-001"),
            veo_price_per_second=float(_env("VEO_PRICE_PER_SECOND", "0.40")),
            enhancer=_env("PROMPT_ENHANCER", "none"),
            max_concurrency=int(_env("MAX_CONCURRENCY", "3")),
            requests_per_minute=int(_env("REQUESTS_PER_MINUTE", "10")),
            max_retries=int(_env("MAX_RETRIES", "3")),
            qc_retries=int(_env("QC_RETRIES", "1")),
            output_height=int(_env("OUTPUT_HEIGHT", "720")),
        )

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.clips_dir, self.outputs_dir):
            d.mkdir(parents=True, exist_ok=True)
