"""Automatic quality check for a generated clip (ffprobe + ffmpeg blackdetect)."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import ffmpeg

BLACK_RE = re.compile(r"black_duration:\s*([0-9.]+)")


@dataclass
class QCReport:
    ok: bool
    duration: float = 0.0
    width: int = 0
    height: int = 0
    has_audio: bool = False
    black_ratio: float = 0.0
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


async def probe(ffprobe_bin: str, path: Path) -> dict:
    proc = await ffmpeg.run([ffprobe_bin, "-v", "error", "-print_format", "json",
                             "-show_format", "-show_streams", str(path)], timeout=60)
    return json.loads(proc.stdout or "{}")


async def black_seconds(ffmpeg_bin: str, path: Path) -> float:
    proc = await ffmpeg.run([ffmpeg_bin, "-hide_banner", "-nostats", "-i", str(path),
                             "-vf", "blackdetect=d=0.1:pix_th=0.10", "-an", "-f", "null", "-"],
                            timeout=120)
    return sum(float(m) for m in BLACK_RE.findall(proc.stderr))


async def check_clip(ffmpeg_bin: str, ffprobe_bin: str, path: Path, expected_duration: float,
                     aspect_ratio: str, max_black_ratio: float = 0.5,
                     duration_tolerance: float = 0.5) -> QCReport:
    if not path.is_file() or path.stat().st_size == 0:
        return QCReport(ok=False, issues=["file missing or empty"])
    try:
        info = await probe(ffprobe_bin, path)
    except ffmpeg.FFmpegError as exc:
        return QCReport(ok=False, issues=[f"unreadable: {exc}"])

    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    report = QCReport(ok=True, has_audio=any(s.get("codec_type") == "audio" for s in streams))
    if video is None:
        return QCReport(ok=False, issues=["no video stream"])

    report.width, report.height = int(video.get("width", 0)), int(video.get("height", 0))
    report.duration = float(info.get("format", {}).get("duration") or video.get("duration") or 0)

    if report.duration + duration_tolerance < expected_duration:
        report.issues.append(f"too short: {report.duration:.2f}s < {expected_duration:.2f}s")
    landscape = report.width > report.height
    if (aspect_ratio == "16:9") != landscape:
        report.issues.append(f"wrong orientation {report.width}x{report.height} for {aspect_ratio}")

    if report.duration > 0:
        report.black_ratio = round(await black_seconds(ffmpeg_bin, path) / report.duration, 3)
        if report.black_ratio > max_black_ratio:
            report.issues.append(f"mostly black frames ({report.black_ratio:.0%})")

    report.ok = not report.issues
    return report
