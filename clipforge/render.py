"""Join scene clips into one video, plus thumbnail and SRT subtitles."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import ffmpeg


@dataclass(frozen=True)
class ClipInput:
    path: Path
    seconds: float  # how much of the clip to keep (scene duration)
    has_audio: bool
    dialogue: str = ""


def output_size(aspect_ratio: str, height: int) -> tuple[int, int]:
    """Even dimensions for libx264. 9:16 keeps `height` as the short side."""
    short = height - height % 2
    long_ = int(short * 16 / 9)
    long_ -= long_ % 2
    return (long_, short) if aspect_ratio == "16:9" else (short, long_)


def build_concat_command(ffmpeg_bin: str, clips: list[ClipInput], out: Path,
                         aspect_ratio: str, height: int, fps: int = 24) -> list[str]:
    if not clips:
        raise ValueError("nothing to render")
    w, h = output_size(aspect_ratio, height)
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y"]
    for c in clips:
        cmd += ["-i", str(c.path)]
    # Clips without an audio track get a silent track so concat sees the same layout.
    silent_index: dict[int, int] = {}
    next_input = len(clips)
    for i, c in enumerate(clips):
        if not c.has_audio:
            cmd += ["-f", "lavfi", "-t", f"{c.seconds}", "-i", "anullsrc=r=44100:cl=stereo"]
            silent_index[i] = next_input
            next_input += 1

    parts = []
    for i, c in enumerate(clips):
        parts.append(
            f"[{i}:v]trim=duration={c.seconds},setpts=PTS-STARTPTS,"
            f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},format=yuv420p[v{i}]"
        )
        a_in = f"{silent_index[i]}:a" if i in silent_index else f"{i}:a"
        parts.append(
            f"[{a_in}]atrim=duration={c.seconds},asetpts=PTS-STARTPTS,"
            f"aresample=44100,aformat=channel_layouts=stereo[a{i}]"
        )
    joined = "".join(f"[v{i}][a{i}]" for i in range(len(clips)))
    parts.append(f"{joined}concat=n={len(clips)}:v=1:a=1[v][a]")
    cmd += ["-filter_complex", ";".join(parts), "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)]
    return cmd


async def render_final(ffmpeg_bin: str, clips: list[ClipInput], out: Path,
                       aspect_ratio: str, height: int) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    await ffmpeg.run(build_concat_command(ffmpeg_bin, clips, out, aspect_ratio, height), timeout=900)
    return out


async def thumbnail(ffmpeg_bin: str, video: Path, out: Path, at: float = 0.5) -> Path:
    await ffmpeg.run([ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{at}",
                      "-i", str(video), "-frames:v", "1", str(out)], timeout=60)
    return out


def _ts(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(clips: list[ClipInput]) -> str:
    """One cue per scene that has dialogue, timed from the scene durations."""
    lines, start, n = [], 0.0, 0
    for c in clips:
        end = start + c.seconds
        if c.dialogue.strip():
            n += 1
            lines += [str(n), f"{_ts(start)} --> {_ts(end)}", c.dialogue.strip(), ""]
        start = end
    return "\n".join(lines)
