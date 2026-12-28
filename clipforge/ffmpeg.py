"""Thin async wrapper around the ffmpeg / ffprobe binaries."""
from __future__ import annotations

import asyncio
import subprocess


class FFmpegError(RuntimeError):
    pass


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout, check=False)


async def run(cmd: list[str], timeout: float = 300) -> subprocess.CompletedProcess:
    """Run in a worker thread: works the same on Windows and Linux event loops."""
    try:
        proc = await asyncio.to_thread(_run, cmd, timeout)
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"{cmd[0]} timed out after {timeout}s") from exc
    except FileNotFoundError as exc:
        raise FFmpegError(f"binary not found: {cmd[0]}") from exc
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-5:])
        raise FFmpegError(f"{cmd[0]} exited {proc.returncode}: {tail}")
    return proc
