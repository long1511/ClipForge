"""QC and render against real ffmpeg output."""
import asyncio

from clipforge import qc, render
from clipforge.providers import GenerationRequest, MockProvider

from .conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


def _clip(settings, tmp_path, outcome="ok", aspect="16:9", duration=2.0, name="c.mp4"):
    p = MockProvider(settings.ffmpeg)
    p.plan = {"x": [outcome]}
    out = tmp_path / name
    asyncio.run(p.generate(GenerationRequest("x", "", aspect, duration, 0), out))
    return out


def _check(settings, path, expected=2.0, aspect="16:9"):
    return asyncio.run(qc.check_clip(settings.ffmpeg, settings.ffprobe, path, expected, aspect))


def test_good_clip_passes_qc(settings, tmp_path):
    r = _check(settings, _clip(settings, tmp_path))
    assert r.ok, r.issues
    assert (r.width, r.height) == (320, 180) and r.has_audio and r.black_ratio < 0.1
    assert 1.9 <= r.duration <= 2.2


def test_black_clip_fails_qc(settings, tmp_path):
    r = _check(settings, _clip(settings, tmp_path, "black"))
    assert not r.ok and any("black" in i for i in r.issues)


def test_short_and_wrong_orientation_clips_fail_qc(settings, tmp_path):
    short = _check(settings, _clip(settings, tmp_path, "short", name="s.mp4"), expected=3.0)
    assert any("too short" in i for i in short.issues)
    portrait = _check(settings, _clip(settings, tmp_path, "portrait", name="p.mp4"))
    assert any("orientation" in i for i in portrait.issues)


def test_missing_or_corrupt_file_fails_qc(settings, tmp_path):
    assert _check(settings, tmp_path / "nope.mp4").issues == ["file missing or empty"]
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    assert not _check(settings, bad).ok


def test_render_joins_clips_with_and_without_audio(settings, tmp_path):
    a = _clip(settings, tmp_path, "ok", name="a.mp4", duration=2.0)
    b = _clip(settings, tmp_path, "silent", name="b.mp4", duration=2.0)
    out = tmp_path / "final.mp4"
    clips = [render.ClipInput(a, 1.5, True, "Hi"), render.ClipInput(b, 1.0, False)]
    asyncio.run(render.render_final(settings.ffmpeg, clips, out, "16:9", 180))
    info = asyncio.run(qc.probe(settings.ffprobe, out))
    kinds = sorted(s["codec_type"] for s in info["streams"])
    assert kinds == ["audio", "video"]
    assert abs(float(info["format"]["duration"]) - 2.5) < 0.25
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (320, 180)
    thumb = asyncio.run(render.thumbnail(settings.ffmpeg, out, tmp_path / "t.jpg"))
    assert thumb.stat().st_size > 0


def test_srt_cues_follow_scene_timing():
    clips = [render.ClipInput(None, 2.0, True, ""), render.ClipInput(None, 3.5, True, "Xin chào"),
             render.ClipInput(None, 1.25, True, "Bye")]
    assert render.build_srt(clips) == (
        "1\n00:00:02,000 --> 00:00:05,500\nXin chào\n\n"
        "2\n00:00:05,500 --> 00:00:06,750\nBye\n"
    )


def test_output_size_is_even_for_both_orientations():
    assert render.output_size("16:9", 720) == (1280, 720)
    assert render.output_size("9:16", 720) == (720, 1280)
    w, h = render.output_size("16:9", 181)
    assert w % 2 == 0 and h % 2 == 0
