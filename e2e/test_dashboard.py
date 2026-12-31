"""Browser test: dashboard -> run example -> job done -> video plays.

Runs in CI (`pytest e2e`) with Playwright's Chromium; skipped when Playwright
is not installed.
"""
import socket
import threading
import time
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
uvicorn = pytest.importorskip("uvicorn")

from clipforge.api import create_app  # noqa: E402
from clipforge.config import Settings  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server(tmp_path: Path):
    import os

    settings = Settings(data_dir=tmp_path / "data", ffmpeg=os.environ.get("FFMPEG_BIN", "ffmpeg"),
                        ffprobe=os.environ.get("FFPROBE_BIN", "ffprobe"), api_key="e2e-key",
                        requests_per_minute=0, output_height=180)
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not srv.started and time.time() < deadline:
        time.sleep(0.1)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    thread.join(timeout=10)


def test_run_example_and_play_video(server):
    with playwright.sync_playwright() as p:
        # Playwright's bundled Chromium has no H.264/AAC codecs; Google Chrome does.
        try:
            browser, can_play = p.chromium.launch(channel="chrome"), True
        except Exception:  # noqa: BLE001
            browser, can_play = p.chromium.launch(), False
        page = browser.new_page()
        page.goto(server)
        page.fill("#key", "e2e-key")
        page.click("#save")
        page.click("#run-example")
        playwright.expect(page.locator("#msg")).to_contain_text("queued", timeout=10_000)
        row = page.locator("#jobs tr").first
        playwright.expect(row.locator("td.done")).to_have_text("done", timeout=60_000)
        row.get_by_role("button", name="Play").click()
        info = page.evaluate(
            "async () => { const r = await fetch(document.getElementById('video').src);"
            " const b = await r.arrayBuffer(); return [r.status, r.headers.get('content-type'), b.byteLength]; }")
        # 206 when Chrome already fetched the file with Range requests for the <video> tag.
        assert info[0] in (200, 206) and info[1] == "video/mp4" and info[2] > 1000
        if can_play:
            duration = page.wait_for_function(
                "() => { const v = document.getElementById('video'); return v && v.readyState >= 1 && v.duration; }",
                timeout=20_000).json_value()
            assert 3.5 <= duration <= 4.5  # two 2-second scenes
        browser.close()


def test_form_builds_storyboard_previews_and_generates(server):
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(server)
        page.fill("#key", "e2e-key")
        page.click("#save")
        page.fill("#char-name", "Lan")
        page.fill("#char-desc", "long black hair, white ao dai")
        page.click("#add-char")
        for box in page.locator(".scene").all():
            box.locator("label.chip", has_text="Lan").locator("input").check()
        page.click("#preview")
        first = page.locator("#preview-box .prompt").first
        playwright.expect(first).to_contain_text("Lan: long black hair, white ao dai")
        playwright.expect(page.locator("#preview-box")).to_contain_text("Estimated cost")
        page.click("#run")
        playwright.expect(page.locator("#msg")).to_contain_text("queued", timeout=10_000)
        row = page.locator("#jobs tr").first
        playwright.expect(row.locator("td.done")).to_have_text("done", timeout=60_000)
        browser.close()
