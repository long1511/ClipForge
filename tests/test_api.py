import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from clipforge import webhooks
from clipforge.api import create_app
from clipforge.providers import MockProvider

from .conftest import FakeSleep, needs_ffmpeg

H = {"X-API-Key": "test-key"}


@pytest.fixture
def callbacks():
    return []


@pytest.fixture
def client(settings, callbacks):
    def handler(req: httpx.Request):
        callbacks.append(req)
        return httpx.Response(200)

    app = create_app(settings, provider=MockProvider(settings.ffmpeg), sleep=FakeSleep(),
                     callback_http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with TestClient(app) as c:
        yield c


def storyboard_body(char_id, **extra):
    return {"title": "Rain", "style": "cinematic", "aspect_ratio": "16:9", **extra,
            "scenes": [{"action": "Mai walks", "duration": 1, "character_ids": [char_id]},
                       {"action": "Mai smiles", "duration": 1, "dialogue": "Hi", "character_ids": [char_id]}]}


def wait_for(client, job_id, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/jobs/{job_id}", headers=H).json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def signed(body: dict, secret="hook-secret", ts=None, key="evt-1"):
    raw = json.dumps(body).encode()
    ts = str(ts or int(time.time()))
    return raw, {"X-ClipForge-Timestamp": ts, "X-ClipForge-Signature": webhooks.sign(secret, ts, raw),
                 "X-Idempotency-Key": key, "Content-Type": "application/json"}


def test_management_endpoints_require_api_key(client):
    assert client.get("/healthz").status_code == 200
    assert client.get("/jobs").status_code == 401
    assert client.get("/jobs", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/characters", json={"name": "a", "description": "b"}).status_code == 401


def test_validation_and_unknown_references(client):
    mai = client.post("/characters", json={"name": "Mai", "description": "red raincoat"}, headers=H).json()
    assert client.post("/characters", json={"name": "Mai", "description": "x"}, headers=H).status_code == 409
    bad = storyboard_body(mai["id"])
    bad["scenes"][0]["duration"] = 30
    assert client.post("/storyboards", json=bad, headers=H).status_code == 422
    r = client.post("/storyboards", json=storyboard_body("missing"), headers=H)
    assert r.status_code == 422 and "unknown character" in r.text
    r = client.post("/storyboards", json=storyboard_body(mai["id"], template_name="nope"), headers=H)
    assert r.status_code == 422
    r = client.post("/templates", json={"name": "t1", "body": "$style ${__init__} $action"}, headers=H)
    assert r.status_code == 422


def test_template_versions_and_preview_cost(client):
    mai = client.post("/characters", json={"name": "Mai", "description": "red raincoat"}, headers=H).json()
    assert client.post("/templates", json={"name": "ad", "body": "AD: $action"}, headers=H).json()["version"] == 1
    assert client.post("/templates", json={"name": "ad", "body": "AD v2 [$style]: $characters$action"},
                       headers=H).json()["version"] == 2
    sid = client.post("/storyboards", json=storyboard_body(mai["id"], template_name="ad"), headers=H).json()["id"]
    prev = client.get(f"/storyboards/{sid}/preview", headers=H).json()
    assert prev["prompts"][0] == "AD v2 [cinematic]: Characters: Mai: red raincoat. Mai walks"
    assert prev["estimated_cost_usd"] == pytest.approx(0.02)


@needs_ffmpeg
def test_batch_runs_in_background_and_serves_video(client):
    mai = client.post("/characters", json={"name": "Mai", "description": "red raincoat"}, headers=H).json()
    sid = client.post("/storyboards", json=storyboard_body(mai["id"]), headers=H).json()["id"]
    assert client.get(f"/jobs/x/video", headers=H).status_code == 404
    r = client.post("/batches", json={"storyboard_ids": [sid, sid], "budget_usd": 1}, headers=H)
    assert r.status_code == 202
    jobs = [wait_for(client, j) for j in r.json()["job_ids"]]
    assert [j["status"] for j in jobs] == ["done", "done"]
    assert "output_path" not in jobs[0]  # no server paths in API responses
    assert jobs[1]["report"]["cache_hits"] == 2
    video = client.get(f"/jobs/{jobs[0]['id']}/video?key=test-key")
    assert video.status_code == 200 and video.headers["content-type"] == "video/mp4"
    assert client.get(f"/jobs/{jobs[0]['id']}/video").status_code == 401
    srt = client.get(f"/jobs/{jobs[0]['id']}/subtitles.srt", headers=H)
    assert "Hi" in srt.text
    thumb = client.get(f"/jobs/{jobs[0]['id']}/thumbnail.jpg?key=test-key")
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
    assert thumb.content[:2] == b"\xff\xd8"  # JPEG magic bytes


def test_batch_rejects_callback_hosts_outside_allowlist(client):
    for url in ("https://169.254.169.254/latest", "http://hooks.example.com/x", "https://evil.example/x"):
        r = client.post("/batches", json={"storyboard_ids": ["x"], "budget_usd": 1, "callback_url": url}, headers=H)
        assert r.status_code == 422, url


def test_webhook_signature_timestamp_and_idempotency(client):
    char = client.post("/characters", json={"name": "Mai", "description": "red raincoat"}, headers=H).json()
    body = {"storyboards": [storyboard_body(char["id"])], "budget_usd": 1}

    raw, hdr = signed(body, secret="wrong")
    assert client.post("/hooks/n8n/batch", content=raw, headers=hdr).status_code == 401
    raw, hdr = signed(body, ts=int(time.time()) - 600)
    assert client.post("/hooks/n8n/batch", content=raw, headers=hdr).status_code == 401
    raw, hdr = signed(body)
    tampered = raw.replace(b'"budget_usd": 1', b'"budget_usd": 999')
    assert client.post("/hooks/n8n/batch", content=tampered, headers=hdr).status_code == 401

    first = client.post("/hooks/n8n/batch", content=raw, headers=hdr)
    assert first.status_code == 202 and first.json()["replayed"] is False
    again = client.post("/hooks/n8n/batch", content=raw, headers=hdr)
    assert again.json() == {"job_ids": first.json()["job_ids"], "replayed": True}
    assert client.get("/jobs", headers=H).json().__len__() == 1


@needs_ffmpeg
def test_finished_job_sends_signed_callback(client, callbacks):
    char = client.post("/characters", json={"name": "Mai", "description": "red raincoat"}, headers=H).json()
    body = {"storyboards": [storyboard_body(char["id"])], "budget_usd": 1,
            "callback_url": "https://hooks.example.com/clipforge"}
    raw, hdr = signed(body, key="evt-cb")
    job_id = client.post("/hooks/n8n/batch", content=raw, headers=hdr).json()["job_ids"][0]
    assert wait_for(client, job_id)["status"] == "done"
    end = time.time() + 10
    while not callbacks and time.time() < end:
        time.sleep(0.1)
    req = callbacks[0]
    assert str(req.url) == "https://hooks.example.com/clipforge"
    assert webhooks.verify("hook-secret", req.headers["x-clipforge-timestamp"],
                           req.headers["x-clipforge-signature"], req.content)
    payload = json.loads(req.content)
    assert payload["job_id"] == job_id and payload["status"] == "done"
    assert payload["video_path"] == f"/jobs/{job_id}/video"
