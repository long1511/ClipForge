"""HTTP API + dashboard."""
from __future__ import annotations

import hmac
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, ValidationError

from . import webhooks
from .config import Settings
from .db import Database
from .enhancers import PromptEnhancer, build_enhancer
from .pipeline import Engine, Worker
from .prompts import TemplateError, validate_template
from .providers import VideoProvider, build_provider

log = logging.getLogger("clipforge.api")
STATIC = Path(__file__).parent / "static"


# ---- schemas -----------------------------------------------------------------------
class CharacterIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=1, max_length=600)


class TemplateIn(BaseModel):
    name: str = Field(min_length=1, max_length=80, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    body: str = Field(min_length=1, max_length=2000)


class SceneIn(BaseModel):
    action: str = Field(min_length=1, max_length=1000)
    camera: str = Field(default="", max_length=200)
    dialogue: str = Field(default="", max_length=300)
    duration: float = Field(gt=0, le=8)
    character_ids: list[str] = Field(default_factory=list, max_length=5)


class StoryboardIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    style: str = Field(min_length=1, max_length=300)
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    negative_prompt: str = Field(default="", max_length=300)
    template_name: str | None = None
    enhance: bool = False
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    scenes: list[SceneIn] = Field(min_length=1, max_length=50)


class BatchIn(BaseModel):
    storyboard_ids: list[str] = Field(min_length=1, max_length=100)
    budget_usd: float = Field(gt=0, le=1000, description="per job")
    callback_url: str | None = Field(default=None, max_length=500)


class WebhookBatchIn(BaseModel):
    storyboards: list[StoryboardIn] = Field(min_length=1, max_length=20)
    budget_usd: float = Field(gt=0, le=1000)
    callback_url: str | None = Field(default=None, max_length=500)


# ---- app ---------------------------------------------------------------------------
def create_app(settings: Settings | None = None, provider: VideoProvider | None = None,
               enhancer: PromptEnhancer | None = None, sleep=None,
               callback_http: httpx.AsyncClient | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    if not settings.api_key:
        raise RuntimeError("CLIPFORGE_API_KEY must be set")
    settings.ensure_dirs()
    db = Database(settings.db_path)
    provider = provider or build_provider(settings)
    if enhancer is None:
        enhancer = build_enhancer(settings.enhancer)

    async def on_finished(job_id: str) -> None:
        job = db.job(job_id)
        if not job or not job.get("callback_url") or not settings.webhook_secret:
            return
        payload = {"job_id": job_id, "status": job["status"], "spent_usd": round(job["spent_usd"], 4),
                   "error": job["error"], "video_path": f"/jobs/{job_id}/video" if job["status"] == "done" else None}
        client = callback_http or app.state.http
        await webhooks.send_callback(client, job["callback_url"], settings.webhook_secret, payload)

    engine_kwargs = {"sleep": sleep} if sleep else {}
    engine = Engine(settings, db, provider, enhancer, on_finished=on_finished, **engine_kwargs)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.http = httpx.AsyncClient(timeout=15.0)
        worker = Worker(engine)
        worker.start()
        try:
            yield
        finally:
            await worker.stop()
            await app.state.http.aclose()
            db.close()

    app = FastAPI(title="ClipForge", version="0.1.0", lifespan=lifespan)
    app.state.engine = engine
    app.state.db = db

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        if not x_api_key or not hmac.compare_digest(x_api_key.encode(), settings.api_key.encode()):
            raise HTTPException(401, "invalid or missing X-API-Key")

    auth = [Depends(require_key)]

    def check_callback(url: str | None) -> None:
        if url and not webhooks.callback_allowed(url, settings.callback_allowed_hosts):
            raise HTTPException(422, "callback_url host is not in CALLBACK_ALLOWED_HOSTS")

    def save_storyboard(sb: StoryboardIn) -> str:
        ids = sorted({cid for sc in sb.scenes for cid in sc.character_ids})
        missing = set(ids) - set(db.characters_by_ids(ids))
        if missing:
            raise HTTPException(422, f"unknown character ids: {', '.join(sorted(missing))}")
        if sb.template_name and db.latest_template(sb.template_name) is None:
            raise HTTPException(422, f"unknown template {sb.template_name!r}")
        data = sb.model_dump()
        return db.add_storyboard(data, data.pop("scenes"))

    def public_job(job: dict) -> dict:
        job = dict(job)
        for k in ("output_path", "subtitles_path"):
            job.pop(k, None)
        job["has_video"] = job["status"] == "done"
        return job

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> HTMLResponse:
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))

    @app.get("/healthz")
    def health() -> dict:
        return {"ok": True, "provider": provider.name, "model": provider.model}

    @app.post("/characters", dependencies=auth, status_code=201)
    def add_character(body: CharacterIn) -> dict:
        try:
            return db.add_character(body.name.strip(), body.description.strip())
        except Exception as exc:
            if "UNIQUE" in str(exc):
                raise HTTPException(409, "character name already exists") from exc
            raise

    @app.get("/characters", dependencies=auth)
    def list_characters() -> list[dict]:
        return db.all("SELECT * FROM characters ORDER BY name")

    @app.post("/templates", dependencies=auth, status_code=201)
    def add_template(body: TemplateIn) -> dict:
        try:
            validate_template(body.body)
        except TemplateError as exc:
            raise HTTPException(422, str(exc)) from exc
        return db.add_template(body.name, body.body)

    @app.get("/templates", dependencies=auth)
    def list_templates() -> list[dict]:
        return db.all("SELECT * FROM templates ORDER BY name, version DESC")

    @app.post("/storyboards", dependencies=auth, status_code=201)
    def add_storyboard(body: StoryboardIn) -> dict:
        return {"id": save_storyboard(body)}

    @app.get("/storyboards/{sid}", dependencies=auth)
    def get_storyboard(sid: str) -> dict:
        sb = db.storyboard(sid)
        if sb is None:
            raise HTTPException(404, "storyboard not found")
        return sb

    @app.get("/storyboards/{sid}/preview", dependencies=auth)
    def preview(sid: str) -> dict:
        """Rendered prompts and estimated cost, without calling any model."""
        sb = db.storyboard(sid)
        if sb is None:
            raise HTTPException(404, "storyboard not found")
        try:
            prompts = engine.scene_prompts(sb)
        except TemplateError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"prompts": prompts, "estimated_cost_usd": engine.estimate_cost(sb),
                "provider": provider.name}

    @app.post("/batches", dependencies=auth, status_code=202)
    def create_batch(body: BatchIn) -> dict:
        check_callback(body.callback_url)
        for sid in body.storyboard_ids:
            if db.storyboard(sid) is None:
                raise HTTPException(404, f"storyboard {sid} not found")
        return {"job_ids": [db.add_job(sid, body.budget_usd, body.callback_url) for sid in body.storyboard_ids]}

    @app.get("/jobs", dependencies=auth)
    def list_jobs(limit: int = 50) -> list[dict]:
        rows = db.all("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (max(1, min(limit, 200)),))
        for r in rows:
            r["report"] = json.loads(r["report"]) if r.get("report") else None
        return [public_job(r) for r in rows]

    @app.get("/jobs/{jid}", dependencies=auth)
    def get_job(jid: str) -> dict:
        job = db.job(jid)
        if job is None:
            raise HTTPException(404, "job not found")
        out = public_job(job)
        out["clips"] = [{k: v for k, v in c.items() if k != "path"} for c in db.clips_for_job(jid)]
        return out

    def job_file(jid: str, column: str) -> Path:
        job = db.job(jid)
        if job is None or job["status"] != "done" or not job.get(column):
            raise HTTPException(404, "output not ready")
        path = Path(job[column]).resolve()
        if settings.outputs_dir.resolve() not in path.parents or not path.is_file():
            raise HTTPException(404, "output not ready")
        return path

    # Video and subtitles accept the key as a query param too, so a <video> tag can load them.
    def require_key_or_query(request: Request, x_api_key: str | None = Header(default=None)) -> None:
        key = x_api_key or request.query_params.get("key")
        if not key or not hmac.compare_digest(key.encode(), settings.api_key.encode()):
            raise HTTPException(401, "invalid or missing API key")

    @app.get("/jobs/{jid}/video", dependencies=[Depends(require_key_or_query)])
    def get_video(jid: str) -> FileResponse:
        return FileResponse(job_file(jid, "output_path"), media_type="video/mp4")

    @app.get("/jobs/{jid}/subtitles.srt", dependencies=[Depends(require_key_or_query)])
    def get_subtitles(jid: str) -> FileResponse:
        return FileResponse(job_file(jid, "subtitles_path"), media_type="application/x-subrip")

    @app.get("/jobs/{jid}/thumbnail.jpg", dependencies=[Depends(require_key_or_query)])
    def get_thumbnail(jid: str) -> FileResponse:
        thumb = job_file(jid, "output_path").with_suffix(".jpg")
        if not thumb.is_file():
            raise HTTPException(404, "thumbnail not ready")
        return FileResponse(thumb, media_type="image/jpeg")

    @app.post("/hooks/n8n/batch", status_code=202)
    async def n8n_batch(request: Request) -> dict:
        """Entry point for n8n / Make: same as POST /batches with storyboards inline.

        Auth is an HMAC signature over `timestamp.body`; X-Idempotency-Key makes
        retries from the automation tool safe (same key -> same jobs).
        """
        raw = await request.body()
        if not webhooks.verify(settings.webhook_secret, request.headers.get("x-clipforge-timestamp"),
                               request.headers.get("x-clipforge-signature"), raw):
            raise HTTPException(401, "bad signature")
        idem = request.headers.get("x-idempotency-key", "").strip()
        if not idem or len(idem) > 100:
            raise HTTPException(400, "X-Idempotency-Key header is required (max 100 chars)")
        try:
            body = WebhookBatchIn.model_validate_json(raw)
        except ValidationError as exc:
            raise HTTPException(422, json.loads(exc.json(include_url=False))) from exc
        check_callback(body.callback_url)
        if not db.record_webhook(idem, []):
            return {"job_ids": db.webhook_seen(idem) or [], "replayed": True}
        try:
            job_ids = [db.add_job(save_storyboard(sb), body.budget_usd, body.callback_url)
                       for sb in body.storyboards]
        except Exception:
            db.execute("DELETE FROM webhook_events WHERE idempotency_key = ?", (idem,))
            raise
        db.execute("UPDATE webhook_events SET job_ids = ? WHERE idempotency_key = ?",
                   (json.dumps(job_ids), idem))
        return {"job_ids": job_ids, "replayed": False}

    return app
