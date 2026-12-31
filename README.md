# ClipForge

Batch pipeline that turns a storyboard into an AI-generated video:

```
prompt template + character sheet ─► (optional LLM rewrite) ─► Veo 3 ─► QC ─► regenerate if bad ─► FFmpeg join ─► MP4 + thumbnail + SRT
```

Built with Python 3.12, FastAPI, httpx, SQLite and FFmpeg. A mock provider renders test-pattern clips with FFmpeg, so the whole pipeline runs in CI with no API key and costs nothing.

## Features

| Area | What it does |
|---|---|
| Prompts | Versioned templates (`$style $camera $characters $action $dialogue`, other fields are rejected). Every scene prompt repeats the full character description, which keeps characters consistent from clip to clip. `GET /storyboards/{id}/preview` shows the prompts and the estimated cost without calling a model. |
| Providers | `VideoProvider` interface. **Veo 3** through the Gemini API: submit with `predictLongRunning`, poll the operation, download. HTTP 429/5xx and network errors are retryable; 4xx and safety filters are permanent. The API key goes in a header and only to `*.googleapis.com`. |
| LLM step | Optional prompt rewrite with **Claude** (official `anthropic` SDK), **OpenAI** or **Gemini** (REST). The result is cached; any failure falls back to the original prompt. |
| Batch | Scenes run in parallel (semaphore + per-minute rate limiter). Retries use exponential backoff and honour `Retry-After`. Jobs are queued in SQLite; a restart re-queues interrupted jobs. |
| Cost | Each generation reserves its estimated cost against the job budget before it starts, so parallel scenes cannot overspend together. A clip cache keyed by provider/model/prompt/seed means a re-run or a resumed job does not pay twice. |
| QC | `ffprobe` checks for a video stream, the duration and the orientation; `blackdetect` catches mostly black clips. A failed clip is generated again with the next seed (`QC_RETRIES`). |
| Output | FFmpeg trims and scales every clip, adds silent audio where a clip has none, joins them with `concat` and writes an MP4, a JPG thumbnail and an SRT file built from the scene dialogue. |
| Automation | `POST /hooks/n8n/batch` for n8n / Make: HMAC-SHA256 signature over `timestamp.body`, 5-minute window, `X-Idempotency-Key` so a retried request does not create the same jobs twice. When a job finishes, a signed callback goes to `callback_url`; only hosts in `CALLBACK_ALLOWED_HOSTS` are allowed. Sample workflow: [examples/n8n-workflow.json](examples/n8n-workflow.json). |
| Dashboard | `/`: add characters, build a storyboard scene by scene, preview the final prompts and cost, generate, then watch the video and download subtitles. Job list with cost and cache hits. Covered by a Playwright test. |

## Run

```bash
pip install -r requirements-dev.txt          # needs ffmpeg + ffprobe on PATH
python -m clipforge preview examples/storyboard.json
python -m clipforge run examples/storyboard.json --budget 1   # mock provider
CLIPFORGE_API_KEY=dev python -m clipforge serve               # http://127.0.0.1:8000
```

Docker: `cp .env.example .env`, then `docker compose up --build`. Add `--profile automation` to start n8n next to it.

To use Veo 3, set `VIDEO_PROVIDER=veo`, `GEMINI_API_KEY` and `VEO_PRICE_PER_SECOND` from Google's current price list. Real Veo calls are billed by Google. In this repo the Veo adapter is tested against a fake Gemini API (`httpx.MockTransport`), not against the live service.

## API

| Method | Path | |
|---|---|---|
| POST/GET | `/characters` | character sheets |
| POST/GET | `/templates` | prompt templates; same name → new version |
| POST | `/storyboards` | style, aspect ratio (16:9 / 9:16), negative prompt, seed, 1–50 scenes (≤ 8 s each) |
| GET | `/storyboards/{id}/preview` | rendered prompts + estimated cost |
| POST | `/batches` | one job per storyboard, per-job budget |
| GET | `/jobs`, `/jobs/{id}` | status, cost, per-scene report and clip attempts |
| GET | `/jobs/{id}/video`, `/jobs/{id}/subtitles.srt` | outputs |
| POST | `/hooks/n8n/batch` | signed entry point for automation tools |

All endpoints except `/`, `/healthz` and the webhook need `X-API-Key`.

## Tests

```bash
python -m pytest            # 59 tests: prompts, QC/render on real ffmpeg output, pipeline, Veo adapter, LLM step, API, webhooks
python -m pytest e2e        # Playwright: dashboard → run example → video plays
```

CI (GitHub Actions) runs the tests with FFmpeg, a CLI end-to-end run, the Playwright test, and a Docker build with a container smoke test.
