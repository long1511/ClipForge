"""CLI.

  python -m clipforge serve                      # API + dashboard on :8000
  python -m clipforge run examples/storyboard.json --budget 2
  python -m clipforge preview examples/storyboard.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from .config import Settings
from .db import Database
from .enhancers import build_enhancer
from .pipeline import Engine
from .providers import build_provider


def _load(engine: Engine, path: Path) -> str:
    """Insert the characters and storyboard from a JSON file; returns the storyboard id."""
    data = json.loads(path.read_text(encoding="utf-8"))
    by_name = {}
    for ch in data.get("characters", []):
        row = engine.db.one("SELECT * FROM characters WHERE name = ?", (ch["name"],))
        by_name[ch["name"]] = row or engine.db.add_character(ch["name"], ch["description"])
    sb = data["storyboard"]
    scenes = []
    for sc in sb["scenes"]:
        sc = dict(sc)
        sc["character_ids"] = [by_name[n]["id"] for n in sc.pop("characters", [])]
        scenes.append(sc)
    return engine.db.add_storyboard(sb, scenes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clipforge")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    for name in ("run", "preview"):
        p = sub.add_parser(name)
        p.add_argument("file", type=Path)
        p.add_argument("--budget", type=float, default=2.0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
        return 0

    settings = Settings.from_env()
    settings.ensure_dirs()
    engine = Engine(settings, Database(settings.db_path), build_provider(settings),
                    build_enhancer(settings.enhancer))
    sid = _load(engine, args.file)
    sb = engine.db.storyboard(sid)
    if args.cmd == "preview":
        print(json.dumps({"prompts": engine.scene_prompts(sb), "estimated_cost_usd": engine.estimate_cost(sb)},
                         indent=2, ensure_ascii=False))
        return 0
    job_id = engine.db.add_job(sid, args.budget, None)
    job = asyncio.run(engine.run_job(job_id))
    print(json.dumps({k: job[k] for k in ("id", "status", "spent_usd", "error", "output_path")}, indent=2))
    return 0 if job["status"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
