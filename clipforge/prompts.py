"""Prompt templates, character sheets and cache keys.

Templates use `string.Template` ($field) and may only reference a fixed set of
fields, so a template stored through the API cannot reach object attributes the
way `str.format` placeholders can.
"""
from __future__ import annotations

import hashlib
import json
import string

ALLOWED_FIELDS = frozenset({"style", "camera", "characters", "action", "dialogue"})
DEFAULT_TEMPLATE = "$style. $camera. $characters$action.$dialogue"
MAX_PROMPT_CHARS = 4000


class TemplateError(ValueError):
    pass


def validate_template(body: str) -> None:
    if not body.strip():
        raise TemplateError("template is empty")
    tpl = string.Template(body)
    for match in tpl.pattern.finditer(body):
        if match.group("invalid") is not None:
            raise TemplateError("invalid placeholder near position %d" % match.start())
        name = match.group("named") or match.group("braced")
        if name and name not in ALLOWED_FIELDS:
            raise TemplateError(f"unknown field ${name}; allowed: {', '.join(sorted(ALLOWED_FIELDS))}")
    if "$action" not in body and "${action}" not in body:
        raise TemplateError("template must include $action")


def character_sheet(scene_character_ids: list[str], characters: dict[str, dict]) -> str:
    """Full description of every character in the scene.

    Repeating the same description in every scene is what keeps a character
    looking the same from clip to clip: the video model has no memory.
    """
    parts = []
    for cid in scene_character_ids:
        ch = characters.get(cid)
        if ch:
            parts.append(f"{ch['name']}: {ch['description'].strip().rstrip('.')}")
    return ("Characters: " + "; ".join(parts) + ". ") if parts else ""


def render_scene(template: str, storyboard: dict, scene: dict, characters: dict[str, dict]) -> str:
    dialogue = scene.get("dialogue", "").strip()
    values = {
        "style": storyboard["style"].strip().rstrip("."),
        "camera": (scene.get("camera") or "static shot").strip().rstrip("."),
        "characters": character_sheet(scene.get("character_ids", []), characters),
        "action": scene["action"].strip().rstrip("."),
        "dialogue": f' Dialogue: "{dialogue}"' if dialogue else "",
    }
    prompt = string.Template(template).safe_substitute(values)
    prompt = " ".join(prompt.split())
    if len(prompt) > MAX_PROMPT_CHARS:
        raise TemplateError(f"rendered prompt is {len(prompt)} chars, limit {MAX_PROMPT_CHARS}")
    return prompt


def _digest(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def clip_cache_key(provider: str, model: str, prompt: str, negative: str,
                   aspect_ratio: str, seed: int) -> str:
    return _digest({"p": provider, "m": model, "prompt": prompt, "neg": negative,
                    "ar": aspect_ratio, "seed": seed})


def enhance_cache_key(enhancer: str, prompt: str) -> str:
    return _digest({"e": enhancer, "prompt": prompt})
