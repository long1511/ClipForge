import pytest

from clipforge.prompts import (DEFAULT_TEMPLATE, MAX_PROMPT_CHARS, TemplateError, clip_cache_key,
                               render_scene, validate_template)

CHARS = {"c1": {"name": "Mai", "description": "short black hair, red raincoat."},
         "c2": {"name": "Bao", "description": "grey beard, conical hat"}}
SB = {"style": "cinematic, warm light.", "aspect_ratio": "16:9"}


def test_character_sheet_is_repeated_in_every_scene_prompt():
    s1 = {"action": "Mai runs", "camera": "tracking shot", "character_ids": ["c1"]}
    s2 = {"action": "Bao waves", "camera": "", "character_ids": ["c1", "c2"], "dialogue": "Hello!"}
    p1 = render_scene(DEFAULT_TEMPLATE, SB, s1, CHARS)
    p2 = render_scene(DEFAULT_TEMPLATE, SB, s2, CHARS)
    assert p1 == "cinematic, warm light. tracking shot. Characters: Mai: short black hair, red raincoat. Mai runs."
    assert "Mai: short black hair, red raincoat" in p2 and "Bao: grey beard, conical hat" in p2
    assert p2.endswith('Bao waves. Dialogue: "Hello!"')
    assert "static shot" in p2  # default camera


@pytest.mark.parametrize("body, message", [
    ("$style $action ${__class__}", "unknown field"),
    ("$style only", "must include"),
    ("cost is $ 5 for $action", "invalid placeholder"),
    ("   ", "empty"),
])
def test_template_validation_rejects_bad_templates(body, message):
    with pytest.raises(TemplateError, match=message):
        validate_template(body)


def test_custom_template_is_accepted_and_rendered():
    body = "[$style] $characters| $action | cam: ${camera}"
    validate_template(body)
    out = render_scene(body, SB, {"action": "Mai runs", "camera": "drone", "character_ids": []}, CHARS)
    assert out == "[cinematic, warm light] | Mai runs | cam: drone"


def test_prompt_length_limit():
    scene = {"action": "x" * (MAX_PROMPT_CHARS + 1), "character_ids": []}
    with pytest.raises(TemplateError, match="limit"):
        render_scene(DEFAULT_TEMPLATE, SB, scene, CHARS)


def test_cache_key_changes_with_every_generation_input():
    base = clip_cache_key("veo", "m", "p", "", "16:9", 1)
    assert base == clip_cache_key("veo", "m", "p", "", "16:9", 1)
    assert len({base,
                clip_cache_key("veo", "m", "p", "", "16:9", 2),
                clip_cache_key("veo", "m", "p", "", "9:16", 1),
                clip_cache_key("veo", "m", "p2", "", "16:9", 1),
                clip_cache_key("veo", "m2", "p", "", "16:9", 1),
                clip_cache_key("veo", "m", "p", "blur", "16:9", 1)}) == 6
