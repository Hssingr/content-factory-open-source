"""Static proof that the storyboard prompt (v5.9) explicitly forbids
splitting a single reveal/climax clause across two beats' hints — the
prompt-side half of the live-canary fix (content 8087411a-73ec-42e5-9665-
2c61b78da068); the deterministic Python-side backstop for the Short hook
window specifically is storyboard._split_bundled_hook_beats() plus
_apply_visual_hold_cap()'s hook-window forcing override, proven separately
in tests/test_storyboard_hook_bundled_beat_split.py and
tests/test_parent_visual_hold_cap.py.
"""

from app.agents.agent4_visuals.system_prompt import (
    PROMPT_VERSION,
    _STORYBOARD_SYSTEM_PROMPT,
)


def test_prompt_version_bumped():
    assert tuple(map(int, PROMPT_VERSION.split("."))) >= (5, 9)


def test_prompt_forbids_splitting_a_climax_clause_across_beats():
    lowered = _STORYBOARD_SYSTEM_PROMPT.lower()
    assert "climax clause" in lowered or "climax/reveal clause" in lowered or "reveal/climax clause" in lowered
    assert "fully contained within one beat" in lowered


def test_prompt_explains_the_seam_must_land_after_the_climax():
    lowered = _STORYBOARD_SYSTEM_PROMPT.lower()
    assert "seam" in lowered
    assert "never inside them" in lowered or "after the climax" in lowered


def test_prompt_still_carries_the_pre_existing_reveal_ownership_rule():
    # Regression guard: the new rule is additive, not a replacement for the
    # existing per-beat reveal-depiction rule immediately above it.
    lowered = _STORYBOARD_SYSTEM_PROMPT.lower()
    assert "sensory reveal" in lowered
    assert "do not show an earlier callback instead" in lowered
