"""Static proof that the storyboard prompt (v5.8) explicitly forbids
non-adjacent duplicate hints and dense-passage over-segmentation — the
prompt-side half of the live-canary fix (content 3ff882b4-6852-4e7e-a854-
c638402b8273); the deterministic Python-side backstop is
storyboard._blank_non_adjacent_duplicate_hints(), proven separately in
tests/test_storyboard_duplicate_hint_blanking.py.
"""

from app.agents.agent4_visuals.system_prompt import (
    PROMPT_VERSION,
    _STORYBOARD_SYSTEM_PROMPT,
)


def test_prompt_version_bumped():
    assert tuple(map(int, PROMPT_VERSION.split("."))) >= (5, 8)


def test_prompt_forbids_non_adjacent_duplicate_hints():
    lowered = _STORYBOARD_SYSTEM_PROMPT.lower()
    assert "not consecutive" in lowered or "no matter how far apart" in lowered
    assert "duplicate of any other" in lowered


def test_prompt_warns_against_dense_passage_over_segmentation():
    lowered = _STORYBOARD_SYSTEM_PROMPT.lower()
    assert "over-segmented" in lowered
    assert "fast, short-clause passage" in lowered
