"""Live-canary fix, content 3ff882b4-6852-4e7e-a854-c638402b8273 (real run):

The v1 deterministic SFX planner fires a cue on every beat whose motif
qualifies (CLAUDE.md §7.9), independently of any other beat — on a story
whose storyboard naturally produces many beats of one qualifying motif (a
hoarding story has many "object" beats), this let cues cluster only a few
seconds apart: this run's real 87s Short fired 11 cues, including three
inside a single 6-second window (58.3s/61.3s/64.3s), reusing only 3 distinct
underlying sounds — an audibly repetitive "clunk-clunk-clunk" rather than
deliberate sound design.

`_apply_sfx_cue_spacing()` (called from `plan_sfx_cues_for_beats()`, before
any paid generation call) enforces a minimum real-time gap
(`settings.audio_design_min_sfx_spacing_ms`, default 6000ms) between kept
cues — a deterministic, no-AI-call thinning pass, consistent with the rest
of this v1 planner.
"""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.modules.setdefault("fal_client", SimpleNamespace(SyncClient=None, FalClientError=Exception))
sys.modules.setdefault("elevenlabs", SimpleNamespace(ElevenLabs=object))
sys.modules.setdefault("elevenlabs.types", SimpleNamespace(VoiceSettings=object))
sys.modules.setdefault("openai", SimpleNamespace(OpenAI=object))

from app.config import settings
from app.agents.agent4_visuals.services.audio_design_planner import (
    _apply_sfx_cue_spacing,
    plan_sfx_cues_for_beats,
)


def _beat(order: int, *, motif: str, beat_intensity: str, audio_start_ms: int) -> dict:
    return {
        "beat_order": order,
        "section_order": order,
        "audio_start_ms": audio_start_ms,
        "audio_end_ms": audio_start_ms + 2000,
        "motif": motif,
        "beat_intensity": beat_intensity,
    }


class ApplySfxCueSpacingUnit(unittest.TestCase):
    def test_cues_within_the_window_are_thinned_to_one(self):
        beats = [
            {"beat_order": 0, "audio_start_ms": 0, "sfx_prompt": "a", "beat_intensity": "medium"},
            {"beat_order": 1, "audio_start_ms": 3000, "sfx_prompt": "b", "beat_intensity": "medium"},
            {"beat_order": 2, "audio_start_ms": 5900, "sfx_prompt": "c", "beat_intensity": "medium"},
        ]
        out = _apply_sfx_cue_spacing(beats, min_spacing_ms=6000)
        prompts = [b["sfx_prompt"] for b in out]
        # Only the first beat's cue survives — beats 1 and 2 both fall
        # inside the 6s window measured from the last KEPT cue (0ms).
        self.assertEqual(prompts, ["a", "", ""])

    def test_window_re_baselines_only_on_a_kept_cue(self):
        # beat1 (3000ms) collides with beat0 and is dropped; beat2 (7000ms)
        # must be measured against beat0 (the last KEPT cue, at 0ms), not
        # against the dropped beat1 — 7000 - 0 = 7000 >= 6000, so it survives.
        beats = [
            {"beat_order": 0, "audio_start_ms": 0, "sfx_prompt": "a", "beat_intensity": "medium"},
            {"beat_order": 1, "audio_start_ms": 3000, "sfx_prompt": "b", "beat_intensity": "medium"},
            {"beat_order": 2, "audio_start_ms": 7000, "sfx_prompt": "c", "beat_intensity": "medium"},
        ]
        out = _apply_sfx_cue_spacing(beats, min_spacing_ms=6000)
        prompts = [b["sfx_prompt"] for b in out]
        self.assertEqual(prompts, ["a", "", "c"])

    def test_higher_intensity_cue_wins_a_collision(self):
        beats = [
            {"beat_order": 0, "audio_start_ms": 0, "sfx_prompt": "low one", "beat_intensity": "medium"},
            {"beat_order": 1, "audio_start_ms": 2000, "sfx_prompt": "high one", "beat_intensity": "high"},
        ]
        out = _apply_sfx_cue_spacing(beats, min_spacing_ms=6000)
        prompts = [b["sfx_prompt"] for b in out]
        # The later, higher-intensity cue displaces the earlier, lower one.
        self.assertEqual(prompts, ["", "high one"])

    def test_earlier_wins_on_an_intensity_tie(self):
        beats = [
            {"beat_order": 0, "audio_start_ms": 0, "sfx_prompt": "first", "beat_intensity": "high"},
            {"beat_order": 1, "audio_start_ms": 2000, "sfx_prompt": "second", "beat_intensity": "high"},
        ]
        out = _apply_sfx_cue_spacing(beats, min_spacing_ms=6000)
        prompts = [b["sfx_prompt"] for b in out]
        self.assertEqual(prompts, ["first", ""])

    def test_beats_with_no_planned_cue_never_participate(self):
        beats = [
            {"beat_order": 0, "audio_start_ms": 0, "sfx_prompt": "", "beat_intensity": "high"},
            {"beat_order": 1, "audio_start_ms": 500, "sfx_prompt": "a", "beat_intensity": "medium"},
        ]
        out = _apply_sfx_cue_spacing(beats, min_spacing_ms=6000)
        self.assertEqual(out[1]["sfx_prompt"], "a")

    def test_beyond_spacing_window_both_survive(self):
        beats = [
            {"beat_order": 0, "audio_start_ms": 0, "sfx_prompt": "a", "beat_intensity": "medium"},
            {"beat_order": 1, "audio_start_ms": 10_000, "sfx_prompt": "b", "beat_intensity": "medium"},
        ]
        out = _apply_sfx_cue_spacing(beats, min_spacing_ms=6000)
        self.assertEqual([b["sfx_prompt"] for b in out], ["a", "b"])

    def test_zero_or_negative_spacing_disables_the_pass(self):
        beats = [
            {"beat_order": 0, "audio_start_ms": 0, "sfx_prompt": "a", "beat_intensity": "medium"},
            {"beat_order": 1, "audio_start_ms": 100, "sfx_prompt": "b", "beat_intensity": "medium"},
        ]
        out = _apply_sfx_cue_spacing(beats, min_spacing_ms=0)
        self.assertEqual([b["sfx_prompt"] for b in out], ["a", "b"])

    def test_does_not_mutate_input(self):
        beats = [
            {"beat_order": 0, "audio_start_ms": 0, "sfx_prompt": "a", "beat_intensity": "medium"},
            {"beat_order": 1, "audio_start_ms": 100, "sfx_prompt": "b", "beat_intensity": "medium"},
        ]
        original = [dict(b) for b in beats]
        _apply_sfx_cue_spacing(beats, min_spacing_ms=6000)
        self.assertEqual(beats, original)

    def test_defaults_to_settings_value(self):
        with patch.object(settings, "audio_design_min_sfx_spacing_ms", 1000):
            beats = [
                {"beat_order": 0, "audio_start_ms": 0, "sfx_prompt": "a", "beat_intensity": "medium"},
                {"beat_order": 1, "audio_start_ms": 500, "sfx_prompt": "b", "beat_intensity": "medium"},
                {"beat_order": 2, "audio_start_ms": 1500, "sfx_prompt": "c", "beat_intensity": "medium"},
            ]
            out = _apply_sfx_cue_spacing(beats)
        self.assertEqual([b["sfx_prompt"] for b in out], ["a", "", "c"])


class RealContentReproductionTest(unittest.TestCase):
    """Reproduces the exact 3ff882b4 cue timeline (11 cues, 3 within 6s) and
    proves plan_sfx_cues_for_beats() — the real, wired entrypoint — thins it."""

    def test_3ff882_style_cluster_is_thinned(self):
        # Real content's qualifying beat_order/motif/intensity/audio_start_ms,
        # abbreviated to just the fields the planner reads.
        real_beats = [
            _beat(0, motif="doorway", beat_intensity="high", audio_start_ms=0),
            _beat(8, motif="object", beat_intensity="medium", audio_start_ms=27_000),
            _beat(9, motif="object", beat_intensity="high", audio_start_ms=31_000),
            _beat(13, motif="object", beat_intensity="high", audio_start_ms=45_320),
            _beat(18, motif="object", beat_intensity="medium", audio_start_ms=55_320),
            _beat(20, motif="object", beat_intensity="high", audio_start_ms=58_320),
            _beat(22, motif="object", beat_intensity="high", audio_start_ms=61_320),
            _beat(24, motif="object", beat_intensity="medium", audio_start_ms=64_296),
            _beat(26, motif="object", beat_intensity="medium", audio_start_ms=69_900),
            _beat(30, motif="object", beat_intensity="medium", audio_start_ms=80_980),
            _beat(32, motif="doorway", beat_intensity="high", audio_start_ms=85_280),
        ]
        planned = plan_sfx_cues_for_beats(real_beats)
        kept_orders = [b["beat_order"] for b in planned if b["sfx_prompt"]]

        # 11 raw cues thinned down under the default 6s spacing — no two
        # kept cues within 6s of each other anywhere in the result.
        self.assertLess(len(kept_orders), 11)
        kept_starts = [b["audio_start_ms"] for b in planned if b["sfx_prompt"]]
        for earlier, later in zip(kept_starts, kept_starts[1:]):
            self.assertGreaterEqual(later - earlier, settings.audio_design_min_sfx_spacing_ms)
        # The worst real cluster (58.3s/61.3s/64.3s, 3 cues in 6s) no longer
        # ships all three.
        self.assertLess(
            sum(1 for s in kept_starts if 58_000 <= s <= 65_000), 3,
        )


if __name__ == "__main__":
    unittest.main()
