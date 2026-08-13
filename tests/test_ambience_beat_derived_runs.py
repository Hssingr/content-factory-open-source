"""Runtime proof for beat-derived ambience scene runs — live-canary fix,
prisoners/forgery counterfeiting review
(code_report/short_form_review_feedback_gap_analysis.md finding 7).

Root cause: `plan_ambience_for_sections()` picks one ambience texture per
entry in `section_boundaries`. A Short's script has no `[INTRO]`/
`[SECTION N]`/`[OUTRO]` markers (flat, unsectioned narration — CLAUDE.md
§5.2/§9.6), so `AudioFile.section_boundaries` collapses to exactly one
entry spanning the whole video (`_split_script_into_section_units()` in
`agent3_audio/services/tts.py` returns a single unit for unmarked text) —
meaning ambience was structurally limited to ONE static clip for an entire
Short regardless of how many distinct physical settings the beats actually
visit. `_environment_runs_from_beats()` derives real per-scene windows
from the already-timestamped beats' own `environment` field instead, and
`generate_ambience_for_sections()` falls back to it whenever
`section_boundaries` has 0 or 1 real entries.

No live external API calls anywhere (CLAUDE.md §19.1) — the paid
ElevenLabs boundary (`generate_sound_effect_cached`) is always stubbed.
"""

import unittest
import uuid
from unittest.mock import patch

from app.agents.agent4_visuals.services import audio_design_planner as planner
from app.agents.agent4_visuals.services.audio_design_planner import (
    _environment_runs_from_beats,
    _MIN_AMBIENCE_RUN_MS,
)


def _beat(start_ms: int, end_ms: int, environment: str) -> dict:
    return {"audio_start_ms": start_ms, "audio_end_ms": end_ms, "environment": environment}


class EnvironmentRunsFromBeatsTest(unittest.TestCase):
    def test_groups_consecutive_same_environment_beats_into_one_run(self):
        beats = [
            _beat(0, 5000, "corridor_interior"),
            _beat(5000, 10000, "corridor_interior"),
            _beat(10000, 20000, "industrial"),
            _beat(20000, 30000, "industrial"),
            _beat(30000, 40000, "open_landscape"),
        ]
        runs = _environment_runs_from_beats(beats)
        self.assertEqual(len(runs), 3)
        self.assertEqual([(r["start_ms"], r["end_ms"]) for r in runs], [(0, 10000), (10000, 30000), (30000, 40000)])
        # Contiguous, no gap/overlap.
        for a, b in zip(runs, runs[1:]):
            self.assertEqual(a["end_ms"], b["start_ms"])
        self.assertEqual([r["section_type"] for r in runs], ["scene", "scene", "scene"])
        self.assertEqual([r["section_index"] for r in runs], [0, 1, 2])

    def test_a_scene_that_visits_prison_print_shop_and_river_produces_three_runs(self):
        # The exact narrative shape from the review: prison -> print shop ->
        # riverside -> back to prison.
        beats = [
            _beat(0, 8000, "corridor_interior"),
            _beat(8000, 20000, "industrial"),
            _beat(20000, 30000, "open_landscape"),
            _beat(30000, 45000, "corridor_interior"),
        ]
        runs = _environment_runs_from_beats(beats)
        self.assertEqual(len(runs), 4)
        self.assertEqual(runs[0]["end_ms"], 8000)
        self.assertEqual(runs[-1]["start_ms"], 30000)
        self.assertEqual(runs[-1]["end_ms"], 45000)

    def test_a_brief_stray_environment_blip_is_folded_into_a_neighbor(self):
        # A single 1.5s misclassified beat between two long "industrial" runs
        # must not force its own tiny ambience switch.
        beats = [
            _beat(0, 15000, "industrial"),
            _beat(15000, 16500, "urban_street"),  # blip, well under the floor
            _beat(16500, 30000, "industrial"),
        ]
        runs = _environment_runs_from_beats(beats)
        self.assertEqual(len(runs), 1)
        self.assertEqual((runs[0]["start_ms"], runs[0]["end_ms"]), (0, 30000))

    def test_a_short_first_run_folds_forward_into_the_next_run(self):
        beats = [
            _beat(0, 1000, "urban_street"),  # short first run, under the floor
            _beat(1000, 20000, "industrial"),
        ]
        runs = _environment_runs_from_beats(beats)
        self.assertEqual(len(runs), 1)
        self.assertEqual((runs[0]["start_ms"], runs[0]["end_ms"]), (0, 20000))
        # Runs carry no "environment" key themselves — plan_ambience_for_sections()
        # re-derives the dominant environment per window via _section_environment().
        self.assertNotIn("environment", runs[0])

    def test_single_environment_whole_video_produces_one_run(self):
        beats = [_beat(0, 10000, "indoor_office"), _beat(10000, 20000, "indoor_office")]
        runs = _environment_runs_from_beats(beats)
        self.assertEqual(len(runs), 1)
        self.assertEqual((runs[0]["start_ms"], runs[0]["end_ms"]), (0, 20000))

    def test_empty_beats_returns_empty_runs(self):
        self.assertEqual(_environment_runs_from_beats([]), [])

    def test_runs_are_real_enough_to_earn_their_own_ambience_prompt(self):
        beats = [
            _beat(0, 10000, "corridor_interior"),
            _beat(10000, 25000, "industrial"),
        ]
        runs = _environment_runs_from_beats(beats)
        planned = planner.plan_ambience_for_sections(runs, beats)
        self.assertEqual(len(planned), 2)
        self.assertNotEqual(planned[0]["prompt"], planned[1]["prompt"])


class GenerateAmbienceForSectionsFallbackTest(unittest.TestCase):
    def test_flat_short_with_one_tts_boundary_falls_back_to_beat_derived_runs(self):
        # Exactly what a real flat, unsectioned Short's AudioFile.section_boundaries
        # looks like — one entry spanning the whole video.
        flat_section_boundaries = [
            {"section_type": None, "section_index": None, "start_ms": 0, "end_ms": 40000},
        ]
        beats = [
            _beat(0, 10000, "corridor_interior"),
            _beat(10000, 25000, "industrial"),
            _beat(25000, 40000, "open_landscape"),
        ]
        with patch.object(planner.settings, "audio_design_enabled", True), \
             patch.object(planner.settings, "audio_design_allow_ambience", True), \
             patch.object(planner.settings, "short_audio_design_allow_ambience", True), \
             patch.object(planner, "generate_sound_effect_cached", return_value=("cache/x.mp3", 30_000)) as call:
            result = planner.generate_ambience_for_sections(
                uuid.uuid4(), flat_section_boundaries, beats, is_short_episode=True,
            )
        # Three distinct scene-derived ambience assignments, not one.
        self.assertEqual(len(result), 3)
        self.assertEqual(call.call_count, 3)

    def test_empty_section_boundaries_also_falls_back(self):
        beats = [_beat(0, 10000, "corridor_interior"), _beat(10000, 20000, "industrial")]
        with patch.object(planner.settings, "audio_design_enabled", True), \
             patch.object(planner.settings, "audio_design_allow_ambience", True), \
             patch.object(planner.settings, "short_audio_design_allow_ambience", True), \
             patch.object(planner, "generate_sound_effect_cached", return_value=("cache/x.mp3", 30_000)):
            result = planner.generate_ambience_for_sections(uuid.uuid4(), [], beats, is_short_episode=True)
        self.assertEqual(len(result), 2)

    def test_real_multi_section_parent_boundaries_are_used_as_is_not_beat_derived(self):
        # A parent long-form AudioFile always has 2+ real section entries
        # (INTRO + at least one SECTION + OUTRO) — must never be overridden
        # by the beat-derived fallback.
        parent_sections = [
            {"section_type": "intro", "section_index": None, "start_ms": 0, "end_ms": 12_000},
            {"section_type": "body", "section_index": 1, "start_ms": 12_000, "end_ms": 47_000},
        ]
        beats = [
            _beat(0, 12_000, "forest_nature"),
            _beat(12_000, 47_000, "indoor_office"),
        ]
        with patch.object(planner.settings, "audio_design_enabled", True), \
             patch.object(planner.settings, "audio_design_allow_ambience", True), \
             patch.object(planner, "generate_sound_effect_cached", return_value=("cache/x.mp3", 30_000)):
            result = planner.generate_ambience_for_sections(uuid.uuid4(), parent_sections, beats)
        self.assertEqual([(r["start_ms"], r["end_ms"]) for r in result], [(0, 12_000), (12_000, 47_000)])

    def test_disabled_settings_still_return_empty_before_any_fallback_logic_runs(self):
        beats = [_beat(0, 10000, "corridor_interior")]
        result = planner.generate_ambience_for_sections(uuid.uuid4(), [], beats, is_short_episode=True)
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
