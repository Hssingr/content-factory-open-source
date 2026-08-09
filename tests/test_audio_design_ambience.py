"""Phase 6 deterministic ambience planning, persistence shapes, and props."""

import unittest
import uuid
from unittest.mock import patch

from app.agents.agent4_visuals.services import audio_design_planner as planner
from app.agents.agent5_render.services.remotion_builder import _build_ambience_props


class AmbiencePlannerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sections = [
            {"section_type": "intro", "section_index": 0, "start_ms": 0, "end_ms": 12_000},
            {"section_type": "body", "section_index": 1, "start_ms": 12_000, "end_ms": 47_000},
        ]
        self.beats = [
            {"audio_start_ms": 0, "audio_end_ms": 12_000, "environment": "forest_nature"},
            {"audio_start_ms": 12_000, "audio_end_ms": 47_000, "environment": "indoor_office"},
        ]

    def test_plans_one_environment_appropriate_bed_per_real_section(self) -> None:
        result = planner.plan_ambience_for_sections(self.sections, self.beats)
        self.assertEqual([(x["start_ms"], x["end_ms"]) for x in result], [(0, 12_000), (12_000, 47_000)])
        self.assertIn("forest", result[0]["prompt"])
        self.assertIn("office", result[1]["prompt"])
        self.assertTrue(all(x["loop"] for x in result))

    def test_generation_requests_30_second_loop_tiles_and_fails_open(self) -> None:
        with patch.object(planner.settings, "audio_design_enabled", True), \
             patch.object(planner.settings, "audio_design_allow_ambience", True), \
             patch.object(planner, "generate_sound_effect_cached", side_effect=[("cache/a.mp3", 30_000), RuntimeError("quota")]) as call:
            result = planner.generate_ambience_for_sections(uuid.uuid4(), self.sections, self.beats)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["local_path"], "cache/a.mp3")
        self.assertEqual(call.call_args_list[0].kwargs["asset_type"], "ambience")
        self.assertEqual(call.call_args_list[0].kwargs["duration_seconds"], 30.0)

    def test_child_reuses_parent_asset_with_child_timing(self) -> None:
        inherited = [{**self.sections[0], "local_path": "cache/parent.mp3", "duration_ms": 29_900, "prompt": "parent room", "environment": "other"}]
        with patch.object(planner.settings, "audio_design_enabled", True), \
             patch.object(planner.settings, "audio_design_allow_ambience", True), \
             patch.object(planner, "generate_sound_effect_cached", return_value=("cache/new.mp3", 30_000)):
            result = planner.generate_ambience_for_sections(uuid.uuid4(), self.sections[:1], self.beats, inherited=inherited)
        self.assertEqual(result[0]["local_path"], "cache/parent.mp3")
        self.assertEqual((result[0]["start_ms"], result[0]["end_ms"]), (0, 12_000))

    def test_props_emit_timed_looping_track_list(self) -> None:
        props = _build_ambience_props([{
            "path": "cache/a.mp3", "start_ms": 12_000, "end_ms": 47_000, "volume": 0.28,
        }])
        self.assertEqual(props, [{
            "src": "cache/a.mp3", "start_ms": 12_000, "duration_ms": 35_000,
            "volume": 0.28, "loop": True,
        }])


if __name__ == "__main__":
    unittest.main()
