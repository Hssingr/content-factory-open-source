"""Phase 7 deterministic music planning and inheritance tests."""

import unittest
import uuid
from unittest.mock import patch

from app.agents.agent4_visuals.services import audio_design_planner as planner
from app.agents.agent5_render.services.remotion_builder import _build_music_props


class MusicPlannerTest(unittest.TestCase):
    sections = [
        {"section_type": "intro", "section_index": 0, "start_ms": 0, "end_ms": 5_000},
        {"section_type": "body", "section_index": 1, "start_ms": 5_000, "end_ms": 40_000},
        {"section_type": "outro", "section_index": 4, "start_ms": 40_000, "end_ms": 50_000},
    ]

    def test_prompt_reuses_delivery_arc_and_channel_context(self) -> None:
        prompt = planner.build_music_prompt(self.sections, channel_niche="true crime", channel_tone="dark")
        self.assertIn("true crime, dark", prompt)
        self.assertIn("curious", prompt)
        self.assertIn("tense", prompt)
        self.assertIn("somber", prompt)
        self.assertIn("No vocals", prompt)

    def test_generation_is_gated_and_measured_result_is_persistable(self) -> None:
        with patch.object(planner.settings, "audio_design_enabled", True), \
             patch.object(planner.settings, "audio_design_allow_music", True), \
             patch.object(planner, "generate_music_cached", return_value=("cache/music.mp3", 49_220)) as call:
            result = planner.generate_music_for_content(
                uuid.uuid4(), 50_000, self.sections, channel_niche="history", channel_tone="serious",
            )
        self.assertEqual(result["local_path"], "cache/music.mp3")
        self.assertEqual(result["requested_duration_ms"], 50_000)
        self.assertEqual(result["duration_ms"], 49_220)
        self.assertTrue(call.call_args.kwargs["force_instrumental"])
        self.assertEqual(_build_music_props(result)["src"], "cache/music.mp3")

    def test_child_inherits_parent_score_without_provider_call(self) -> None:
        inherited = {"local_path": "cache/parent.mp3", "duration_ms": 60_000, "volume": 0.22}
        with patch.object(planner.settings, "audio_design_enabled", True), \
             patch.object(planner.settings, "audio_design_allow_music", True), \
             patch.object(planner, "generate_music_cached") as generate:
            result = planner.generate_music_for_content(uuid.uuid4(), 45_000, self.sections, inherited=inherited)
        generate.assert_not_called()
        self.assertEqual(result, inherited)

    def test_failure_is_nonfatal(self) -> None:
        with patch.object(planner.settings, "audio_design_enabled", True), \
             patch.object(planner.settings, "audio_design_allow_music", True), \
             patch.object(planner, "generate_music_cached", side_effect=RuntimeError("quota")):
            self.assertIsNone(planner.generate_music_for_content(uuid.uuid4(), 50_000, self.sections))


if __name__ == "__main__":
    unittest.main()
