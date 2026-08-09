"""Phase 9 Short/long policy and chunked-long exclusion tests."""

import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

from app.config import Settings
from app.agents.agent4_visuals.services import audio_design_planner as planner
from app.agents.agent4_visuals.services.visual_orchestrator import _is_unsupported_chunked_audio_design


class ShortAudioDesignPolicyTest(unittest.TestCase):
    def test_config_defaults_define_distinct_short_policy(self) -> None:
        config = Settings(_env_file=None)
        self.assertTrue(config.short_audio_design_allow_music)
        self.assertTrue(config.short_audio_design_allow_sfx)
        self.assertFalse(config.short_audio_design_allow_ambience)
        self.assertNotEqual(config.short_audio_design_music_volume, config.audio_design_music_volume)
        self.assertNotEqual(config.short_audio_design_sfx_volume, config.audio_design_sfx_volume)

    def test_short_ambience_is_disabled_while_long_ambience_plans(self) -> None:
        sections = [{"section_type": "body", "section_index": 1, "start_ms": 0, "end_ms": 10_000}]
        beats = [{"audio_start_ms": 0, "audio_end_ms": 10_000, "environment": "forest_nature"}]
        with patch.object(planner.settings, "audio_design_enabled", True), \
             patch.object(planner.settings, "audio_design_allow_ambience", True), \
             patch.object(planner.settings, "short_audio_design_allow_ambience", False), \
             patch.object(planner, "generate_sound_effect_cached", return_value=("cache/a.mp3", 10_000)) as generate:
            short = planner.generate_ambience_for_sections(uuid.uuid4(), sections, beats, is_short_episode=True)
            long = planner.generate_ambience_for_sections(uuid.uuid4(), sections, beats, is_short_episode=False)
        self.assertEqual(short, [])
        self.assertEqual(long[0]["local_path"], "cache/a.mp3")
        self.assertEqual(generate.call_count, 1)

    def test_child_music_inherits_asset_with_short_volume(self) -> None:
        inherited = {"local_path": "cache/parent.mp3", "duration_ms": 60_000, "volume": 0.8}
        with patch.object(planner.settings, "audio_design_enabled", True), \
             patch.object(planner.settings, "audio_design_allow_music", True), \
             patch.object(planner.settings, "short_audio_design_allow_music", True), \
             patch.object(planner.settings, "short_audio_design_music_volume", 0.61), \
             patch.object(planner, "generate_music_cached") as generate:
            result = planner.generate_music_for_content(
                uuid.uuid4(), 45_000, [], inherited=inherited, is_short_episode=True,
            )
        generate.assert_not_called()
        self.assertEqual(result["local_path"], inherited["local_path"])
        self.assertEqual(result["volume"], 0.61)

    def test_short_sfx_is_planned_independently(self) -> None:
        beats = [{"motif": "doorway", "beat_intensity": "high", "section_order": 0}]
        with patch.object(planner.settings, "audio_design_enabled", True), \
             patch.object(planner.settings, "audio_design_allow_sfx", True), \
             patch.object(planner.settings, "short_audio_design_allow_sfx", True), \
             patch.object(planner, "generate_sound_effect_cached", return_value=("cache/child.mp3", 800)) as generate:
            result = planner.generate_sfx_cues_for_language_beats(
                uuid.uuid4(), beats, is_short_episode=True,
            )
        generate.assert_called_once()
        self.assertEqual(result[0]["sfx_local_path"], "cache/child.mp3")

    def test_chunked_parent_is_explicitly_unsupported_but_short_is_not(self) -> None:
        audio = SimpleNamespace(duration_ms=91_000)
        with patch("app.agents.agent4_visuals.services.visual_orchestrator.settings.chunked_render_enabled", True), \
             patch("app.agents.agent4_visuals.services.visual_orchestrator.settings.chunk_duration_sec", 90):
            self.assertTrue(_is_unsupported_chunked_audio_design(SimpleNamespace(is_short_episode=False), audio))
            self.assertFalse(_is_unsupported_chunked_audio_design(SimpleNamespace(is_short_episode=True), audio))


if __name__ == "__main__":
    unittest.main()
