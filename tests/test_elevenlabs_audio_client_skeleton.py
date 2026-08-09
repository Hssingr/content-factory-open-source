"""Runtime proof for Phase 1 of code_report/elevenlabs_audio_design_roadmap.md
— the audio-design feature-flag surface and the shared ElevenLabs
audio-design client's capability table / pure payload / cache-key builders.

Phase 1 scope is foundation-only: config flags default off, and
`app.services.elevenlabs_audio_client` exposes a capability table plus pure,
no-network payload/cache-key builders. These tests prove exactly that
shape, matching the phase's own acceptance criteria: config flags exist and
default off; payload builders produce correct request shapes for known
inputs. (Phase 2 added the module's first live call function,
`generate_sound_effect()`/`_call_sound_effect()` — covered separately in
`tests/test_elevenlabs_audio_client_sfx_call.py`. Phase 3 added the
on-disk cache, `generate_sound_effect_cached()` — covered separately in
`tests/test_elevenlabs_audio_client_cache.py`. Both use a mocked SDK
boundary per CLAUDE.md §19.1; this file stays scoped to the pure,
no-I/O builders Phase 1 shipped.)

No live API calls, no DB (CLAUDE.md §19.1) — every function this file
exercises is pure (no network, no SDK call), so no stubbing is needed here.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from app.services import elevenlabs_audio_client as eac


class ConfigFlagsDefaultOffTest(unittest.TestCase):
    def test_all_four_flags_exist_and_default_false(self) -> None:
        from app.config import Settings

        s = Settings(_env_file=None)
        self.assertFalse(s.audio_design_enabled)
        self.assertFalse(s.audio_design_allow_sfx)
        self.assertFalse(s.audio_design_allow_ambience)
        self.assertFalse(s.audio_design_allow_music)


class CapabilityTableTest(unittest.TestCase):
    def test_capabilities_cover_exactly_sfx_and_music(self) -> None:
        self.assertEqual(set(eac.CAPABILITIES.keys()), {"sfx", "music"})

    def test_sfx_capability_documents_the_real_sdk_constraints(self) -> None:
        sfx = eac.CAPABILITIES["sfx"]
        self.assertEqual(sfx["sdk_method"], "text_to_sound_effects.convert")
        self.assertEqual(sfx["min_duration_sec"], 0.5)
        self.assertEqual(sfx["max_duration_sec"], 30.0)
        self.assertTrue(sfx["supports_loop"])

    def test_music_capability_documents_the_real_sdk_constraints(self) -> None:
        music = eac.CAPABILITIES["music"]
        self.assertEqual(music["sdk_method"], "music.compose")
        self.assertEqual(music["min_length_ms"], 3_000)
        self.assertEqual(music["max_length_ms"], 600_000)
        self.assertEqual(music["section_min_ms"], 3_000)
        self.assertEqual(music["section_max_ms"], 120_000)


class SoundEffectPayloadTest(unittest.TestCase):
    def test_default_payload_shape(self) -> None:
        payload = eac.build_sound_effect_payload("a door slams shut")
        self.assertEqual(payload["text"], "a door slams shut")
        self.assertEqual(payload["loop"], False)
        self.assertEqual(payload["prompt_influence"], 0.3)
        self.assertEqual(payload["model_id"], "eleven_text_to_sound_v2")
        self.assertEqual(payload["output_format"], "mp3_44100_128")
        self.assertNotIn("duration_seconds", payload)

    def test_duration_within_range_passed_through(self) -> None:
        payload = eac.build_sound_effect_payload("rain", duration_seconds=5.0)
        self.assertEqual(payload["duration_seconds"], 5.0)

    def test_duration_below_minimum_is_clamped(self) -> None:
        payload = eac.build_sound_effect_payload("click", duration_seconds=0.1)
        self.assertEqual(payload["duration_seconds"], 0.5)

    def test_duration_above_maximum_is_clamped(self) -> None:
        payload = eac.build_sound_effect_payload("thunder", duration_seconds=999.0)
        self.assertEqual(payload["duration_seconds"], 30.0)

    def test_prompt_influence_override(self) -> None:
        payload = eac.build_sound_effect_payload("wind", prompt_influence=0.9)
        self.assertEqual(payload["prompt_influence"], 0.9)

    def test_loop_true_is_forwarded(self) -> None:
        payload = eac.build_sound_effect_payload("hum", loop=True)
        self.assertTrue(payload["loop"])


class AmbiencePayloadTest(unittest.TestCase):
    def test_ambience_forces_loop_true(self) -> None:
        payload = eac.build_ambience_payload("distant rain on a rooftop")
        self.assertTrue(payload["loop"])

    def test_ambience_reuses_sound_effect_shape(self) -> None:
        payload = eac.build_ambience_payload("forest ambience", duration_seconds=10.0)
        self.assertEqual(payload["text"], "forest ambience")
        self.assertEqual(payload["duration_seconds"], 10.0)
        self.assertEqual(payload["output_format"], "mp3_44100_128")

    def test_ambience_duration_clamped_same_as_sfx(self) -> None:
        payload = eac.build_ambience_payload("wind", duration_seconds=999.0)
        self.assertEqual(payload["duration_seconds"], 30.0)


class MusicPayloadTest(unittest.TestCase):
    def test_default_payload_shape(self) -> None:
        payload = eac.build_music_payload("tense orchestral underscore")
        self.assertEqual(payload["prompt"], "tense orchestral underscore")
        self.assertEqual(payload["force_instrumental"], False)
        self.assertEqual(payload["output_format"], "mp3_44100_128")
        self.assertNotIn("music_length_ms", payload)
        # Precise-mode-only fields must never appear from this builder.
        self.assertNotIn("composition_plan", payload)
        self.assertNotIn("respect_sections_durations", payload)

    def test_music_length_within_range_passed_through(self) -> None:
        payload = eac.build_music_payload("theme", music_length_ms=60_000)
        self.assertEqual(payload["music_length_ms"], 60_000)

    def test_music_length_below_minimum_is_clamped(self) -> None:
        payload = eac.build_music_payload("sting", music_length_ms=100)
        self.assertEqual(payload["music_length_ms"], 3_000)

    def test_music_length_above_maximum_is_clamped(self) -> None:
        payload = eac.build_music_payload("loop", music_length_ms=10_000_000)
        self.assertEqual(payload["music_length_ms"], 600_000)

    def test_force_instrumental_true_is_forwarded(self) -> None:
        payload = eac.build_music_payload("theme", force_instrumental=True)
        self.assertTrue(payload["force_instrumental"])


class CacheKeyMaterialTest(unittest.TestCase):
    def test_deterministic_for_identical_inputs(self) -> None:
        a = eac.build_cache_key_material("sfx", "a door slams", duration_ms=2000)
        b = eac.build_cache_key_material("sfx", "a door slams", duration_ms=2000)
        self.assertEqual(a, b)

    def test_prompt_is_always_present_in_material(self) -> None:
        material = eac.build_cache_key_material("music", "epic theme")
        self.assertIn("epic theme", material)

    def test_loop_and_non_loop_never_collide_for_identical_prompt(self) -> None:
        """The exact Phase 3 requirement: a looped ambience request and a
        non-looped SFX request for the identical prompt text must produce
        different cache keys."""
        looped = eac.build_cache_key_material("ambience", "rain", loop=True)
        not_looped = eac.build_cache_key_material("sfx", "rain", loop=False)
        self.assertNotEqual(looped, not_looped)

    def test_different_asset_types_never_collide(self) -> None:
        sfx_key = eac.build_cache_key_material("sfx", "same prompt text")
        music_key = eac.build_cache_key_material("music", "same prompt text")
        ambience_key = eac.build_cache_key_material("ambience", "same prompt text")
        self.assertEqual(len({sfx_key, music_key, ambience_key}), 3)

    def test_different_durations_never_collide(self) -> None:
        a = eac.build_cache_key_material("music", "theme", duration_ms=30_000)
        b = eac.build_cache_key_material("music", "theme", duration_ms=60_000)
        self.assertNotEqual(a, b)

    def test_cache_key_extra_namespaces_the_material(self) -> None:
        base = eac.build_cache_key_material("sfx", "click")
        namespaced = eac.build_cache_key_material("sfx", "click", cache_key_extra="content-abc")
        self.assertNotEqual(base, namespaced)
        self.assertIn("content-abc", namespaced)


class NoUnexpectedPipelineWiringTest(unittest.TestCase):
    """No agent imported or called this module through Phase 4 (render-layer
    plumbing proof-of-concept only). Phase 5 (the v1 deterministic SFX-cue
    planner) is the roadmap's own documented point where real wiring begins
    — CLAUDE.md §7.9's own rule is "real planner-driven generation begins at
    Phase 5+" — so `app/agents/agent4_visuals/services/audio_design_planner.py`
    is now the single, intentional, real caller.

    Statically parses every .py file under app/agents/ and app/scheduler/ and
    asserts no file OTHER than that one expected planner module references
    elevenlabs_audio_client — cheaper and more reliable than a live import
    check, and needs no packages installed beyond the stdlib. Extend
    `_EXPECTED_CALLERS` if a later phase adds another real caller (e.g. an
    Ambience/Music planner reusing the same client) — never let this test
    silently start ignoring a new, unreviewed wiring site."""

    _EXPECTED_CALLERS = frozenset({
        "app/agents/agent4_visuals/services/audio_design_planner.py",
    })

    def test_no_agent_or_scheduler_module_references_the_client_unexpectedly(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        offending: list[str] = []
        for base in (repo_root / "app" / "agents", repo_root / "app" / "scheduler"):
            for py_file in base.rglob("*.py"):
                source = py_file.read_text(encoding="utf-8")
                if "elevenlabs_audio_client" not in source:
                    continue
                rel = str(py_file.relative_to(repo_root))
                if rel not in self._EXPECTED_CALLERS:
                    offending.append(rel)
        self.assertEqual(offending, [], f"unexpected early wiring in: {offending}")

    def test_expected_caller_really_does_reference_the_client(self) -> None:
        """Guards the other direction: if the planner module is ever
        renamed/moved, this test fails loud instead of the allow-list above
        silently becoming a no-op."""
        repo_root = Path(__file__).resolve().parents[1]
        for rel in self._EXPECTED_CALLERS:
            source = (repo_root / rel).read_text(encoding="utf-8")
            self.assertIn("elevenlabs_audio_client", source, rel)

    def test_client_module_has_phase7_music_call_function(self) -> None:
        """Phase 7 adds the Music call after the Phase 1 pure builder."""
        self.assertTrue(callable(eac._call_music_compose))
        self.assertTrue(callable(eac.generate_music))
        self.assertTrue(callable(eac.generate_music_cached))

    def test_build_cache_key_material_itself_stays_a_pure_string_builder(self) -> None:
        """Phase 3 added a real on-disk cache (generate_sound_effect_cached()),
        but build_cache_key_material() (Phase 1) itself must stay a pure,
        no-I/O string builder — hashing and disk access live only in the
        Phase 3 caching function, covered separately in
        tests/test_elevenlabs_audio_client_cache.py."""
        material = eac.build_cache_key_material("sfx", "a door slams")
        self.assertIsInstance(material, str)


if __name__ == "__main__":
    unittest.main()
