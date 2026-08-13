"""Runtime proof for Phase 5 of code_report/elevenlabs_audio_design_roadmap.md
— the v1 deterministic SFX-cue planner (motif/beat_intensity -> prompt ->
generated cue), replacing Phase 4's hand-fed fixture with real,
pipeline-driven cues.

Unit tests exercise the pure/impure planner functions directly (only the
paid `generate_sound_effect_cached()` boundary is ever mocked — CLAUDE.md
§19.1). The integration test drives the REAL
`_apply_audio_design_sfx_cues()` against a fake (in-memory, no SQL) DB
session built from real `VideoSection` ORM instances — same precedent as
`tests/test_stale_visuals_guard.py`'s `_FakeDb` — proving the real
`_beat_extras()`/`_save_video_sections()`/`load_video_sections()` (shared
loader, roadmap 6.5) round trip, and that a cue this planner persists is
the exact cue `build_main_props()` (Phase 4, CLAUDE.md §7.9) reads back.

No live external API calls anywhere.
"""

from __future__ import annotations

import json
import sys
import unittest
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.modules.setdefault("fal_client", SimpleNamespace(SyncClient=None, FalClientError=Exception))
sys.modules.setdefault("elevenlabs", SimpleNamespace(ElevenLabs=object))
sys.modules.setdefault("elevenlabs.types", SimpleNamespace(VoiceSettings=object))
sys.modules.setdefault("openai", SimpleNamespace(OpenAI=object))

from app.config import settings
from app.models import VideoSection
from app.agents.agent4_visuals.services import audio_design_planner as planner
from app.agents.agent4_visuals.services.audio_design_planner import (
    _is_somber_beat_content,
    extract_resolved_sfx_cues,
    generate_sfx_cues_for_language_beats,
    plan_sfx_cues_for_beats,
    plan_sfx_prompt,
    plan_story_specific_sfx_prompt,
    resolve_sfx_cues_for_beats,
)
from app.agents.agent4_visuals.services.visual_orchestrator import (
    _apply_audio_design_sfx_cues,
    _beat_extras,
    run_visual_generation,
)
from app.services.video_sections import load_video_sections
from app.agents.agent5_render.services.remotion_builder import build_main_props


def _beat(order: int, **overrides) -> dict:
    beat = {
        "beat_order": order,
        "section_order": order,
        "audio_start_ms": order * 3000,
        "audio_end_ms": (order + 1) * 3000,
        "script_text": f"narration {order}",
        "visual_intent": f"intent {order}",
        "visual_type": "b-roll",
        "visual_category": "object",
        "environment": "indoor_office",
        "flux_prompt": f"concrete subject {order}, wide shot, photorealistic",
        "effect": "cut",
        "color_grade": "desaturated",
        "transition_to_next": "cut",
        "motif": "object",
        "beat_intensity": "medium",
        "suggested_duration_sec": 3.0,
        "media_strategy": "flux_generated",
        "media_url": "cache/parent-id/abc.jpg",
        "media_type": "image",
    }
    beat.update(overrides)
    return beat


# ── Pure planning-table tests ────────────────────────────────────────────

class PlanSfxPromptTest(unittest.TestCase):
    def test_known_motif_and_intensity_returns_template(self):
        result = plan_sfx_prompt("doorway", "high")
        self.assertEqual(result, "a heavy door slamming shut abruptly")

    def test_same_motif_different_intensity_returns_different_template(self):
        high = plan_sfx_prompt("doorway", "high")
        low = plan_sfx_prompt("doorway", "low")
        self.assertNotEqual(high, low)

    def test_unmapped_motif_returns_empty_string_not_none(self):
        result = plan_sfx_prompt("face", "high")
        self.assertEqual(result, "")
        self.assertIsInstance(result, str)

    def test_unrecognized_intensity_returns_empty_string(self):
        result = plan_sfx_prompt("doorway", "extreme")
        self.assertEqual(result, "")

    def test_empty_motif_returns_empty_string(self):
        self.assertEqual(plan_sfx_prompt("", "high"), "")

    def test_deterministic_same_input_same_output(self):
        results = {plan_sfx_prompt("clock", "medium") for _ in range(10)}
        self.assertEqual(len(results), 1)


class PlanSfxCuesForBeatsTest(unittest.TestCase):
    def test_qualifying_beat_gets_prompt_and_pending_path(self):
        beats = [_beat(0, motif="phone", beat_intensity="high")]
        planned = plan_sfx_cues_for_beats(beats)
        self.assertEqual(planned[0]["sfx_prompt"], "a phone ringing loudly and insistently")
        self.assertEqual(planned[0]["sfx_local_path"], "")
        self.assertEqual(planned[0]["sfx_duration_ms"], 0)

    def test_non_qualifying_beat_gets_empty_prompt(self):
        beats = [_beat(0, motif="document", beat_intensity="high")]
        planned = plan_sfx_cues_for_beats(beats)
        self.assertEqual(planned[0]["sfx_prompt"], "")

    def test_does_not_mutate_input_beats(self):
        beats = [_beat(0, motif="doorway", beat_intensity="high")]
        original_keys = set(beats[0].keys())
        plan_sfx_cues_for_beats(beats)
        self.assertEqual(set(beats[0].keys()), original_keys)

    def test_preserves_beat_order_and_count(self):
        beats = [_beat(0, motif="doorway"), _beat(1, motif="clock"), _beat(2, motif="face")]
        planned = plan_sfx_cues_for_beats(beats)
        self.assertEqual([b["section_order"] for b in planned], [0, 1, 2])


class SomberBeatContentSuppressionTest(unittest.TestCase):
    """Live-canary fix (content 254c2605-c5e6-494f-b15e-9d8e52b1558e): a
    beat_intensity="high" gravestone/memorial beat was firing the object/high
    "heavy object dropping and clattering" cue verbatim."""

    def test_gravestone_beat_detected_as_somber(self):
        beat = _beat(
            0, motif="object", beat_intensity="high",
            visual_intent="A row of period gravestones in a North End cemetery, "
                           "worn and modest, stands as the aftermath.",
        )
        self.assertTrue(_is_somber_beat_content(beat))

    def test_ordinary_object_beat_not_flagged_somber(self):
        beat = _beat(
            0, motif="object", beat_intensity="high",
            visual_intent="The first violent rupture: the tank's steel skin "
                           "begins to split, a sudden shock moment.",
        )
        self.assertFalse(_is_somber_beat_content(beat))

    def test_keyword_checked_case_insensitively_and_with_word_boundaries(self):
        self.assertTrue(_is_somber_beat_content(_beat(0, visual_intent="A single GRAVESTONE stands alone.")))
        # "engraved" contains "grave" as a substring but is not the word "grave".
        self.assertFalse(_is_somber_beat_content(_beat(0, visual_intent="An engraved silver ring.")))

    def test_checks_flux_prompt_too(self):
        beat = _beat(0, visual_intent="aftermath", flux_prompt="a solemn funeral procession in the rain")
        self.assertTrue(_is_somber_beat_content(beat))

    def test_plan_sfx_cues_suppresses_cue_for_somber_beat(self):
        beats = [_beat(
            0, motif="object", beat_intensity="high",
            visual_intent="A row of period gravestones in a North End cemetery.",
        )]
        planned = plan_sfx_cues_for_beats(beats)
        self.assertEqual(planned[0]["sfx_prompt"], "")

    def test_plan_sfx_cues_unaffected_for_non_somber_object_beat(self):
        beats = [_beat(
            0, motif="object", beat_intensity="high",
            visual_intent="The tank's steel skin begins to split violently.",
        )]
        planned = plan_sfx_cues_for_beats(beats)
        self.assertEqual(planned[0]["sfx_prompt"], "a heavy object dropping and clattering onto a hard floor")

    def test_suppression_logged(self):
        beats = [_beat(0, motif="object", beat_intensity="high", visual_intent="a quiet memorial")]
        with self.assertLogs(
            "app.agents.agent4_visuals.services.audio_design_planner", level="INFO"
        ) as logs:
            plan_sfx_cues_for_beats(beats)
        self.assertTrue(any("AUDIO_DESIGN_SFX_CUE_SKIPPED_SOMBER_CONTENT" in m for m in logs.output))


class StorySpecificSfxRefinementTest(unittest.TestCase):
    """Operator review, content 90f2cbcd-74a9-401e-a17f-f75c1113253d: the
    "object"/"other" catch-all motifs collapsed every real object (a
    printing press, a stack of banknotes, a lake) onto the same two generic
    templates, reading as "generic transition hits" rather than sounds tied
    to what the beat depicts."""

    def test_printing_press_concept_matched_in_flux_prompt(self):
        beat = _beat(0, motif="object", flux_prompt="a heavy industrial printing press churning out paper")
        result = plan_story_specific_sfx_prompt(beat, "medium")
        self.assertEqual(result, "a printing press operating steadily with rhythmic mechanical clunks")

    def test_printing_press_plural_form_matched(self):
        # Live-canary fix: "printing presses" (plural) did not match the
        # original literal "printing press" phrase pattern.
        beat = _beat(
            0, motif="object", flux_prompt="",
            visual_intent="real beds and heavy printing presses inside a camp barrack",
        )
        result = plan_story_specific_sfx_prompt(beat, "medium")
        self.assertEqual(result, "a printing press operating steadily with rhythmic mechanical clunks")

    def test_paper_concept_matched_in_visual_intent(self):
        beat = _beat(0, motif="object", flux_prompt="", visual_intent="crates of paper and printing equipment")
        result = plan_story_specific_sfx_prompt(beat, "high")
        self.assertEqual(result, "a thick stack of paper slapping down and riffling loudly")

    def test_cash_handling_concept_matched(self):
        beat = _beat(0, motif="object", flux_prompt="forged British pound notes stacked on a table")
        result = plan_story_specific_sfx_prompt(beat, "medium")
        self.assertEqual(result, "banknotes being counted and stacked with a steady riffle")

    def test_water_impact_concept_matched(self):
        beat = _beat(0, motif="object", flux_prompt="crates sinking beneath dark lake water")
        result = plan_story_specific_sfx_prompt(beat, "high")
        self.assertEqual(result, "a heavy splash as a large object plunges into deep water")

    def test_stamp_concept_matched(self):
        beat = _beat(0, motif="other", flux_prompt="an official pressing a rubber stamp firmly onto a form")
        result = plan_story_specific_sfx_prompt(beat, "medium")
        self.assertEqual(result, "a rubber stamp pressing down onto paper with a firm thud")

    def test_machinery_concept_matched(self):
        beat = _beat(0, motif="other", flux_prompt="gears and machinery grinding inside the factory")
        result = plan_story_specific_sfx_prompt(beat, "low")
        self.assertEqual(result, "a faint distant machinery hum")

    def test_no_match_returns_empty_string(self):
        beat = _beat(0, motif="object", flux_prompt="a wooden chair in an empty room")
        self.assertEqual(plan_story_specific_sfx_prompt(beat, "medium"), "")

    def test_only_applies_to_object_and_other_motifs(self):
        # A structural motif (doorway) keeps its own reliable sound even if
        # its content happens to mention a story-keyword concept.
        beat = _beat(0, motif="doorway", flux_prompt="a printing press visible through the doorway")
        self.assertEqual(plan_story_specific_sfx_prompt(beat, "medium"), "")

    def test_false_positive_guard_bare_press_not_matched(self):
        # "under pressure" must not trigger the printing_press concept.
        beat = _beat(0, motif="object", flux_prompt="a man collapsing under pressure from his superiors")
        self.assertEqual(plan_story_specific_sfx_prompt(beat, "medium"), "")

    def test_plan_sfx_cues_for_beats_uses_story_specific_prompt(self):
        beats = [_beat(0, motif="object", flux_prompt="banknotes stacked on a table", beat_intensity="high")]
        planned = plan_sfx_cues_for_beats(beats)
        self.assertEqual(
            planned[0]["sfx_prompt"],
            "a thick wad of banknotes being riffled and slapped down forcefully",
        )

    def test_plan_sfx_cues_falls_back_to_generic_table_when_no_concept_matches(self):
        beats = [_beat(0, motif="object", flux_prompt="a wooden chair", beat_intensity="high")]
        planned = plan_sfx_cues_for_beats(beats)
        self.assertEqual(planned[0]["sfx_prompt"], "a heavy object dropping and clattering onto a hard floor")

    def test_story_specific_match_logged(self):
        beats = [_beat(0, motif="object", flux_prompt="banknotes stacked on a table")]
        with self.assertLogs(
            "app.agents.agent4_visuals.services.audio_design_planner", level="INFO"
        ) as logs:
            plan_sfx_cues_for_beats(beats)
        self.assertTrue(any("AUDIO_DESIGN_SFX_CUE_STORY_SPECIFIC" in m for m in logs.output))

    def test_somber_content_suppression_takes_priority(self):
        # A somber beat that also happens to mention a story-keyword concept
        # must still be suppressed entirely, not given a story-specific cue.
        beats = [_beat(
            0, motif="object", beat_intensity="high",
            visual_intent="a row of gravestones near stacks of paper",
        )]
        planned = plan_sfx_cues_for_beats(beats)
        self.assertEqual(planned[0]["sfx_prompt"], "")


# ── Generation (resolve) tests — only the paid boundary is mocked ───────

class ResolveSfxCuesForBeatsTest(unittest.TestCase):
    def test_successful_generation_populates_path_and_duration(self):
        beats = plan_sfx_cues_for_beats([_beat(0, motif="doorway", beat_intensity="high")])
        with patch.object(
            planner, "generate_sound_effect_cached",
            return_value=("cache/audio_design/cid/sfx/hash.mp3", 1200),
        ) as mocked:
            result = resolve_sfx_cues_for_beats(beats, uuid.uuid4())
        self.assertEqual(result[0]["sfx_local_path"], "cache/audio_design/cid/sfx/hash.mp3")
        self.assertEqual(result[0]["sfx_duration_ms"], 1200)
        mocked.assert_called_once()

    def test_beat_with_no_prompt_is_skipped_no_call(self):
        beats = plan_sfx_cues_for_beats([_beat(0, motif="face")])
        with patch.object(planner, "generate_sound_effect_cached") as mocked:
            resolve_sfx_cues_for_beats(beats, uuid.uuid4())
        mocked.assert_not_called()

    def test_already_resolved_beat_is_not_regenerated(self):
        beats = plan_sfx_cues_for_beats([_beat(0, motif="doorway", beat_intensity="high")])
        beats[0]["sfx_local_path"] = "cache/already/there.mp3"
        with patch.object(planner, "generate_sound_effect_cached") as mocked:
            resolve_sfx_cues_for_beats(beats, uuid.uuid4())
        mocked.assert_not_called()

    def test_generation_failure_is_nonfatal_and_leaves_cue_pending(self):
        beats = plan_sfx_cues_for_beats([_beat(0, motif="doorway", beat_intensity="high")])
        with patch.object(
            planner, "generate_sound_effect_cached", side_effect=RuntimeError("quota exceeded"),
        ):
            result = resolve_sfx_cues_for_beats(beats, uuid.uuid4())
        self.assertEqual(result[0]["sfx_local_path"], "")
        self.assertEqual(result[0]["sfx_duration_ms"], 0)

    def test_one_cue_failing_does_not_block_a_sibling_cue(self):
        # audio_start_ms spaced well beyond audio_design_min_sfx_spacing_ms
        # so the cue-spacing pass (see test_audio_design_sfx_cue_spacing.py)
        # doesn't itself drop beat 1's cue before resolution even runs —
        # this test is specifically about resolution-failure isolation, a
        # separate concern from spacing.
        beats = plan_sfx_cues_for_beats([
            _beat(0, motif="doorway", beat_intensity="high", audio_start_ms=0, audio_end_ms=3000),
            _beat(1, motif="clock", beat_intensity="medium", audio_start_ms=30_000, audio_end_ms=33_000),
        ])

        def side_effect(text, content_id, **kwargs):
            if "door" in text:
                raise RuntimeError("transient failure")
            return ("cache/audio_design/cid/sfx/clock.mp3", 900)

        with patch.object(planner, "generate_sound_effect_cached", side_effect=side_effect):
            result = resolve_sfx_cues_for_beats(beats, uuid.uuid4())
        self.assertEqual(result[0]["sfx_local_path"], "")
        self.assertEqual(result[1]["sfx_local_path"], "cache/audio_design/cid/sfx/clock.mp3")


# ── Master-switch-plus-per-capability gating ─────────────────────────────

class GenerateSfxCuesForLanguageBeatsGatingTest(unittest.TestCase):
    def test_default_off_returns_input_unchanged_same_object(self):
        beats = [_beat(0, motif="doorway", beat_intensity="high")]
        with patch.object(planner, "generate_sound_effect_cached") as mocked:
            result = generate_sfx_cues_for_language_beats(uuid.uuid4(), beats)
        self.assertIs(result, beats)
        mocked.assert_not_called()

    def test_enabled_but_allow_sfx_false_is_still_a_no_op(self):
        beats = [_beat(0, motif="doorway", beat_intensity="high")]
        with patch.object(settings, "audio_design_enabled", True), \
             patch.object(settings, "audio_design_allow_sfx", False), \
             patch.object(planner, "generate_sound_effect_cached") as mocked:
            result = generate_sfx_cues_for_language_beats(uuid.uuid4(), beats)
        self.assertIs(result, beats)
        mocked.assert_not_called()

    def test_both_flags_true_plans_and_resolves(self):
        beats = [_beat(0, motif="doorway", beat_intensity="high")]
        with patch.object(settings, "audio_design_enabled", True), \
             patch.object(settings, "audio_design_allow_sfx", True), \
             patch.object(
                 planner, "generate_sound_effect_cached",
                 return_value=("cache/audio_design/cid/sfx/x.mp3", 700),
             ):
            result = generate_sfx_cues_for_language_beats(uuid.uuid4(), beats)
        self.assertEqual(result[0]["sfx_local_path"], "cache/audio_design/cid/sfx/x.mp3")
        # Original input list/dict never mutated in place.
        self.assertNotIn("sfx_prompt", beats[0])


class ExtractResolvedSfxCuesTest(unittest.TestCase):
    def test_only_resolved_beats_are_extracted(self):
        beats = [
            {"sfx_local_path": "cache/x/a.mp3", "audio_start_ms": 1000, "sfx_duration_ms": 500},
            {"sfx_local_path": "", "audio_start_ms": 4000, "sfx_duration_ms": 0},
        ]
        cues = extract_resolved_sfx_cues(beats)
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0], {
            "path": "cache/x/a.mp3", "start_ms": 1000, "duration_ms": 500,
            "volume": planner._DEFAULT_SFX_VOLUME,
            # Live-canary fix (prisoners/forgery counterfeiting review):
            # per-cue duck-strength classification, defaults to "impact" —
            # the pre-existing flat duck behavior — when a beat carries no
            # sfx_duck_class at all (see test_ambience_beat_derived_runs.py's
            # sibling coverage and CLAUDE.md §7.9).
            "duck_class": "impact",
        })

    def test_no_resolved_beats_returns_empty_list(self):
        beats = [{"sfx_local_path": "", "audio_start_ms": 0, "sfx_duration_ms": 0}]
        self.assertEqual(extract_resolved_sfx_cues(beats), [])

    def test_custom_default_volume_is_applied(self):
        beats = [{"sfx_local_path": "cache/x/a.mp3", "audio_start_ms": 0, "sfx_duration_ms": 500}]
        cues = extract_resolved_sfx_cues(beats, default_volume=0.42)
        self.assertEqual(cues[0]["volume"], 0.42)


# ── Fake DB (in-memory, no SQL) — same precedent as test_stale_visuals_guard.py ──

class _FakeQuery:
    def __init__(self, table: list, predicate=None):
        self._table = table
        self._predicate = predicate or (lambda row: True)

    def filter(self, *args, **kwargs):
        return self

    def order_by(self, *args, **kwargs):
        return self

    def all(self):
        return [row for row in self._table if self._predicate(row)]

    def delete(self):
        matched = self.all()
        for row in matched:
            self._table.remove(row)
        return len(matched)


class _FakeDb:
    def __init__(self):
        self.video_sections: list[VideoSection] = []
        self.commit_count = 0

    def query(self, model):
        if model is VideoSection:
            return _FakeQuery(self.video_sections)
        return _FakeQuery([])

    def add(self, row):
        self.video_sections.append(row)

    def flush(self):
        pass

    def commit(self):
        self.commit_count += 1

    def get(self, model, obj_id):
        return None


def _seed_beats(db: _FakeDb, content_id, language: str, beats: list[dict]) -> None:
    for beat in beats:
        db.add(VideoSection(
            content_id=content_id,
            language=language,
            section_order=beat["section_order"],
            script_text=beat.get("script_text", ""),
            audio_start_ms=beat.get("audio_start_ms", 0),
            audio_end_ms=beat.get("audio_end_ms", 0),
            flux_prompt=beat.get("flux_prompt", ""),
            effect=beat.get("effect"),
            color_grade=beat.get("color_grade"),
            generation_prompt=json.dumps(_beat_extras(beat), ensure_ascii=False),
            beat_intensity=beat.get("beat_intensity"),
            suggested_duration_sec=beat.get("suggested_duration_sec"),
            media_strategy=beat.get("media_strategy"),
            text_card_style=beat.get("text_card_style"),
        ))


class ApplyAudioDesignSfxCuesIntegrationTest(unittest.TestCase):
    """Drives the REAL _apply_audio_design_sfx_cues() -> _save_video_sections()
    -> load_video_sections() round trip, then proves the reloaded cue is the
    exact cue build_main_props() (Phase 4) reads back."""

    def test_default_off_never_calls_the_generation_boundary_or_changes_rows(self):
        content_id = uuid.uuid4()
        db = _FakeDb()
        beats = [_beat(0, motif="doorway", beat_intensity="high")]
        _seed_beats(db, content_id, "en", beats)

        with patch.object(planner, "generate_sound_effect_cached") as mocked:
            result = _apply_audio_design_sfx_cues(content_id, {"en": beats}, db)

        mocked.assert_not_called()
        self.assertIs(result["en"], beats)
        self.assertEqual(db.commit_count, 0)

    def test_enabled_persists_resolved_cue_and_round_trips_through_reload(self):
        content_id = uuid.uuid4()
        db = _FakeDb()
        beats = [
            _beat(0, motif="doorway", beat_intensity="high"),
            _beat(1, motif="face"),  # no qualifying motif -- no cue
        ]
        _seed_beats(db, content_id, "en", beats)

        with patch.object(settings, "audio_design_enabled", True), \
             patch.object(settings, "audio_design_allow_sfx", True), \
             patch.object(
                 planner, "generate_sound_effect_cached",
                 return_value=("cache/audio_design/%s/sfx/hash.mp3" % content_id, 1100),
             ):
            result = _apply_audio_design_sfx_cues(content_id, {"en": beats}, db)

        self.assertEqual(
            result["en"][0]["sfx_local_path"],
            f"cache/audio_design/{content_id}/sfx/hash.mp3",
        )
        self.assertEqual(result["en"][1]["sfx_local_path"], "")
        self.assertGreaterEqual(db.commit_count, 1)

        # Real save-then-reload round trip through _beat_extras()/
        # _save_video_sections()/load_video_sections() (shared loader).
        reloaded = load_video_sections(content_id, "en", db)
        self.assertEqual(len(reloaded), 2)
        self.assertEqual(
            reloaded[0]["sfx_local_path"],
            f"cache/audio_design/{content_id}/sfx/hash.mp3",
        )
        self.assertEqual(reloaded[0]["sfx_duration_ms"], 1100)
        self.assertEqual(
            reloaded[0]["sfx_prompt"], "a heavy door slamming shut abruptly",
        )
        self.assertEqual(reloaded[1]["sfx_local_path"], "")

        # The exact cue Agent 5's props builder (Phase 4) reads back.
        cues = extract_resolved_sfx_cues(reloaded)
        self.assertEqual(len(cues), 1)
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                props_path = build_main_props(
                    content_id=str(content_id), language="en",
                    audio_file_path=f"{tmp}/audio.mp3", duration_ms=6000,
                    sections=[{
                        "section_order": 0, "audio_start_ms": 0, "audio_end_ms": 6000,
                        "media_url": "cache/abc/one.jpg", "media_type": "image",
                        "effect": "slow_zoom", "color_grade": "neutral",
                        "visual_intent": "", "visual_type": "b-roll",
                        "transition_to_next": "cut",
                    }],
                    standard_subtitles=[], karaoke_subtitles=[],
                    sfx_cues=cues,
                )
                props = json.loads(Path(props_path).read_text())
        self.assertEqual(len(props["sfx_cues"]), 1)
        self.assertEqual(props["sfx_cues"][0]["src"], f"cache/audio_design/{content_id}/sfx/hash.mp3")
        self.assertEqual(props["sfx_cues"][0]["start_ms"], 0)
        self.assertEqual(props["sfx_cues"][0]["duration_ms"], 1100)

    def test_generation_failure_for_one_language_does_not_block_another(self):
        content_id = uuid.uuid4()
        db = _FakeDb()
        beats_en = [_beat(0, motif="doorway", beat_intensity="high")]
        beats_fr = [_beat(0, motif="clock", beat_intensity="medium")]
        _seed_beats(db, content_id, "en", beats_en)
        _seed_beats(db, content_id, "fr", beats_fr)

        def side_effect(text, cid, **kwargs):
            if "door" in text:
                raise RuntimeError("provider error")
            return ("cache/audio_design/x/sfx/clock.mp3", 600)

        with patch.object(settings, "audio_design_enabled", True), \
             patch.object(settings, "audio_design_allow_sfx", True), \
             patch.object(planner, "generate_sound_effect_cached", side_effect=side_effect):
            result = _apply_audio_design_sfx_cues(
                content_id, {"en": beats_en, "fr": beats_fr}, db,
            )

        self.assertEqual(result["en"][0]["sfx_local_path"], "")
        self.assertEqual(result["fr"][0]["sfx_local_path"], "cache/audio_design/x/sfx/clock.mp3")


class RunVisualGenerationDispatchWiringTest(unittest.TestCase):
    """Proves run_visual_generation()'s single shared dispatch point (parent/
    child/solo alike) always threads its result through
    _apply_audio_design_sfx_cues() before returning."""

    def test_parent_path_result_is_threaded_through_sfx_step(self):
        content_id = uuid.uuid4()
        content = SimpleNamespace(
            id=content_id, is_short_episode=False, parent_content_id=None,
        )
        channel = SimpleNamespace(id=uuid.uuid4())
        # `run_visual_generation()` mutates its dispatch result's
        # "beats_by_lang" key in place (result IS whatever _run_parent_visuals
        # returned) — capture the pre-mutation content separately, since
        # `fixed_result["beats_by_lang"]` itself will reflect the post-call
        # (augmented) value by the time this test asserts against it.
        original_beats_by_lang = {"en": [_beat(0)]}
        fixed_result = {"status": "PARENT_VISUALS_DONE", "beats_by_lang": original_beats_by_lang}
        augmented = {"en": [_beat(0, sfx_prompt="stubbed")]}

        with patch(
            "app.agents.agent4_visuals.services.visual_orchestrator._run_parent_visuals",
            return_value=fixed_result,
        ), patch(
            "app.agents.agent4_visuals.services.visual_orchestrator._apply_audio_design_sfx_cues",
            return_value=augmented,
        ) as mocked_step:
            result = run_visual_generation(
                content=content, channel=channel,
                scripts_by_lang={"en": SimpleNamespace(voice_script="x")},
                audio_by_lang={"en": SimpleNamespace(duration_ms=3000, section_boundaries=None)},
                script_format="youtube_long", allow_legacy_fallback=True, db=object(),
            )

        mocked_step.assert_called_once()
        called_content_id, called_beats_by_lang, _db = mocked_step.call_args[0]
        self.assertEqual(called_content_id, content_id)
        self.assertEqual(called_beats_by_lang, {"en": [_beat(0)]})
        self.assertEqual(result["beats_by_lang"], augmented)
        self.assertEqual(result["status"], "PARENT_VISUALS_DONE")

    def test_deferred_child_result_never_calls_sfx_step(self):
        content_id = uuid.uuid4()
        content = SimpleNamespace(
            id=content_id, is_short_episode=True, parent_content_id=uuid.uuid4(),
        )
        channel = SimpleNamespace(id=uuid.uuid4())
        deferred_result = {"status": "CHILD_SHORT_VISUALS_DEFERRED", "beats_by_lang": {}}

        with patch(
            "app.agents.agent4_visuals.services.visual_orchestrator._run_child_short_visuals",
            return_value=deferred_result,
        ), patch(
            "app.agents.agent4_visuals.services.visual_orchestrator._apply_audio_design_sfx_cues",
        ) as mocked_step:
            result = run_visual_generation(
                content=content, channel=channel,
                scripts_by_lang={}, audio_by_lang={},
                script_format="youtube_long", allow_legacy_fallback=True, db=object(),
            )

        mocked_step.assert_not_called()
        self.assertEqual(result["status"], "CHILD_SHORT_VISUALS_DEFERRED")


if __name__ == "__main__":
    unittest.main()
