"""Runtime proof for SFX keyword/motif coverage and per-cue duck-class
classification — live-canary fix, prisoners/forgery counterfeiting review
(code_report/short_form_review_feedback_gap_analysis.md findings 5 and 6).

Two real gaps this closes:

1. `_SFX_STORY_KEYWORD_TRIGGERS["cash_handling"]` required an exact
   "banknote"/"currency"/"cash"/"bill"/"pound note"/"coin" match — a beat
   whose `flux_prompt` said "hands stacking forged money" or "a forger
   examining counterfeit notes" matched nothing and silently fell through
   to the generic object/high template ("a heavy object dropping and
   clattering"), the exact "generic editorial impact accent" the
   story-specific layer exists to eliminate. `motif="hands"` was excluded
   from BOTH the story-specific refinement and the generic v1 table, so a
   hands-doing-something beat got zero SFX at all.
2. Every SFX cue got the identical flat -7dB bed duck regardless of whether
   it was a discrete/percussive event or a continuous/textural one, and the
   minimum cue spacing was not short-form-scoped, both contributing to
   background intensity reading as "changes are noticeable" in a real
   review of a ~90s Short.

No live external API calls anywhere (CLAUDE.md §19.1) — every function
under test is pure/deterministic; `resolve_sfx_cues_for_beats()`'s paid
ElevenLabs boundary is never exercised by this file.
"""

import unittest

from app.agents.agent4_visuals.services.audio_design_planner import (
    _classify_sfx_duck_class,
    _match_story_specific_sfx_concept,
    _SFX_STORY_KEYWORD_MOTIFS,
    extract_resolved_sfx_cues,
    plan_sfx_cues_for_beats,
    plan_sfx_prompt,
    plan_story_specific_sfx_prompt,
)


def _beat(order: int, *, motif: str, flux_prompt: str, intensity: str = "high", start_ms: int = 0) -> dict:
    return {
        "beat_order": order,
        "section_order": order,
        "motif": motif,
        "visual_intent": flux_prompt,
        "flux_prompt": flux_prompt,
        "beat_intensity": intensity,
        "audio_start_ms": start_ms,
    }


class CashHandlingKeywordCoverageTest(unittest.TestCase):
    def test_money_matches_despite_no_currency_word(self):
        beat = _beat(0, motif="object", flux_prompt="hands stacking forged money on a table")
        self.assertEqual(_match_story_specific_sfx_concept(beat), "cash_handling")

    def test_forger_forgery_forged_counterfeit_all_match(self):
        for phrase in (
            "a forger examining stacks of currency",
            "evidence of forgery on the desk",
            "hands holding forged pound notes",
            "a pile of counterfeit currency",
            "a known counterfeiter at work",
        ):
            with self.subTest(phrase=phrase):
                beat = _beat(0, motif="object", flux_prompt=phrase)
                self.assertEqual(_match_story_specific_sfx_concept(beat), "cash_handling")

    def test_bank_note_two_word_form_matches(self):
        beat = _beat(0, motif="object", flux_prompt="a stack of bank notes on a table")
        self.assertEqual(_match_story_specific_sfx_concept(beat), "cash_handling")

    def test_bare_note_deliberately_does_not_match(self):
        # "note" alone names too many unrelated objects (a musical note, a
        # sticky note) even inside a scene description — only "bank note"/
        # "pound note"/"banknote" match.
        beat = _beat(0, motif="object", flux_prompt="a handwritten note pinned to the door")
        self.assertEqual(_match_story_specific_sfx_concept(beat), "")

    def test_previously_working_triggers_still_match(self):
        for phrase in ("a stack of banknotes", "foreign currency exchanged", "a pile of cash", "a dollar bill", "a gold coin"):
            with self.subTest(phrase=phrase):
                beat = _beat(0, motif="object", flux_prompt=phrase)
                self.assertEqual(_match_story_specific_sfx_concept(beat), "cash_handling")


class HandsMotifCoverageTest(unittest.TestCase):
    def test_hands_motif_is_eligible_for_story_specific_refinement(self):
        self.assertIn("hands", _SFX_STORY_KEYWORD_MOTIFS)
        beat = _beat(0, motif="hands", flux_prompt="hands operating a printing press lever")
        prompt = plan_story_specific_sfx_prompt(beat, "high")
        self.assertTrue(prompt)
        self.assertEqual(_match_story_specific_sfx_concept(beat), "printing_press")

    def test_hands_motif_with_no_concept_match_gets_generic_template_not_silence(self):
        beat = _beat(0, motif="hands", flux_prompt="a hand resting on a windowsill")
        self.assertEqual(_match_story_specific_sfx_concept(beat), "")
        # Falls through to the generic v1 table — must not be empty/silent.
        self.assertTrue(plan_sfx_prompt("hands", "medium"))

    def test_face_motif_still_gets_no_sfx_by_design(self):
        # Unaffected by this change — "face" remains a deliberately silent
        # motif in v1, not a regression introduced by adding "hands".
        self.assertEqual(plan_sfx_prompt("face", "high"), "")


class DuckClassClassificationTest(unittest.TestCase):
    def test_textural_concepts_are_always_texture_regardless_of_intensity(self):
        for concept in ("machinery", "printing_press", "paper", "clock", "hands"):
            with self.subTest(concept=concept):
                self.assertEqual(_classify_sfx_duck_class(concept, "high"), "texture")
                self.assertEqual(_classify_sfx_duck_class(concept, "low"), "texture")

    def test_high_intensity_non_textural_is_impact(self):
        for concept in ("stamp", "water_impact", "cash_handling", "doorway", "object"):
            with self.subTest(concept=concept):
                self.assertEqual(_classify_sfx_duck_class(concept, "high"), "impact")

    def test_medium_and_low_non_textural_is_texture(self):
        self.assertEqual(_classify_sfx_duck_class("stamp", "medium"), "texture")
        self.assertEqual(_classify_sfx_duck_class("water_impact", "low"), "texture")


class PlanSfxCuesForBeatsTest(unittest.TestCase):
    def test_every_planned_cue_carries_a_duck_class(self):
        beats = [
            _beat(0, motif="object", flux_prompt="hands stacking forged money", start_ms=0),
            _beat(1, motif="hands", flux_prompt="hands operating a printing press", start_ms=20000),
        ]
        planned = plan_sfx_cues_for_beats(beats)
        for beat in planned:
            self.assertIn("sfx_duck_class", beat)
            if beat["sfx_prompt"]:
                self.assertIn(beat["sfx_duck_class"], {"impact", "texture"})

    def test_short_episode_uses_wider_spacing_than_long_form(self):
        # Two qualifying cues 7000ms apart: long-form's 6000ms default keeps
        # both; the short-form 9000ms setting drops the later one.
        beats = [
            _beat(0, motif="object", flux_prompt="a heavy object dropping", start_ms=0),
            _beat(1, motif="object", flux_prompt="another heavy object dropping", start_ms=7000),
        ]
        long_form = plan_sfx_cues_for_beats(beats, is_short_episode=False)
        self.assertTrue(all(b["sfx_prompt"] for b in long_form))

        short_form = plan_sfx_cues_for_beats(beats, is_short_episode=True)
        kept = [b for b in short_form if b["sfx_prompt"]]
        self.assertEqual(len(kept), 1)

    def test_somber_beats_get_no_duck_class(self):
        beats = [_beat(0, motif="object", flux_prompt="a row of gravestones at the cemetery")]
        planned = plan_sfx_cues_for_beats(beats)
        self.assertEqual(planned[0]["sfx_prompt"], "")
        self.assertEqual(planned[0]["sfx_duck_class"], "")


class ExtractResolvedSfxCuesTest(unittest.TestCase):
    def test_duck_class_is_carried_into_the_props_shape(self):
        beats = [{
            "sfx_local_path": "cache/abc/sfx/x.mp3",
            "audio_start_ms": 1000,
            "sfx_duration_ms": 500,
            "sfx_duck_class": "texture",
        }]
        cues = extract_resolved_sfx_cues(beats)
        self.assertEqual(cues, [{
            "path": "cache/abc/sfx/x.mp3", "start_ms": 1000, "duration_ms": 500,
            "volume": cues[0]["volume"], "duck_class": "texture",
        }])

    def test_missing_duck_class_defaults_to_impact_for_backward_compatibility(self):
        beats = [{
            "sfx_local_path": "cache/abc/sfx/x.mp3",
            "audio_start_ms": 1000,
            "sfx_duration_ms": 500,
        }]
        cues = extract_resolved_sfx_cues(beats)
        self.assertEqual(cues[0]["duck_class"], "impact")


if __name__ == "__main__":
    unittest.main()
