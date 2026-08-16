"""Live-canary fix, content 3ff882b4-6852-4e7e-a854-c638402b8273 (real run):

A real storyboard batch used the identical 5-word start_hint "Police search
all five boroughs" for two different, non-adjacent beats, and the identical
start_hint "Here's what nobody knows yet:" for two more — each real phrase
occurs exactly once in the narration. `_collapse_duplicate_hint_runs()`
already existed but only merges CONSECUTIVE beats sharing an identical hint
pair; it never fires on two beats several positions apart. The result: 11 of
33 beats in that Short (a third of the video, one contiguous ~24s run) fell
back to proportional/interpolated timing instead of real Whisper-anchored
timing.

`_blank_non_adjacent_duplicate_hints()` closes this gap: the first beat to
use a given normalized hint phrase keeps it; any LATER beat reusing the
identical phrase has that one field blanked before timestamp mapping ever
runs — the exact same "no hint provided" path an already-short/unlocatable
hint takes, rather than letting a doomed duplicate search run (and risk a
spurious shrinking-prefix match landing on the wrong, unrelated occurrence
of a short sub-phrase elsewhere in the transcript).
"""

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.agents.agent4_visuals.subagents.storyboard import (
    _blank_non_adjacent_duplicate_hints,
    split_into_beats,
)

_WORD_MS = 400


def _fill(i: int) -> str:
    letters = ""
    n = i
    while True:
        letters = chr(ord("a") + n % 26) + letters
        n //= 26
        if n == 0:
            break
    return "pad" + letters


def _transcript(words: list[str]) -> list[dict]:
    return [
        {"word": w, "start": i * _WORD_MS / 1000.0, "end": (i + 1) * _WORD_MS / 1000.0}
        for i, w in enumerate(words)
    ]


def _words_with(placements: dict[int, str], total: int) -> list[str]:
    words = [_fill(i) for i in range(total)]
    for start, phrase in placements.items():
        for j, w in enumerate(phrase.split()):
            words[start + j] = w
    return words


class TestBlankNonAdjacentDuplicateHintsUnit(unittest.TestCase):
    def test_second_occurrence_of_a_start_hint_is_blanked(self):
        beats = [
            {"beat_order": 0, "start_hint": "police search all five boroughs", "end_hint": "for two weeks"},
            {"beat_order": 1, "start_hint": "certain he ran after", "end_hint": "finding his brother"},
            {"beat_order": 2, "start_hint": "police search all five boroughs", "end_hint": "something else entirely"},
        ]
        with self.assertLogs(
            "app.agents.agent4_visuals.subagents.storyboard", level=logging.WARNING,
        ) as logs:
            out = _blank_non_adjacent_duplicate_hints(beats, language="en")
        self.assertEqual(out[0]["start_hint"], "police search all five boroughs")
        self.assertEqual(out[1]["start_hint"], "certain he ran after")
        self.assertEqual(out[2]["start_hint"], "")
        # end_hint untouched — the two beats' end_hints differ, so only the
        # colliding field (start_hint) is blanked, not the whole beat.
        self.assertEqual(out[2]["end_hint"], "something else entirely")
        self.assertTrue(any("STORYBOARD_DUPLICATE_HINT_BLANKED" in m for m in logs.output))

    def test_start_and_end_hint_are_independent_namespaces(self):
        # A shared end_hint alone (start_hints differ) must still be caught —
        # end_hint drives its own independent forward lookup.
        beats = [
            {"beat_order": 0, "start_hint": "alpha bravo charlie", "end_hint": "shared closing phrase here"},
            {"beat_order": 1, "start_hint": "delta echo foxtrot", "end_hint": "shared closing phrase here"},
        ]
        out = _blank_non_adjacent_duplicate_hints(beats, language="en")
        self.assertEqual(out[0]["end_hint"], "shared closing phrase here")
        self.assertEqual(out[1]["end_hint"], "")
        # Non-colliding start_hints both survive untouched.
        self.assertEqual(out[0]["start_hint"], "alpha bravo charlie")
        self.assertEqual(out[1]["start_hint"], "delta echo foxtrot")

    def test_no_duplicates_is_a_no_op(self):
        beats = [
            {"beat_order": 0, "start_hint": "one two three four", "end_hint": "five six seven"},
            {"beat_order": 1, "start_hint": "eight nine ten eleven", "end_hint": "twelve thirteen fourteen"},
        ]
        out = _blank_non_adjacent_duplicate_hints(list(beats), language="en")
        self.assertEqual(out, beats)

    def test_empty_hints_never_collide_with_each_other(self):
        beats = [
            {"beat_order": 0, "start_hint": "", "end_hint": ""},
            {"beat_order": 1, "start_hint": "", "end_hint": ""},
        ]
        out = _blank_non_adjacent_duplicate_hints(beats, language="en")
        self.assertEqual(out[0]["start_hint"], "")
        self.assertEqual(out[1]["start_hint"], "")

    def test_three_way_duplicate_only_first_survives(self):
        beats = [
            {"beat_order": 0, "start_hint": "here is what nobody knows", "end_hint": "a"},
            {"beat_order": 1, "start_hint": "here is what nobody knows", "end_hint": "b"},
            {"beat_order": 2, "start_hint": "here is what nobody knows", "end_hint": "c"},
        ]
        out = _blank_non_adjacent_duplicate_hints(beats, language="en")
        self.assertEqual(out[0]["start_hint"], "here is what nobody knows")
        self.assertEqual(out[1]["start_hint"], "")
        self.assertEqual(out[2]["start_hint"], "")

    def test_normalization_catches_case_and_punctuation_variants(self):
        # Real production pair: identical content, different casing/punctuation.
        beats = [
            {"beat_order": 0, "start_hint": "Police search all five boroughs", "end_hint": "x"},
            {"beat_order": 1, "start_hint": "police search all five boroughs,", "end_hint": "y"},
        ]
        out = _blank_non_adjacent_duplicate_hints(beats, language="en")
        self.assertEqual(out[1]["start_hint"], "")


class TestWiredIntoRealStoryboardChain(unittest.TestCase):
    """Proves split_into_beats() actually calls the blanking pass as part of
    its real pipeline — not just that the pure function works in isolation."""

    def _storyboard_stub_with_duplicate_hint(self):
        def beat(order: int, start_hint: str, end_hint: str) -> dict:
            return {
                "beat_order": order,
                "start_hint": start_hint,
                "end_hint": end_hint,
                "visual_intent": f"intent {order}",
                "flux_prompt": f"concrete subject {order}, wide shot, photorealistic",
                "visual_type": "b-roll",
                "visual_category": "place",
                "environment": "forest_nature",
                "effect": "slow_zoom",
                "color_grade": "neutral",
                "transition_to_next": "cut",
                "overlay_text": "",
                "overlay_position": "none",
                "motif": "exterior",
                "beat_intensity": "medium",
                "suggested_duration_sec": 3.0,
                "media_strategy": "flux_generated",
                "stock_queries": [],
                "fallback_flux_prompt": "",
                "text_card_style": "default",
            }

        storyboard = {
            "storyboard_status": "APPROVED",
            "overall_style": "documentary",
            "beats": [
                beat(0, "alpha bravo charlie delta echo foxtrot", "alpha bravo charlie delta echo foxtrot"),
                beat(1, "zulu yankee xray whiskey victor uniform", "zulu yankee xray whiskey victor uniform"),
                # Duplicate of beat 1's start_hint — the real phrase only
                # occurs once, so this beat's search is structurally doomed.
                beat(2, "zulu yankee xray whiskey victor uniform", "quebec romeo sierra tango papa oscar"),
                beat(3, "golf hotel india juliet kilo lima", "golf hotel india juliet kilo lima"),
            ],
            "global_notes": [],
        }
        usage = {"output_tokens": 500, "input_tokens": 100}
        diag = {"was_truncated": False, "attempt_count": 1, "input_tokens": 100, "elapsed_ms": 5}
        return storyboard, usage, diag

    def test_duplicate_start_hint_is_blanked_before_mapping_and_pipeline_still_completes(self):
        words = _words_with(
            {
                0: "alpha bravo charlie delta echo foxtrot",
                40: "zulu yankee xray whiskey victor uniform",
                80: "golf hotel india juliet kilo lima",
            },
            total=90,
        )
        channel = SimpleNamespace(niche="mystery", tone="tense")
        voice_script = "[INTRO]\n" + " ".join(words)

        with patch(
            "app.agents.agent4_visuals.subagents.storyboard.generate_storyboard_batch",
            return_value=self._storyboard_stub_with_duplicate_hint(),
        ):
            with self.assertLogs(
                "app.agents.agent4_visuals.subagents.storyboard", level=logging.WARNING,
            ) as logs:
                sections = split_into_beats(
                    voice_script=voice_script,
                    duration_ms=90 * _WORD_MS,
                    channel=channel,
                    script_format="youtube_long",
                    whisper_transcript=_transcript(words),
                    allow_legacy_fallback=True,
                    language="en",
                )

        self.assertIsNotNone(sections)
        self.assertEqual(len(sections), 4)
        self.assertTrue(
            any("STORYBOARD_DUPLICATE_HINT_BLANKED" in m for m in logs.output), logs.output,
        )
        sources = [s["script_text_source"] for s in sections]
        # Beat 0 (first anchor), beat 1 (first, real occurrence of the
        # colliding phrase), and beat 3 (its own unrelated real anchor) all
        # keep real Whisper-anchored timing.
        self.assertEqual(sources[0], "whisper_transcript")
        self.assertEqual(sources[1], "whisper_transcript")
        self.assertEqual(sources[3], "whisper_transcript")
        # Beat 2 — the duplicate whose hint got blanked — degrades cleanly to
        # local proportional interpolation instead of a doomed/spurious
        # search, and never poisons its real-anchored neighbours. Its final
        # source is "regenerated_from_fallback_span" rather than
        # "proportional_fallback_span_text": 214377ac audit finding 4's
        # fallback-visual-regeneration pass (_regenerate_fallback_beat_visuals(),
        # wired into split_into_beats() right after this test's own duplicate-
        # hint path resolves) now picks up every untouched fallback beat and
        # regenerates its visual content unconditionally — this stub's single
        # canned generate_storyboard_batch() response services that call too.
        self.assertEqual(sources[2], "regenerated_from_fallback_span")
        self.assertTrue(sections[2]["script_text_missing"])
        self.assertFalse(sections[1]["script_text_missing"])
        self.assertFalse(sections[3]["script_text_missing"])


if __name__ == "__main__":
    unittest.main()
