"""Live-canary fix, content 8087411a-73ec-42e5-9665-2c61b78da068 (second real
run, after the duplicate-hint/hold-cap fixes): a beat starting at the very
top of a Short bundled three distinct narrated ideas — "A groaning iron
hoop [creaks loudly]. A worker shrugs it off. Then a wall of beer tears
through London." — into ONE beat, holding ONE image for 6.78 real seconds in
a format whose whole premise is fast cutting in the first few seconds. No
hold-cap policy can fix this: the storyboard needs to produce three beats,
not one.

``_split_bundled_hook_beats()`` detects a beat inside the Short hook window
whose own real narration span (located the same way the shortfall-topup
mechanism locates its own uncovered span) contains multiple sentences, and
requests one scoped ``generate_storyboard_batch()`` call asking for one beat
per detected sentence — mirroring the existing topup mechanism's shape
rather than forking a new pattern.
"""

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.config import settings
from app.agents.agent4_visuals.subagents.storyboard import (
    _HOOK_BUNDLED_BEAT_MIN_SENTENCES,
    _build_word_token_index,
    _locate_beat_span_in_text,
    _split_bundled_hook_beats,
    split_into_beats,
)

_WORD_MS = 400


def _transcript(words: list[str]) -> list[dict]:
    return [
        {"word": w.rstrip("."), "start": i * _WORD_MS / 1000.0, "end": (i + 1) * _WORD_MS / 1000.0}
        for i, w in enumerate(words)
    ]


def _beat(order: int, start_hint: str, end_hint: str, **overrides) -> dict:
    b = {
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
        "beat_intensity": "high",
        "suggested_duration_sec": 2.0,
        "media_strategy": "flux_generated",
        "stock_queries": [],
        "fallback_flux_prompt": "",
        "text_card_style": "default",
    }
    b.update(overrides)
    return b


_USAGE = {"output_tokens": 500, "input_tokens": 100}
_DIAG = {"was_truncated": False, "attempt_count": 1, "input_tokens": 100, "elapsed_ms": 5}


class LocateBeatSpanInTextUnit(unittest.TestCase):
    def test_locates_span_between_two_beats(self):
        text = "alpha bravo charlie. delta echo foxtrot. golf hotel india."
        words, norm_tokens, token_word_idx = _build_word_token_index(text, "en")
        beat0 = _beat(0, "alpha bravo charlie", "alpha bravo charlie")
        beat1 = _beat(1, "delta echo foxtrot", "delta echo foxtrot")
        located = _locate_beat_span_in_text(beat0, beat1, norm_tokens, token_word_idx, words, 0, "en")
        self.assertIsNotNone(located)
        span_text, start, end, _next_token = located
        self.assertEqual(span_text, "alpha bravo charlie.")
        self.assertEqual((start, end), (0, 3))

    def test_last_beat_span_extends_to_end_of_text(self):
        text = "alpha bravo charlie. delta echo foxtrot."
        words, norm_tokens, token_word_idx = _build_word_token_index(text, "en")
        beat0 = _beat(0, "delta echo foxtrot", "delta echo foxtrot")
        located = _locate_beat_span_in_text(beat0, None, norm_tokens, token_word_idx, words, 3, "en")
        self.assertIsNotNone(located)
        span_text, start, end, _next_token = located
        self.assertEqual(span_text, "delta echo foxtrot.")
        self.assertEqual(end, len(words))

    def test_unlocatable_start_hint_returns_none(self):
        text = "alpha bravo charlie."
        words, norm_tokens, token_word_idx = _build_word_token_index(text, "en")
        beat0 = _beat(0, "zulu yankee xray", "zulu yankee xray")
        located = _locate_beat_span_in_text(beat0, None, norm_tokens, token_word_idx, words, 0, "en")
        self.assertIsNone(located)


class SplitBundledHookBeatsUnit(unittest.TestCase):
    def _run(self, beats, segment_text, hook_window_ms=3000, split_response=None):
        split_response = split_response or (
            {"beats": [_beat(0, "x", "x")]}, _USAGE, _DIAG,
        )
        with patch(
            "app.agents.agent4_visuals.subagents.storyboard.generate_storyboard_batch",
            return_value=split_response,
        ) as mocked:
            result, stats = _split_bundled_hook_beats(
                beats, segment_text,
                channel=SimpleNamespace(niche="x", tone="y"),
                script_format="solo_short",
                visual_style="", image_style="", continuity_line="",
                language="en",
                segment_label="[FULL]", segment_index=1, segment_count=1,
                hook_window_ms=hook_window_ms,
            )
        return result, stats, mocked

    def test_disabled_when_hook_window_ms_is_zero(self):
        beats = [_beat(0, "alpha bravo charlie", "alpha bravo charlie")]
        result, stats, mocked = self._run(beats, "alpha bravo charlie.", hook_window_ms=0)
        self.assertIs(result, beats)
        self.assertEqual(stats["checked"], 0)
        mocked.assert_not_called()

    def test_empty_beats_is_a_no_op(self):
        result, stats, mocked = self._run([], "alpha bravo charlie.")
        self.assertEqual(result, [])
        mocked.assert_not_called()

    def test_single_sentence_beat_is_not_flagged(self):
        beats = [_beat(0, "alpha bravo charlie", "alpha bravo charlie", suggested_duration_sec=2.0)]
        result, stats, mocked = self._run(beats, "alpha bravo charlie delta echo.")
        self.assertEqual(stats["flagged"], 0)
        mocked.assert_not_called()
        self.assertEqual(result[0]["start_hint"], "alpha bravo charlie")

    def test_bundled_beat_triggers_a_scoped_split_call(self):
        beats = [
            _beat(0, "alpha bravo charlie", "golf hotel india", suggested_duration_sec=1.5),
        ]
        segment_text = "alpha bravo charlie. delta echo foxtrot. golf hotel india."
        split_response = (
            {
                "beats": [
                    _beat(0, "alpha bravo charlie", "alpha bravo charlie"),
                    _beat(1, "delta echo foxtrot", "delta echo foxtrot"),
                    _beat(2, "golf hotel india", "golf hotel india"),
                ],
            },
            _USAGE, _DIAG,
        )
        with self.assertLogs(
            "app.agents.agent4_visuals.subagents.storyboard", level=logging.INFO,
        ) as logs:
            result, stats, mocked = self._run(
                beats, segment_text, split_response=split_response,
            )
        mocked.assert_called_once()
        call_kwargs = mocked.call_args.kwargs
        self.assertEqual(call_kwargs["segment_text"], segment_text)
        self.assertEqual(call_kwargs["target_beat_count"], 3)
        self.assertEqual(stats["flagged"], 1)
        self.assertEqual(stats["split"], 1)
        self.assertEqual(len(result), 3)
        self.assertEqual([b["beat_order"] for b in result], [0, 1, 2])
        self.assertTrue(any("STORYBOARD_HOOK_BEAT_BUNDLED" in m for m in logs.output))
        self.assertTrue(any("STORYBOARD_HOOK_BEAT_SPLIT" in m for m in logs.output))

    def test_beats_outside_hook_window_are_never_checked(self):
        # First beat's suggested_duration_sec alone already exceeds the
        # window, so the SECOND beat (also bundled) must never be checked.
        beats = [
            _beat(0, "alpha bravo charlie", "alpha bravo charlie", suggested_duration_sec=5.0),
            _beat(1, "delta echo foxtrot", "golf hotel india", suggested_duration_sec=1.0),
        ]
        segment_text = "alpha bravo charlie. delta echo foxtrot. golf hotel india."
        result, stats, mocked = self._run(beats, segment_text, hook_window_ms=3000)
        self.assertEqual(stats["checked"], 1)  # only beat 0
        mocked.assert_not_called()

    def test_failed_split_call_keeps_original_beat_unchanged(self):
        beats = [_beat(0, "alpha bravo charlie", "golf hotel india", suggested_duration_sec=1.5)]
        segment_text = "alpha bravo charlie. delta echo foxtrot. golf hotel india."
        with patch(
            "app.agents.agent4_visuals.subagents.storyboard.generate_storyboard_batch",
            side_effect=RuntimeError("boom"),
        ):
            with self.assertLogs(
                "app.agents.agent4_visuals.subagents.storyboard", level=logging.WARNING,
            ) as logs:
                result, stats = _split_bundled_hook_beats(
                    beats, segment_text,
                    channel=SimpleNamespace(niche="x", tone="y"), script_format="solo_short",
                    visual_style="", image_style="", continuity_line="", language="en",
                    segment_label="[FULL]", segment_index=1, segment_count=1,
                    hook_window_ms=3000,
                )
        self.assertEqual(stats["failed"], 1)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["start_hint"], "alpha bravo charlie")
        self.assertTrue(any("STORYBOARD_HOOK_BEAT_SPLIT_FAILED" in m for m in logs.output))

    def test_span_below_min_words_is_not_flagged_even_with_multiple_sentences(self):
        # Two very short "sentences" — below _HOOK_SPLIT_MIN_SPAN_WORDS.
        beats = [_beat(0, "alpha bravo", "delta echo", suggested_duration_sec=1.0)]
        segment_text = "alpha bravo. delta echo."
        result, stats, mocked = self._run(beats, segment_text)
        self.assertEqual(stats["flagged"], 0)
        mocked.assert_not_called()

    def test_min_sentence_constant_is_at_least_two(self):
        self.assertGreaterEqual(_HOOK_BUNDLED_BEAT_MIN_SENTENCES, 2)


class WiredIntoRealStoryboardChain(unittest.TestCase):
    """Proves split_into_beats() calls the hook-split mechanism as part of
    its real pipeline, and that the resulting beats are correctly
    Whisper-anchored — not just that the pure function works in isolation."""

    def test_bundled_hook_beat_becomes_three_real_anchored_beats(self):
        phrases = [
            "alpha bravo charlie hoop creaks loudly.",
            "mike november oscar shrugs it off.",
            "xray whiskey victor tears through London.",
            "golf hotel india juliet kilo lima.",
        ]
        words = " ".join(phrases).split()
        voice_script = " ".join(words)

        storyboard_first = {
            "storyboard_status": "APPROVED", "overall_style": "documentary",
            "beats": [
                _beat(0, "alpha bravo charlie hoop creaks loudly", "xray whiskey victor tears through London"),
                _beat(1, "golf hotel india juliet kilo lima", "golf hotel india juliet kilo lima"),
            ],
            "global_notes": [],
        }
        storyboard_split = {
            "storyboard_status": "APPROVED", "overall_style": "",
            "beats": [
                _beat(0, "alpha bravo charlie hoop creaks loudly", "alpha bravo charlie hoop creaks loudly", suggested_duration_sec=1.0),
                _beat(1, "mike november oscar shrugs it off", "mike november oscar shrugs it off", suggested_duration_sec=1.0),
                _beat(2, "xray whiskey victor tears through London", "xray whiskey victor tears through London", suggested_duration_sec=1.0),
            ],
            "global_notes": [],
        }

        call_count = {"n": 0}

        def fake_generate(**kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return storyboard_first, _USAGE, _DIAG
            return storyboard_split, _USAGE, _DIAG

        with patch.object(settings, "short_visual_beat_seconds_target", 5.0):
            with patch(
                "app.agents.agent4_visuals.subagents.storyboard.generate_storyboard_batch",
                side_effect=fake_generate,
            ):
                with self.assertLogs(
                    "app.agents.agent4_visuals.subagents.storyboard", level=logging.INFO,
                ) as logs:
                    sections = split_into_beats(
                        voice_script=voice_script,
                        duration_ms=len(words) * _WORD_MS,
                        channel=SimpleNamespace(niche="history", tone="tense"),
                        script_format="solo_short",
                        whisper_transcript=_transcript(words),
                        allow_legacy_fallback=True,
                        language="en",
                        is_short_episode=True,
                    )

        # Exactly 2 Claude calls: the original batch, then one scoped split.
        self.assertEqual(call_count["n"], 2)
        self.assertTrue(any("STORYBOARD_HOOK_BEAT_BUNDLED" in m for m in logs.output))
        self.assertTrue(any("STORYBOARD_HOOK_BEAT_SPLIT" in m for m in logs.output))

        self.assertIsNotNone(sections)
        self.assertEqual(len(sections), 4)
        starts = [s["audio_start_ms"] for s in sections]
        sources = [s["script_text_source"] for s in sections]
        # What was ONE bundled beat (0 - 7200ms) is now three real,
        # Whisper-anchored beats, each covering exactly its own sentence —
        # and the original real "golf hotel..." beat is untouched.
        self.assertEqual(starts, [0, 2400, 4800, 7200])
        self.assertEqual(sources, ["whisper_transcript"] * 4)

    def test_parent_long_form_never_triggers_hook_split(self):
        # is_short_episode=False must never call the hook-split mechanism —
        # hook_window_ms is 0 for the parent path everywhere else in this
        # file, and this must hold here too.
        phrases = [
            "alpha bravo charlie hoop creaks loudly.",
            "mike november oscar shrugs it off.",
        ]
        words = " ".join(phrases).split()
        voice_script = "[INTRO]\n" + " ".join(words)

        storyboard = {
            "storyboard_status": "APPROVED", "overall_style": "documentary",
            "beats": [
                _beat(0, "alpha bravo charlie hoop creaks loudly", "mike november oscar shrugs it off", suggested_duration_sec=4.0),
            ],
            "global_notes": [],
        }

        with patch(
            "app.agents.agent4_visuals.subagents.storyboard.generate_storyboard_batch",
            return_value=(storyboard, _USAGE, _DIAG),
        ) as mocked:
            sections = split_into_beats(
                voice_script=voice_script,
                duration_ms=len(words) * _WORD_MS,
                channel=SimpleNamespace(niche="history", tone="tense"),
                script_format="youtube_long",
                whisper_transcript=_transcript(words),
                allow_legacy_fallback=True,
                language="en",
                is_short_episode=False,
            )
        # Only the single original batch call — no scoped split call.
        self.assertEqual(mocked.call_count, 1)
        self.assertIsNotNone(sections)


if __name__ == "__main__":
    unittest.main()
