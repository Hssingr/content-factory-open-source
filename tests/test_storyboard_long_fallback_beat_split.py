"""Runtime proof for the long-fallback-beat split mechanism — operator
review, content 90f2cbcd-74a9-401e-a17f-f75c1113253d (a real Solo Short
render, independently cross-checked against a fresh human review).

Root cause: a fallback beat (no real Whisper anchor of its own) can end up
holding one static image across the entire gap between two real anchors —
this real content held one image for 8.92s across three distinct narrated
ideas ("the prisoners crack it all," "8 million fake notes by 1945," "132
million pounds") because the storyboard never generated separate,
matchable beats for that much narration. `_apply_visual_hold_cap()` already
detects this (logs `*_SKIPPED_REAL_ANCHOR`) but correctly declines to
shorten it, since the next beat is a real anchor the round-4 fix protects.
`_split_long_fallback_beats()` requests one scoped `generate_storyboard_batch()`
call for exactly that beat's own real narration span and splices in 2-4 new
beats instead, each assigned a proportional time slice of the ORIGINAL
beat's already-correct span (never re-matched against Whisper), so this can
never produce an invalid or inverted section regardless of what the scoped
call returns.

No live external API calls anywhere (CLAUDE.md §19.1) — the paid
`generate_storyboard_batch()` boundary is always stubbed.
"""

import unittest
from unittest.mock import patch

from app.agents.agent4_visuals.subagents.storyboard import (
    _interpolate_sub_beat_boundaries,
    _real_punctuated_span_text,
    _split_long_fallback_beats,
    _build_word_token_index,
    _flatten_transcript,
)
from app.agents.agent4_visuals.subagents import storyboard as sb


def _section(order: int, start: int, end: int, *, missing: bool = False, **overrides) -> dict:
    section = {
        "beat_order": order,
        "section_order": order,
        "audio_start_ms": start,
        "audio_end_ms": end,
        "script_text_missing": missing,
        "visual_intent": f"intent {order}",
        "motif": "object",
        "visual_type": "b-roll",
        "visual_category": "object",
        "environment": "indoor_domestic",
        "flux_prompt": "",
        "effect": "cut",
        "color_grade": "desaturated",
        "transition_to_next": "cut",
        "beat_intensity": "medium",
        "suggested_duration_sec": 3.0,
        "media_strategy": "flux_generated",
        "media_url": "",
        "media_type": "image",
        "start_hint": "",
        "end_hint": "",
    }
    section.update(overrides)
    return section


def _whisper_words(triples: list[tuple[str, int, int]]) -> list[dict]:
    return [{"word": w, "start": s / 1000, "end": e / 1000} for w, s, e in triples]


def _fake_split_beats(n: int, prefix: str = "sub") -> dict:
    return {
        "beats": [
            {
                "beat_order": i,
                "visual_intent": f"{prefix} beat {i}",
                "flux_prompt": f"{prefix} flux prompt {i}",
                "motif": "object",
                "visual_type": "b-roll",
                "visual_category": "object",
                "environment": "indoor_domestic",
                "effect": "cut",
                "color_grade": "desaturated",
                "transition_to_next": "cut",
                "beat_intensity": "medium",
                "suggested_duration_sec": 3.0,
                "start_hint": "",
                "end_hint": "",
            }
            for i in range(n)
        ],
    }


class InterpolateSubBeatBoundariesTest(unittest.TestCase):
    def test_divides_span_proportionally_by_suggested_duration(self):
        beats = [{"suggested_duration_sec": 1.0}, {"suggested_duration_sec": 2.0}, {"suggested_duration_sec": 1.0}]
        boundaries = _interpolate_sub_beat_boundaries(beats, 0, 4000)
        self.assertEqual(boundaries, [(0, 1000), (1000, 3000), (3000, 4000)])

    def test_equal_weights_split_evenly(self):
        beats = [{"suggested_duration_sec": 3.0}] * 3
        boundaries = _interpolate_sub_beat_boundaries(beats, 50920, 59840)
        self.assertEqual(len(boundaries), 3)
        self.assertEqual(boundaries[0][0], 50920)
        self.assertEqual(boundaries[-1][1], 59840)
        for i in range(len(boundaries) - 1):
            self.assertEqual(boundaries[i][1], boundaries[i + 1][0])

    def test_never_widens_the_outer_span(self):
        beats = [{"suggested_duration_sec": 999.0}, {"suggested_duration_sec": 1.0}]
        boundaries = _interpolate_sub_beat_boundaries(beats, 1000, 2000)
        self.assertEqual(boundaries[0][0], 1000)
        self.assertEqual(boundaries[-1][1], 2000)

    def test_empty_beats_returns_empty(self):
        self.assertEqual(_interpolate_sub_beat_boundaries([], 0, 1000), [])


class RealPunctuatedSpanTextTest(unittest.TestCase):
    def test_recovers_punctuated_text_for_a_real_span(self):
        voice_script = "He walked in. It was quiet. Nobody said a word for a long time."
        words, norm_tokens, token_word_idx = _build_word_token_index(voice_script, "en")
        pairs = []
        t = 0
        for w in "He walked in It was quiet Nobody said a word for a long time".split():
            pairs.append((w, t, t + 300))
            t += 300
        flat = _flatten_transcript(_whisper_words(pairs))
        result = _real_punctuated_span_text(0, pairs[-1][2], flat, words, norm_tokens, token_word_idx, "en")
        self.assertEqual(result, voice_script)

    def test_returns_empty_string_when_probe_not_locatable(self):
        voice_script = "He walked in. It was quiet."
        words, norm_tokens, token_word_idx = _build_word_token_index(voice_script, "en")
        flat = _flatten_transcript(_whisper_words([("completely", 0, 300), ("unrelated", 300, 600), ("words", 600, 900)]))
        result = _real_punctuated_span_text(0, 900, flat, words, norm_tokens, token_word_idx, "en")
        self.assertEqual(result, "")

    def test_returns_empty_string_for_too_short_a_span(self):
        voice_script = "He walked in."
        words, norm_tokens, token_word_idx = _build_word_token_index(voice_script, "en")
        flat = _flatten_transcript(_whisper_words([("He", 0, 300)]))
        result = _real_punctuated_span_text(0, 300, flat, words, norm_tokens, token_word_idx, "en")
        self.assertEqual(result, "")

    def test_short_overlapping_probe_span_recovers_instead_of_empty(self):
        # Live-canary fix (214377ac audit finding 4 follow-up): a span short
        # enough that the first-5/last-5-word probe windows overlap (or are
        # identical) used to return "" — the end-probe search started AFTER
        # the whole start-probe match, so it could never re-find text
        # already consumed locating the start. Real content showed this
        # emptying every one of a run's 5 short fallback spans.
        voice_script = (
            "He opened the door slowly. Workers unbolt the old sign from the "
            "wall. Everyone watched in silence."
        )
        words_seq = voice_script.replace(".", "").split()
        pairs = [(w, i * 200, (i + 1) * 200) for i, w in enumerate(words_seq)]
        flat = _flatten_transcript(_whisper_words(pairs))
        words, norm_tokens, token_word_idx = _build_word_token_index(voice_script, "en")

        idx = words_seq.index("Workers")
        start_ms, end_ms = idx * 200, (idx + 3) * 200  # "Workers unbolt the" — 3 words
        result = _real_punctuated_span_text(start_ms, end_ms, flat, words, norm_tokens, token_word_idx, "en")
        self.assertEqual(result, "Workers unbolt the")

    def test_six_word_overlapping_probe_span_recovers_all_words(self):
        # A span where start/end probes overlap but are NOT identical (6
        # raw words, probes are first-5/last-5) — still fully recoverable.
        voice_script = "X, an everything app, with Linda installed as chief executive."
        words_seq = voice_script.replace(",", "").replace(".", "").split()
        pairs = [(w, i * 200, (i + 1) * 200) for i, w in enumerate(words_seq)]
        flat = _flatten_transcript(_whisper_words(pairs))
        words, norm_tokens, token_word_idx = _build_word_token_index(voice_script, "en")

        start_ms, end_ms = 0, 6 * 200  # "X an everything app with Linda"
        result = _real_punctuated_span_text(start_ms, end_ms, flat, words, norm_tokens, token_word_idx, "en")
        self.assertEqual(result, "X, an everything app, with Linda")

    def test_long_non_overlapping_span_still_uses_real_end_probe_verification(self):
        # Sanity: the fix must not silently switch every span to
        # count-based recovery — a long span (no probe overlap, >9 raw
        # words) still goes through the two-probe path. Proven by tripping
        # the pre-existing "end probe not locatable" failure mode: Whisper
        # misheard the last few words as something that doesn't appear in
        # voice_script at all, so the end probe can never be located even
        # though the start probe (the first 5 real words) matches fine.
        voice_script = "one two three four five six seven eight nine ten eleven"
        words, norm_tokens, token_word_idx = _build_word_token_index(voice_script, "en")
        flat = _flatten_transcript(_whisper_words([
            ("one", 0, 200), ("two", 200, 400), ("three", 400, 600),
            ("four", 600, 800), ("five", 800, 1000), ("six", 1000, 1200),
            # Misheard tail — none of these appear in voice_script, so the
            # end probe ("completely garbled misheard words") can't match.
            ("completely", 1200, 1400), ("garbled", 1400, 1600),
            ("misheard", 1600, 1800), ("words", 1800, 2000),
        ]))
        result = _real_punctuated_span_text(0, 2000, flat, words, norm_tokens, token_word_idx, "en")
        self.assertEqual(result, "")


class SplitLongFallbackBeatsTest(unittest.TestCase):
    def _script_and_transcript(self):
        voice_script = (
            "He crossed the yard. Somehow, the prisoners crack it all. "
            "By nineteen forty-five, they've made eight million fake notes. "
            "That's about one hundred thirty-two million pounds. Enough to wreck a currency."
        )
        pairs = []
        t = 50920
        for w in (
            "He crossed the yard Somehow the prisoners crack it all By nineteen "
            "forty-five theyve made eight million fake notes Thats about one "
            "hundred thirty-two million pounds Enough to wreck a currency"
        ).split():
            pairs.append((w, t, t + 300))
            t += 300
        wt = _whisper_words(pairs)
        return voice_script, wt, pairs[-1][2]

    def test_splits_a_long_fallback_beat_exceeding_the_cap(self):
        voice_script, wt, _end = self._script_and_transcript()
        sections = [
            _section(0, 40000, 50920, missing=False),
            _section(1, 50920, 59840, missing=True),  # 8920ms, exceeds 4000ms cap
            _section(2, 59840, 63000, missing=False),
        ]
        with patch.object(sb, "generate_storyboard_batch", return_value=(_fake_split_beats(3), {"output_tokens": 400}, {})) as mocked:
            result = _split_long_fallback_beats(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="", image_style="",
                continuity_line="", language="en", max_hold_ms=4000, content_id="test",
            )
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(len(result), 5)  # 3 unaffected/split + 3 new - 1 removed = 5
        # Beat order is contiguous and renumbered.
        self.assertEqual([s["beat_order"] for s in result], [0, 1, 2, 3, 4])
        # The original outer span is fully preserved, no gap/overlap.
        self.assertEqual(result[0]["audio_end_ms"], result[1]["audio_start_ms"])
        self.assertEqual(result[1]["audio_start_ms"], 50920)
        self.assertEqual(result[3]["audio_end_ms"], 59840)
        self.assertEqual(result[3]["audio_end_ms"], result[4]["audio_start_ms"])
        for s in result:
            self.assertGreater(s["audio_end_ms"], s["audio_start_ms"])

    def test_does_not_split_a_real_anchor_even_if_long(self):
        voice_script, wt, _end = self._script_and_transcript()
        sections = [
            _section(0, 40000, 50920, missing=False),
            _section(1, 50920, 59840, missing=False),  # real anchor, not a fallback
        ]
        with patch.object(sb, "generate_storyboard_batch") as mocked:
            result = _split_long_fallback_beats(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="", image_style="",
                continuity_line="", language="en", max_hold_ms=4000, content_id="test",
            )
        mocked.assert_not_called()
        self.assertEqual(len(result), 2)

    def test_does_not_split_a_fallback_beat_under_the_cap(self):
        voice_script, wt, _end = self._script_and_transcript()
        sections = [
            _section(0, 40000, 50920, missing=False),
            _section(1, 50920, 53000, missing=True),  # 2080ms, under 4000ms cap
        ]
        with patch.object(sb, "generate_storyboard_batch") as mocked:
            result = _split_long_fallback_beats(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="", image_style="",
                continuity_line="", language="en", max_hold_ms=4000, content_id="test",
            )
        mocked.assert_not_called()
        self.assertEqual(len(result), 2)

    def test_does_not_split_when_span_has_too_few_sentences(self):
        # A span whose probe can't be located (or resolves to <2 sentences)
        # must be left untouched — no Claude call spent chasing a single
        # continuous idea.
        voice_script = "A single continuous unbroken sentence with no period anywhere at all in it"
        pairs = []
        t = 50920
        for w in voice_script.split():
            pairs.append((w, t, t + 300))
            t += 300
        wt = _whisper_words(pairs)
        sections = [
            _section(0, 40000, 50920, missing=False),
            _section(1, 50920, pairs[-1][2] + 300, missing=True),
        ]
        with patch.object(sb, "generate_storyboard_batch") as mocked:
            result = _split_long_fallback_beats(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="", image_style="",
                continuity_line="", language="en", max_hold_ms=4000, content_id="test",
            )
        mocked.assert_not_called()
        self.assertEqual(len(result), 2)

    def test_failed_call_leaves_beat_unchanged(self):
        voice_script, wt, _end = self._script_and_transcript()
        sections = [
            _section(0, 40000, 50920, missing=False),
            _section(1, 50920, 59840, missing=True),
        ]
        with patch.object(sb, "generate_storyboard_batch", side_effect=RuntimeError("boom")):
            result = _split_long_fallback_beats(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="", image_style="",
                continuity_line="", language="en", max_hold_ms=4000, content_id="test",
            )
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1]["audio_start_ms"], 50920)
        self.assertEqual(result[1]["audio_end_ms"], 59840)

    def test_empty_beats_returned_leaves_beat_unchanged(self):
        voice_script, wt, _end = self._script_and_transcript()
        sections = [
            _section(0, 40000, 50920, missing=False),
            _section(1, 50920, 59840, missing=True),
        ]
        with patch.object(sb, "generate_storyboard_batch", return_value=({"beats": []}, {"output_tokens": 0}, {})):
            result = _split_long_fallback_beats(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="", image_style="",
                continuity_line="", language="en", max_hold_ms=4000, content_id="test",
            )
        self.assertEqual(len(result), 2)


class RealContent90f2cbcdRegressionTest(unittest.TestCase):
    """Real voice_script excerpt and real Whisper word timings (taken
    directly from the persisted Script/AudioFile rows) for content
    90f2cbcd-74a9-401e-a17f-f75c1113253d, reproducing the exact 8.92s
    static-hold defect this mechanism fixes."""

    def test_real_beat_15_span_splits_into_three_beats(self):
        voice_script = (
            "Somehow, the prisoners crack it all.\n\n"
            "By nineteen forty-five, they've made eight million fake notes. "
            "That's about one hundred thirty-two million pounds. Enough, if "
            "dumped at once, to wreck Britain's entire currency."
        )
        whisper_pairs = [
            ("the", 50200, 50400), ("prisoners", 50760, 51100), ("crack", 51100, 51400),
            ("it", 51400, 51700), ("all", 51960, 52200),
            ("By", 52400, 52700), ("1945", 54120, 54300), ("they've", 54300, 54460),
            ("made", 54460, 54960), ("8", 54960, 55300), ("million", 55300, 55800),
            ("fake", 55800, 56880), ("notes", 56880, 56940),
            ("That's", 56940, 57260), ("about", 57260, 58420), ("132", 58420, 58760),
            ("million", 58760, 59400), ("pounds", 59400, 59700),
        ]
        wt = _whisper_words(whisper_pairs)

        sections = [
            _section(14, 46920, 50920, missing=False),
            _section(15, 50920, 59840, missing=True),  # the real 8920ms static hold
            _section(16, 59840, 64480, missing=False),
        ]
        fake = _fake_split_beats(3, prefix="press")
        with patch.object(sb, "generate_storyboard_batch", return_value=(fake, {"output_tokens": 500}, {})) as mocked:
            result = _split_long_fallback_beats(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="", image_style="",
                continuity_line="", language="en", max_hold_ms=4000, content_id="90f2cbcd",
            )

        self.assertEqual(mocked.call_count, 1)
        sent_text = mocked.call_args.kwargs["segment_text"]
        self.assertIn("eight million fake notes", sent_text)
        self.assertIn("one hundred thirty-two million pounds", sent_text)
        self.assertEqual(mocked.call_args.kwargs["target_beat_count"], 3)

        # 3 unaffected beats -> 5 total (14, 16 untouched + 3 new splits).
        self.assertEqual(len(result), 5)
        split_beats = [s for s in result if s["audio_start_ms"] >= 50920 and s["audio_end_ms"] <= 59840]
        self.assertEqual(len(split_beats), 3)
        self.assertEqual(split_beats[0]["audio_start_ms"], 50920)
        self.assertEqual(split_beats[-1]["audio_end_ms"], 59840)
        for s in split_beats:
            self.assertGreater(s["audio_end_ms"], s["audio_start_ms"])
            self.assertLess(s["audio_end_ms"] - s["audio_start_ms"], 4000)


if __name__ == "__main__":
    unittest.main()
