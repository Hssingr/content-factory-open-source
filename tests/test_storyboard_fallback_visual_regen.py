"""Runtime proof for fallback-beat visual regeneration (214377ac audit
finding 4).

Gate C (code_report/214377ac_visual_storyboard_quality_optimizations.md)
tested whether a deterministic mismatch score could separate "fallback but
fine" from "fallback and wrong" before spending a regeneration call — it
could not: content-word overlap put 9 of 23 known-fine real-anchored beats
at the identical maximum-mismatch score as all 5 known-bad fallback beats
(spoken narration and visual-prompt prose don't share vocabulary by
construction), and proper-noun overlap produced zero signal on any of the
5 target beats. Decision: fallback status alone (script_text_missing=True)
is the defect signal, not a proxy needing further scoring — regenerate
unconditionally, with a short-span skip (regenerating from almost no
narration risks a worse image than the current one) and a per-content cap
(bounds worst-case paid-call cost).

No live external API calls anywhere (CLAUDE.md §19.1) — the paid
`generate_storyboard_batch()` boundary is always stubbed.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from app.agents.agent4_visuals.subagents.storyboard import (
    _build_word_token_index,
    _flatten_transcript,
    _real_punctuated_span_text,
    _regenerate_fallback_beat_visuals,
)
from app.agents.agent4_visuals.subagents import storyboard as sb


def _section(order: int, start: int, end: int, *, missing: bool = False,
             source: str = "whisper_transcript", **overrides) -> dict:
    section = {
        "beat_order": order,
        "section_order": order,
        "audio_start_ms": start,
        "audio_end_ms": end,
        "script_text_missing": missing,
        "script_text_source": source,
        "visual_intent": f"intent {order}",
        "motif": "object",
        "visual_type": "b-roll",
        "visual_category": "object",
        "environment": "indoor_domestic",
        "flux_prompt": f"flux prompt {order}",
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


def _fake_regen_beat(prefix: str = "regen") -> dict:
    return {
        "beats": [{
            "beat_order": 0,
            "visual_intent": f"{prefix} visual intent",
            "flux_prompt": f"{prefix} flux prompt",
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
        }],
    }


def _long_span_script_and_transcript():
    """A fallback span long enough (9 words, non-overlapping probes) to
    recover cleanly via _real_punctuated_span_text()."""
    voice_script = (
        "He crossed the yard. Workers unbolt the old bird sign from the wall "
        "quickly. Everyone watched in silence."
    )
    pairs = []
    t = 50920
    for w in (
        "He crossed the yard Workers unbolt the old bird sign from the wall "
        "quickly Everyone watched in silence"
    ).split():
        pairs.append((w, t, t + 300))
        t += 300
    wt = _whisper_words(pairs)
    return voice_script, wt


class RegenerateFallbackBeatVisualsTest(unittest.TestCase):
    def test_regenerates_a_fallback_beat_via_exactly_one_scoped_call(self):
        voice_script, wt = _long_span_script_and_transcript()
        # Word timings run 300ms apart starting at t=50920: "He"(0) "crossed"(1)
        # "the"(2) "yard."(3) "Workers"(4)@52120 ... "quickly."(13)@54820-55120
        # "Everyone"(14)@55120. The fallback span below covers exactly
        # "Workers unbolt the old bird sign from the wall quickly." (9 words).
        sections = [
            _section(0, 40000, 52120, missing=False),
            _section(1, 52120, 55120, missing=True,
                     source="proportional_fallback_span_text"),
            _section(2, 55120, 58000, missing=False),
        ]
        with patch.object(
            sb, "generate_storyboard_batch",
            return_value=(_fake_regen_beat(), {"output_tokens": 120}, {}),
        ) as mocked:
            result = _regenerate_fallback_beat_visuals(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="",
                image_style="", continuity_line="", language="en", content_id="test",
            )

        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(mocked.call_args.kwargs["target_beat_count"], 1)
        self.assertIn("Workers unbolt", mocked.call_args.kwargs["segment_text"])

        # 1:1 replacement — same beat count, same beat_order, same timing.
        self.assertEqual(len(result), 3)
        self.assertEqual(result[1]["beat_order"], 1)
        self.assertEqual(result[1]["audio_start_ms"], 52120)
        self.assertEqual(result[1]["audio_end_ms"], 55120)
        self.assertEqual(result[1]["script_text_source"], "regenerated_from_fallback_span")
        self.assertTrue(result[1]["script_text_missing"])
        self.assertIn("regen", result[1]["visual_intent"])
        self.assertIn("regen", result[1]["flux_prompt"])
        # Untouched beats are byte-identical.
        self.assertEqual(result[0], sections[0])
        self.assertEqual(result[2], sections[2])

    def test_short_span_fallback_beat_is_skipped_with_zero_calls(self):
        # "unbolt the" (2 words) — recovers to "" via
        # _real_punctuated_span_text() (too short for the probe mechanism),
        # which is well under _FALLBACK_REGEN_MIN_SPAN_WORDS either way.
        voice_script = "Workers unbolt the old bird sign from the wall."
        pairs = []
        t = 50920
        for w in "Workers unbolt the old bird sign from the wall".split():
            pairs.append((w, t, t + 300))
            t += 300
        wt = _whisper_words(pairs)
        sections = [
            _section(0, 40000, 50920, missing=False),
            _section(1, 51220, 51820, missing=True,
                     source="proportional_fallback_span_text"),  # "unbolt the"
        ]
        with patch.object(sb, "generate_storyboard_batch") as mocked:
            result = _regenerate_fallback_beat_visuals(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="",
                image_style="", continuity_line="", language="en", content_id="test",
            )
        mocked.assert_not_called()
        self.assertEqual(result[1], sections[1])

    def test_failed_call_leaves_beat_unchanged(self):
        voice_script, wt = _long_span_script_and_transcript()
        sections = [
            _section(0, 40000, 52120, missing=False),
            _section(1, 52120, 55120, missing=True,
                     source="proportional_fallback_span_text"),
        ]
        with patch.object(sb, "generate_storyboard_batch", side_effect=RuntimeError("boom")):
            result = _regenerate_fallback_beat_visuals(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="",
                image_style="", continuity_line="", language="en", content_id="test",
            )
        self.assertEqual(result[1], sections[1])

    def test_empty_beats_returned_leaves_beat_unchanged(self):
        voice_script, wt = _long_span_script_and_transcript()
        sections = [
            _section(0, 40000, 52120, missing=False),
            _section(1, 52120, 55120, missing=True,
                     source="proportional_fallback_span_text"),
        ]
        with patch.object(
            sb, "generate_storyboard_batch",
            return_value=({"beats": []}, {"output_tokens": 0}, {}),
        ):
            result = _regenerate_fallback_beat_visuals(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="",
                image_style="", continuity_line="", language="en", content_id="test",
            )
        self.assertEqual(result[1], sections[1])

    def test_cap_stops_further_calls(self):
        voice_script = (
            "He crossed the yard. Workers unbolt the old bird sign from the wall "
            "quickly. Someone else moves the heavy crate across the floor slowly. "
            "Everyone watched in silence."
        )
        pairs = []
        t = 50920
        for w in (
            "He crossed the yard Workers unbolt the old bird sign from the wall "
            "quickly Someone else moves the heavy crate across the floor slowly "
            "Everyone watched in silence"
        ).split():
            pairs.append((w, t, t + 300))
            t += 300
        wt = _whisper_words(pairs)
        # Word indices: 0:He 1:crossed 2:the 3:yard 4:Workers...13:quickly
        # 14:Someone...23:slowly 24:Everyone...27:silence. Each span below
        # covers exactly one 9-10-word fallback narration run.
        sections = [
            _section(0, 40000, 52120, missing=False),
            _section(1, 52120, 55120, missing=True,
                     source="proportional_fallback_span_text"),  # "Workers...quickly."
            _section(2, 55120, 57920, missing=True,
                     source="proportional_fallback_span_text"),  # "Someone...slowly."
        ]
        with (
            patch.object(sb.settings, "fallback_beat_visual_regen_cap", 1),
            patch.object(
                sb, "generate_storyboard_batch",
                return_value=(_fake_regen_beat(), {"output_tokens": 50}, {}),
            ) as mocked,
        ):
            result = _regenerate_fallback_beat_visuals(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="",
                image_style="", continuity_line="", language="en", content_id="test",
            )

        self.assertEqual(mocked.call_count, 1)  # cap=1, second beat never attempted
        self.assertEqual(result[1]["script_text_source"], "regenerated_from_fallback_span")
        self.assertEqual(result[2], sections[2])  # untouched — cap reached first

    def test_split_fallback_source_beats_are_never_touched(self):
        # A beat _split_long_fallback_beats() already regenerated
        # (script_text_source="split_fallback_span_text") already has fresh
        # visual content — must not be regenerated a second time.
        voice_script, wt = _long_span_script_and_transcript()
        sections = [
            _section(0, 50920, 53520, missing=True, source="split_fallback_span_text"),
        ]
        with patch.object(sb, "generate_storyboard_batch") as mocked:
            result = _regenerate_fallback_beat_visuals(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="",
                image_style="", continuity_line="", language="en", content_id="test",
            )
        mocked.assert_not_called()
        self.assertEqual(result, sections)

    def test_real_anchored_beats_are_never_touched(self):
        voice_script, wt = _long_span_script_and_transcript()
        sections = [
            _section(0, 50920, 53520, missing=False, source="whisper_transcript"),
        ]
        with patch.object(sb, "generate_storyboard_batch") as mocked:
            result = _regenerate_fallback_beat_visuals(
                sections, voice_script, wt,
                channel=object(), script_format="solo_short", visual_style="",
                image_style="", continuity_line="", language="en", content_id="test",
            )
        mocked.assert_not_called()
        self.assertEqual(result, sections)


class RealContent214377acRegressionTest(unittest.TestCase):
    """Real voice_script excerpt and real Whisper word timings for beat 21
    of run 214377ac-20f2-4af6-a88f-a50d8312dbd6 (one of the 5 audited
    known-bad fallback beats). Confirmed directly against the live database
    at Gate C time: ALL 5 known-bad beats recover to an EMPTY span via
    `_real_punctuated_span_text()` — not because they lack narration, but
    because the probe-based recovery mechanism (5-word start/end probes)
    structurally cannot relocate a probe it already consumed when the raw
    span is short enough for the two probes to overlap. This is a
    pre-existing property of `_real_punctuated_span_text()` (already shared
    with `_split_long_fallback_beats()`), not something this new pass
    introduces — documented here so the "would skip all 5 on this real
    run" finding stays a reproducible regression, not just a chat claim.
    """

    def test_real_beat_21_span_recovers_empty_and_is_skipped(self):
        voice_script = (
            'By next summer, he pushes further. Workers unbolt the bird logo. '
            'Twitter becomes X, an "everything app," with Linda Yaccarino '
            'installed as chief executive while Musk keeps ultimate control.'
        )
        # Real, unmodified Whisper word timings (seconds -> ms) from the
        # persisted AudioFile.whisper_transcript for this content/language.
        whisper_pairs = [
            ("he", 66540, 66680), ("pushes", 66680, 66900), ("further", 66900, 67400),
            ("Workers", 68580, 68580), ("unbolt", 68580, 69120), ("the", 69120, 69400),
            ("bird", 69400, 69580), ("logo", 69580, 69960),
            ("Twitter", 70660, 70700), ("becomes", 70700, 71200), ("X", 71200, 71660),
            ("an", 72100, 72300), ("everything", 72300, 72680), ("app", 72680, 73000),
            ("with", 73480, 73680), ("Linda", 73680, 73960),
            ("Iaccarino", 73960, 74580), ("installed", 74580, 75040),
            ("as", 75040, 75320), ("chief", 75320, 75580), ("executive", 75580, 76020),
        ]
        wt = _whisper_words(whisper_pairs)
        flat = _flatten_transcript(wt)
        words, norm_tokens, token_word_idx = _build_word_token_index(voice_script, "en")

        # The real, persisted VideoSection span for beat 21.
        span_text = _real_punctuated_span_text(
            70915, 73960, flat, words, norm_tokens, token_word_idx, "en",
        )
        self.assertEqual(span_text, "")

        sections = [
            _section(20, 66540, 70915, missing=False),
            _section(21, 70915, 73960, missing=True,
                     source="proportional_fallback_span_text"),
            _section(22, 73960, 76020, missing=False),
        ]
        with patch.object(sb, "generate_storyboard_batch") as mocked:
            result = _regenerate_fallback_beat_visuals(
                sections, voice_script, wt,
                channel=object(), script_format="youtube_long", visual_style="",
                image_style="", continuity_line="", language="en", content_id="214377ac",
            )
        mocked.assert_not_called()
        self.assertEqual(result[1], sections[1])


if __name__ == "__main__":
    unittest.main()
