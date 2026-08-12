"""Runtime proof for the parent visual hold cap (last-line frozen-frame guard).

Even if a bad anchor slips past BOTH the hint proximity window
(tests/test_hint_search_proximity_window.py) AND the anchor span sanity check
(tests/test_boundary_span_sanity.py), no non-terminal parent beat may hold a
single image beyond ``settings.parent_visual_max_hold_ms`` (9 s default).
The cap is applied in ``split_into_beats()`` by advancing the next existing
beat — never by creating beats or touching audio/subtitle timing — via the
same shared core the child Short path already uses at its tighter 3 s ceiling
(plus an even tighter hook-window ceiling for the first few seconds of any
short-form render — see the hook-window tests below).

The runtime test drives the REAL ``split_into_beats`` chain (segment split →
hint hardening → merge → timestamp mapping with the new guards →
``_apply_visual_hold_cap``) on a real synthetic transcript. Only
``generate_storyboard_batch`` — the paid Claude call — is stubbed, per the
"stub only paid APIs, never internal logic" rule.
"""

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.config import settings
from app.agents.agent4_visuals.subagents.storyboard import (
    _PARENT_VISUAL_MAX_HOLD_MS,
    _apply_short_visual_hold_cap,
    _apply_visual_hold_cap,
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


def _section(order: int, start_ms: int, end_ms: int, *, script_text_missing: bool = True) -> dict:
    return {
        "section_order": order,
        "beat_order": order,
        "audio_start_ms": start_ms,
        "audio_end_ms": end_ms,
        "duration_sec": (end_ms - start_ms) / 1000,
        # Defaults True (fallback/interpolated) so every pre-existing test
        # that doesn't care about anchor-protection keeps its exact old
        # behavior unchanged — only tests that explicitly pass
        # script_text_missing=False exercise the "protect a real anchor"
        # skip path below.
        "script_text_missing": script_text_missing,
    }


class TestSharedHoldCapCore(unittest.TestCase):
    """Unit checks on _apply_visual_hold_cap and the child wrapper contract."""

    def test_parent_prefix_caps_and_logs(self):
        sections = [_section(0, 0, 15_000), _section(1, 15_000, 20_000)]
        with self.assertLogs(
            "app.agents.agent4_visuals.subagents.storyboard", level=logging.INFO
        ) as logs:
            capped = _apply_visual_hold_cap(
                sections, max_hold_ms=9_000, log_prefix="PARENT_VISUAL_HOLD_CAP"
            )
        self.assertEqual(capped[0]["audio_end_ms"], 9_000)
        self.assertEqual(capped[1]["audio_start_ms"], 9_000)
        self.assertEqual(capped[0]["duration_sec"], 9.0)
        self.assertTrue(any("PARENT_VISUAL_HOLD_CAP_APPLIED" in m for m in logs.output))
        self.assertFalse(any("SHORT_VISUAL_HOLD_CAP" in m for m in logs.output))

    def test_terminal_beat_is_exempt(self):
        sections = [_section(0, 0, 5_000), _section(1, 5_000, 30_000)]
        capped = _apply_visual_hold_cap(
            sections, max_hold_ms=9_000, log_prefix="PARENT_VISUAL_HOLD_CAP"
        )
        # No later beat exists to absorb the remainder — terminal stays intact.
        self.assertEqual(capped[1]["audio_end_ms"], 30_000)

    def test_never_drags_a_real_anchored_next_beat_earlier(self):
        # Beat 1 is a real Whisper anchor (script_text_missing=False) —
        # forcing its start earlier would show its image before the
        # narration it was actually matched to. The over-cap beat 0 is left
        # alone at this boundary instead.
        sections = [
            _section(0, 0, 15_000, script_text_missing=True),
            _section(1, 15_000, 20_000, script_text_missing=False),
        ]
        with self.assertLogs(
            "app.agents.agent4_visuals.subagents.storyboard", level=logging.INFO
        ) as logs:
            capped = _apply_visual_hold_cap(
                sections, max_hold_ms=9_000, log_prefix="PARENT_VISUAL_HOLD_CAP"
            )
        self.assertEqual(capped[0]["audio_end_ms"], 15_000)
        self.assertEqual(capped[1]["audio_start_ms"], 15_000)
        self.assertTrue(
            any("PARENT_VISUAL_HOLD_CAP_SKIPPED_REAL_ANCHOR" in m for m in logs.output),
            logs.output,
        )
        self.assertFalse(any("PARENT_VISUAL_HOLD_CAP_APPLIED" in m for m in logs.output))

    def test_hook_window_real_anchor_protection_yields_past_the_multiple_threshold(self):
        # Live-canary regression fix (content 254c2605): the multiple was
        # raised from 2x to 5x after 2x forced a legitimate single-sentence
        # hook beat, cutting it off mid-sentence and cascading into an
        # 11.48s freeze downstream (see the constant's own comment).
        # hook_hold_ms=1500 -> threshold is now 7500ms; a 9000ms hold has no
        # realistic single-sentence justification and is well past it.
        sections = [
            _section(0, 0, 9_000, script_text_missing=True),
            _section(1, 9_000, 13_000, script_text_missing=False),
        ]
        with self.assertLogs(
            "app.agents.agent4_visuals.subagents.storyboard", level=logging.INFO
        ) as logs:
            capped = _apply_visual_hold_cap(
                sections, max_hold_ms=4_000, log_prefix="SHORT_VISUAL_HOLD_CAP",
                hook_window_ms=3_000, hook_hold_ms=1_500,
            )
        # Forced despite the real anchor — the hold was too extreme.
        self.assertEqual(capped[0]["audio_end_ms"], 1_500)
        self.assertEqual(capped[1]["audio_start_ms"], 1_500)
        self.assertTrue(
            any("SHORT_VISUAL_HOLD_CAP_FORCED_DESPITE_REAL_ANCHOR" in m for m in logs.output),
            logs.output,
        )
        self.assertFalse(
            any("SHORT_VISUAL_HOLD_CAP_SKIPPED_REAL_ANCHOR" in m for m in logs.output),
        )

    def test_hook_window_real_anchor_protection_still_applies_below_the_multiple_threshold(self):
        # A hold within 5x the hook cap — e.g. a real, un-bundled single hook
        # sentence that simply takes a few seconds to narrate (content
        # 254c2605's real "A wall of syrup fifteen feet high swallows a
        # Boston street in seconds" beat measured 5540ms) — is still
        # protected as usual, not force-cut mid-sentence.
        sections = [
            _section(0, 0, 6_000, script_text_missing=True),
            _section(1, 6_000, 10_000, script_text_missing=False),
        ]
        capped = _apply_visual_hold_cap(
            sections, max_hold_ms=4_000, log_prefix="SHORT_VISUAL_HOLD_CAP",
            hook_window_ms=3_000, hook_hold_ms=1_500,
        )
        self.assertEqual(capped[0]["audio_end_ms"], 6_000)
        self.assertEqual(capped[1]["audio_start_ms"], 6_000)

    def test_hook_window_cascade_does_not_freeze_a_later_beat(self):
        # End-to-end reproduction of the real content 254c2605 defect: three
        # sequential real-anchored beats near the hook boundary, the first
        # two individually longer than the hook cap but each a legitimate
        # single narrated idea. At the old 2x multiple, forcing beats 0/1
        # down to 1500ms each cascaded beat 2's start to land exactly on the
        # hook-window edge, where it lost all protection and absorbed the
        # entire remaining real gap (11480ms) as a frozen frame. At 5x, both
        # real hook beats keep their natural timing and beat 2 never gets
        # pushed into the unprotected zone.
        sections = [
            _section(0, 0, 5_540, script_text_missing=False),
            _section(1, 5_540, 11_229, script_text_missing=False),
            _section(2, 11_229, 14_480, script_text_missing=True),
            _section(3, 14_480, 18_520, script_text_missing=False),
        ]
        capped = _apply_visual_hold_cap(
            sections, max_hold_ms=4_000, log_prefix="SHORT_VISUAL_HOLD_CAP",
            hook_window_ms=3_000, hook_hold_ms=1_500,
        )
        self.assertEqual((capped[0]["audio_start_ms"], capped[0]["audio_end_ms"]), (0, 5_540))
        self.assertEqual((capped[1]["audio_start_ms"], capped[1]["audio_end_ms"]), (5_540, 9_540))
        # Beat 2's hold shrinks from 3251ms (its own real span) to at most a
        # modest overage from the general cap — nowhere near the 11480ms a
        # cascade would have produced.
        beat2_dur = capped[2]["audio_end_ms"] - capped[2]["audio_start_ms"]
        self.assertLess(beat2_dur, 5_500)
        self.assertEqual(capped[3]["audio_start_ms"], 14_480)

    def test_hook_multiple_threshold_never_applies_outside_the_hook_window(self):
        # A beat starting AFTER the hook window uses the general cap/threshold
        # logic (parent-style unconditional protection), regardless of how
        # large the hold is.
        sections = [
            _section(0, 5_000, 20_000, script_text_missing=True),
            _section(1, 20_000, 24_000, script_text_missing=False),
        ]
        capped = _apply_visual_hold_cap(
            sections, max_hold_ms=4_000, log_prefix="SHORT_VISUAL_HOLD_CAP",
            hook_window_ms=3_000, hook_hold_ms=1_500,
        )
        self.assertEqual(capped[0]["audio_end_ms"], 20_000)
        self.assertEqual(capped[1]["audio_start_ms"], 20_000)

    def test_still_caps_normally_when_next_beat_is_fallback(self):
        # Explicit script_text_missing=True on the next beat behaves exactly
        # like the pre-existing (default) shape — regression guard.
        sections = [
            _section(0, 0, 15_000, script_text_missing=True),
            _section(1, 15_000, 20_000, script_text_missing=True),
        ]
        capped = _apply_visual_hold_cap(
            sections, max_hold_ms=9_000, log_prefix="PARENT_VISUAL_HOLD_CAP"
        )
        self.assertEqual(capped[0]["audio_end_ms"], 9_000)
        self.assertEqual(capped[1]["audio_start_ms"], 9_000)

    def test_missing_key_defaults_to_protecting_nothing_backward_compatible(self):
        # A section dict with no script_text_missing key at all (an older
        # caller, or a hand-built fixture) must behave exactly like the
        # pre-fix code — capped normally, never skipped.
        sections = [
            {"section_order": 0, "audio_start_ms": 0, "audio_end_ms": 15_000},
            {"section_order": 1, "audio_start_ms": 15_000, "audio_end_ms": 20_000},
        ]
        capped = _apply_visual_hold_cap(
            sections, max_hold_ms=9_000, log_prefix="PARENT_VISUAL_HOLD_CAP"
        )
        self.assertEqual(capped[0]["audio_end_ms"], 9_000)
        self.assertEqual(capped[1]["audio_start_ms"], 9_000)

    def test_below_cap_is_untouched(self):
        sections = [_section(0, 0, 4_000), _section(1, 4_000, 8_000)]
        capped = _apply_visual_hold_cap(
            sections, max_hold_ms=9_000, log_prefix="PARENT_VISUAL_HOLD_CAP"
        )
        self.assertEqual(
            [(s["audio_start_ms"], s["audio_end_ms"]) for s in capped],
            [(0, 4_000), (4_000, 8_000)],
        )

    def test_child_wrapper_keeps_short_log_and_default_cap(self):
        # Section starts after the hook window so only the general cap applies
        # here — the hook-window cap is covered by its own tests below.
        hook_window = settings.short_visual_hook_window_ms
        sections = [
            _section(0, hook_window, hook_window + 7_000),
            _section(1, hook_window + 7_000, hook_window + 10_000),
        ]
        with self.assertLogs(
            "app.agents.agent4_visuals.subagents.storyboard", level=logging.INFO
        ) as logs:
            capped = _apply_short_visual_hold_cap(sections)
        # Default Short cap (3 s from settings) applied under the SHORT log name.
        self.assertEqual(
            capped[0]["audio_end_ms"] - capped[0]["audio_start_ms"],
            settings.short_visual_max_hold_ms,
        )
        self.assertTrue(any("SHORT_VISUAL_HOLD_CAP_APPLIED" in m for m in logs.output))

    def test_child_wrapper_hook_window_uses_tighter_cap(self):
        # A beat starting inside the hook window is capped at
        # short_visual_hook_max_hold_ms, not the general short_visual_max_hold_ms.
        sections = [_section(0, 0, 7_000), _section(1, 7_000, 10_000)]
        with self.assertLogs(
            "app.agents.agent4_visuals.subagents.storyboard", level=logging.INFO
        ) as logs:
            capped = _apply_short_visual_hold_cap(sections)
        self.assertEqual(capped[0]["audio_end_ms"], settings.short_visual_hook_max_hold_ms)
        self.assertEqual(capped[1]["audio_start_ms"], settings.short_visual_hook_max_hold_ms)
        self.assertTrue(any("SHORT_VISUAL_HOLD_CAP_APPLIED" in m for m in logs.output))

    def test_hook_window_never_applies_to_parent_path(self):
        # hook_window_ms defaults to 0 for the parent path — a beat starting
        # at ms=0 must still be capped only by the general parent cap.
        sections = [_section(0, 0, 15_000), _section(1, 15_000, 20_000)]
        capped = _apply_visual_hold_cap(
            sections, max_hold_ms=9_000, log_prefix="PARENT_VISUAL_HOLD_CAP",
        )
        self.assertEqual(capped[0]["audio_end_ms"], 9_000)

    def test_hook_window_disabled_when_hook_hold_ms_is_none(self):
        sections = [_section(0, 0, 5_000), _section(1, 5_000, 8_000)]
        capped = _apply_visual_hold_cap(
            sections,
            max_hold_ms=3_000,
            log_prefix="SHORT_VISUAL_HOLD_CAP",
            hook_window_ms=3_000,
            hook_hold_ms=None,
        )
        # No hook cap configured -> general cap applies even inside the window.
        self.assertEqual(capped[0]["audio_end_ms"], 3_000)

    def test_constant_reads_settings(self):
        self.assertEqual(_PARENT_VISUAL_MAX_HOLD_MS, settings.parent_visual_max_hold_ms)
        self.assertEqual(_PARENT_VISUAL_MAX_HOLD_MS, 9_000)


class TestParentPathRuntime(unittest.TestCase):
    """split_into_beats applies the parent cap after real timestamp mapping."""

    def _storyboard_stub(self):
        def beat(order: int, start_hint: str) -> dict:
            return {
                "beat_order": order,
                "start_hint": start_hint,
                "end_hint": start_hint,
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
                beat(0, "alpha bravo charlie delta echo foxtrot"),
                beat(1, "nomatchone nomatchtwo nomatchthree nomatchfour nomatchfive nomatchsix"),
                beat(2, "gapone gaptwo gapthree gapfour gapfive gapsix"),
                beat(3, "golf hotel india juliet kilo lima"),
            ],
            "global_notes": [],
        }
        usage = {"output_tokens": 500, "input_tokens": 100}
        diag = {"was_truncated": False, "attempt_count": 1, "input_tokens": 100, "elapsed_ms": 5}
        return storyboard, usage, diag

    def test_long_interpolated_holds_are_capped(self):
        # Trusted anchors at 0 s (beat 0) and 30 s (beat 3); beats 1–2 unmatched.
        # Span sanity keeps the 30 s anchor (3 covering beats → threshold 36 s);
        # interpolation yields 10 s holds — all above the 9 s parent cap.
        #
        # Beat 3 is a REAL Whisper anchor (its own hint matches at word 75 =
        # 30 s), not a fallback beat — live-canary fix (content 3ff882b4):
        # the cap must never drag a real anchor's start earlier than where it
        # was actually matched (that is exactly the "semantic anticipation"
        # defect — an image appearing before the narration reaches it — a
        # real production run hit 12 times in one 33-beat Short). So beat 2's
        # own hold is left over-cap here (its next neighbour, beat 3, has a
        # real anchor to protect) while beats 0 and 1, whose next neighbours
        # are themselves fallback beats with no anchor to violate, still cap
        # normally.
        words = _words_with(
            {0: "alpha bravo charlie delta echo foxtrot",
             75: "golf hotel india juliet kilo lima"},
            total=90,
        )
        channel = SimpleNamespace(niche="mystery", tone="tense")
        voice_script = "[INTRO]\n" + " ".join(words)

        with patch(
            "app.agents.agent4_visuals.subagents.storyboard.generate_storyboard_batch",
            return_value=self._storyboard_stub(),
        ):
            with self.assertLogs(
                "app.agents.agent4_visuals.subagents.storyboard", level=logging.INFO
            ) as logs:
                sections = split_into_beats(
                    voice_script=voice_script,
                    duration_ms=90 * _WORD_MS,           # 36 s
                    channel=channel,
                    script_format="youtube_long",
                    whisper_transcript=_transcript(words),
                    allow_legacy_fallback=False,
                    language="en",
                )

        self.assertIsNotNone(sections)
        starts = [s["audio_start_ms"] for s in sections]
        holds = [s["audio_end_ms"] - s["audio_start_ms"] for s in sections]

        # Beats 0→1 and 1→2 still cap normally (their next neighbour is a
        # fallback beat). Beat 2→3 is skipped: beat 3 keeps its true 30 s
        # anchor instead of being forced to 27 s.
        self.assertEqual(starts, [0, 9_000, 18_000, 30_000])
        self.assertEqual(holds, [9_000, 9_000, 12_000, 6_000])
        self.assertEqual(sections[-1]["audio_end_ms"], 36_000)
        self.assertFalse(sections[3]["script_text_missing"])

        self.assertTrue(
            any("PARENT_VISUAL_HOLD_CAP_APPLIED" in m for m in logs.output), logs.output
        )
        self.assertTrue(
            any("PARENT_VISUAL_HOLD_CAP_SKIPPED_REAL_ANCHOR" in m for m in logs.output),
            logs.output,
        )


if __name__ == "__main__":
    unittest.main()
