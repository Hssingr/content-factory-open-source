"""Runtime proof for the dense real-anchored beat-run consolidation and the
terminal-beat minimum-hold floor — live-canary fix, prisoners/forgery
counterfeiting review (code_report/short_form_review_feedback_gap_analysis.md
findings 1 and 3).

Root cause: `_drop_surplus_fallback_beats()` only ever thins a cluster of
UNMATCHED (fallback) beats packed into too small a real span — a run of
correctly-matched, real-anchored beats (exactly what a fast, clause-per-
sentence narration passage with every hint successfully located produces)
was never eligible for any thinning, no matter how choppy the resulting cut
rate. `_consolidate_dense_beat_runs()` is the deterministic backstop for
that gap, and `_apply_terminal_beat_min_hold()` guarantees the video's final
(payoff) beat always holds long enough to register, independent of whatever
intensity tier produced it.

Both functions are pure, deterministic, no AI call, no I/O — no stubbing
needed (CLAUDE.md §19.1).
"""

import unittest

from app.agents.agent4_visuals.subagents.storyboard import (
    _apply_terminal_beat_min_hold,
    _consolidate_dense_beat_runs,
    _DENSE_RUN_PER_BEAT_CEILING_MS,
    _HOLD_CAP_MIN_REMAINING_SPAN_MS,
    _TERMINAL_BEAT_MIN_HOLD_MS,
)


def _beat(order: int, start: int, end: int, **overrides) -> dict:
    beat = {
        "beat_order": order,
        "section_order": order,
        "audio_start_ms": start,
        "audio_end_ms": end,
        "script_text_missing": False,
        "visual_intent": f"intent {order}",
        "flux_prompt": f"flux prompt {order}",
        "motif": "object",
        "visual_type": "b-roll",
        "visual_category": "object",
        "environment": "indoor_domestic",
        "effect": "cut",
        "color_grade": "desaturated",
        "transition_to_next": "cut",
        "beat_intensity": "high",
        "suggested_duration_sec": 1.5,
        "media_strategy": "flux_generated",
        "media_url": "",
        "media_type": "image",
        "start_hint": "",
        "end_hint": "",
    }
    beat.update(overrides)
    return beat


class ConsolidateDenseBeatRunsTest(unittest.TestCase):
    def test_dense_run_is_consolidated_into_fewer_beats(self):
        # Six consecutive ~800ms beats packed into a 4.8s span — a real,
        # rapid-fire cluster, well under _DENSE_RUN_PER_BEAT_CEILING_MS each.
        beats = [
            _beat(0, 0, 800),
            _beat(1, 800, 1600),
            _beat(2, 1600, 2400),
            _beat(3, 2400, 3200),
            _beat(4, 3200, 4000),
            _beat(5, 4000, 4800),
        ]
        result = _consolidate_dense_beat_runs(beats, content_id="test")
        self.assertLess(len(result), len(beats))
        # Contiguous, gap-free, non-inverted, and spans the original range.
        self.assertEqual(result[0]["audio_start_ms"], 0)
        self.assertEqual(result[-1]["audio_end_ms"], 4800)
        for a, b in zip(result, result[1:]):
            self.assertEqual(a["audio_end_ms"], b["audio_start_ms"])
        for section in result:
            self.assertGreater(section["audio_end_ms"], section["audio_start_ms"])
        # beat_order/section_order renumbered contiguously.
        self.assertEqual([s["beat_order"] for s in result], list(range(len(result))))
        self.assertEqual([s["section_order"] for s in result], list(range(len(result))))

    def test_run_with_enough_room_per_beat_is_untouched(self):
        # Each beat is under the per-beat ceiling, but the run's own span
        # already gives each one comfortable room (~2.5s each) — not a
        # rapid-fire cluster, just legitimately short beats spread out.
        beats = [
            _beat(0, 0, 1500),
            _beat(1, 1500, 4000),
            _beat(2, 4000, 6500),
        ]
        result = _consolidate_dense_beat_runs(beats, content_id="test")
        self.assertIs(result, beats)

    def test_short_run_below_minimum_beat_count_is_untouched(self):
        # Only 2 short beats in a row — below _DENSE_RUN_MIN_BEATS (3).
        beats = [
            _beat(0, 0, 5000),
            _beat(1, 5000, 5800),
            _beat(2, 5800, 6600),
            _beat(3, 6600, 12000),
        ]
        result = _consolidate_dense_beat_runs(beats, content_id="test")
        self.assertIs(result, beats)

    def test_no_beats_under_ceiling_returns_original_list(self):
        beats = [_beat(0, 0, 3000), _beat(1, 3000, 6000), _beat(2, 6000, 9000)]
        result = _consolidate_dense_beat_runs(beats, content_id="test")
        self.assertIs(result, beats)

    def test_dense_run_at_end_of_list_still_reaches_the_final_boundary(self):
        beats = [
            _beat(0, 0, 5000),
            _beat(1, 5000, 5700),
            _beat(2, 5700, 6400),
            _beat(3, 6400, 7100),
            _beat(4, 7100, 7800),
        ]
        result = _consolidate_dense_beat_runs(beats, content_id="test")
        self.assertEqual(result[-1]["audio_end_ms"], 7800)
        for a, b in zip(result, result[1:]):
            self.assertEqual(a["audio_end_ms"], b["audio_start_ms"])

    def test_survivors_keep_their_own_flux_prompt_and_hints(self):
        beats = [
            _beat(0, 0, 800, flux_prompt="printing plates being loaded"),
            _beat(1, 800, 1600, flux_prompt="ink rollers turning"),
            _beat(2, 1600, 2400, flux_prompt="a sheet feeding through"),
            _beat(3, 2400, 3200, flux_prompt="stacked sheets forming"),
        ]
        result = _consolidate_dense_beat_runs(beats, content_id="test")
        self.assertLess(len(result), len(beats))
        # Every surviving prompt came from one of the original beats — never
        # invented, never blank.
        original_prompts = {b["flux_prompt"] for b in beats}
        for section in result:
            self.assertIn(section["flux_prompt"], original_prompts)

    def test_degenerate_zero_timestamp_beats_are_left_untouched(self):
        # A caller that hasn't run real timestamp mapping yet (e.g. a test
        # harness stubbing map_storyboard_beats_to_timestamps/
        # _apply_visual_hold_cap to isolate a different mechanism) can feed
        # beats that all share audio_start_ms=audio_end_ms=0 — every beat
        # duration is 0, which is under the ceiling, so a naive
        # implementation collapses all of them into one zero-width beat.
        # Must instead leave every beat alone: there is no real span to
        # redistribute.
        beats = [_beat(i, 0, 0) for i in range(5)]
        result = _consolidate_dense_beat_runs(beats, content_id="test")
        self.assertEqual(len(result), 5)
        for section in result:
            self.assertEqual(section["audio_start_ms"], 0)
            self.assertEqual(section["audio_end_ms"], 0)

    def test_per_beat_ceiling_boundary_beat_is_not_treated_as_dense(self):
        # A beat exactly at the ceiling does not count as "short" for run
        # detection (strict less-than).
        beats = [
            _beat(0, 0, _DENSE_RUN_PER_BEAT_CEILING_MS),
            _beat(1, _DENSE_RUN_PER_BEAT_CEILING_MS, 2 * _DENSE_RUN_PER_BEAT_CEILING_MS),
            _beat(2, 2 * _DENSE_RUN_PER_BEAT_CEILING_MS, 3 * _DENSE_RUN_PER_BEAT_CEILING_MS),
        ]
        result = _consolidate_dense_beat_runs(beats, content_id="test")
        self.assertIs(result, beats)


class TerminalBeatMinHoldTest(unittest.TestCase):
    def test_short_terminal_beat_is_extended_by_shrinking_previous_beat(self):
        beats = [
            _beat(0, 0, 10000),
            _beat(1, 10000, 20000),
            _beat(2, 20000, 20000 + 800),  # 800ms terminal beat — a flash
        ]
        result = _apply_terminal_beat_min_hold(beats, content_id="test")
        last = result[-1]
        prev = result[-2]
        self.assertGreaterEqual(last["audio_end_ms"] - last["audio_start_ms"], _TERMINAL_BEAT_MIN_HOLD_MS)
        # Never touches anything before the second-to-last beat.
        self.assertEqual(result[0], beats[0])
        # Contiguous — no gap or overlap introduced at the shrunk boundary.
        self.assertEqual(prev["audio_end_ms"], last["audio_start_ms"])
        # The previous beat's own start (and its real Whisper anchor) is untouched.
        self.assertEqual(prev["audio_start_ms"], 10000)
        # The terminal beat's own end (its real anchor/hold-cap outcome) is untouched.
        self.assertEqual(last["audio_end_ms"], 20800)

    def test_terminal_beat_already_meeting_floor_is_untouched(self):
        beats = [
            _beat(0, 0, 10000),
            _beat(1, 10000, 20000),
            _beat(2, 20000, 20000 + _TERMINAL_BEAT_MIN_HOLD_MS + 500),
        ]
        result = _apply_terminal_beat_min_hold(beats, content_id="test")
        self.assertIs(result, beats)

    def test_no_room_in_previous_beat_leaves_list_untouched(self):
        # Previous beat's own span is already at the minimum remaining floor
        # — there is nothing safe to take from it.
        prev_start = 10000
        prev_end = prev_start + _HOLD_CAP_MIN_REMAINING_SPAN_MS
        beats = [
            _beat(0, 0, prev_start),
            _beat(1, prev_start, prev_end),
            _beat(2, prev_end, prev_end + 800),
        ]
        result = _apply_terminal_beat_min_hold(beats, content_id="test")
        self.assertIs(result, beats)

    def test_single_beat_list_is_untouched(self):
        beats = [_beat(0, 0, 500)]
        result = _apply_terminal_beat_min_hold(beats, content_id="test")
        self.assertIs(result, beats)


if __name__ == "__main__":
    unittest.main()
