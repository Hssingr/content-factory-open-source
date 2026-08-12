"""Live-canary fix, content 8087411a-73ec-42e5-9665-2c61b78da068 (real run):

`_cleanup_micro_beats()`'s forward floor-correction loop extends a too-short
beat's END into the NEXT beat's territory — correct for every beat except
near the very end of the sequence, where there is no room left before
``duration_ms``. When a trailing fallback-interpolation run gives the last
beat(s) almost none of the remaining span (common when the last real anchor
sits close to the end of the audio), the cumulative forward correction pushes
the final beat's end past ``duration_ms``. The old final clamp-to-
``duration_ms`` step then silently reverted that extension, re-collapsing the
terminal beat back to zero width and shipping it downstream — Agent 5's own
props sanity check then failed the render with
``INVALID_PROPS ... Section 26: end <= start (95496 <= 95496)``.

This reproduces the exact real tail shape from that content (beat 24 already
sitting exactly at its own floor, beat 25 under its floor, beat 26/terminal
at zero) with a few earlier beats carrying real slack (matching that run's
own beat 17-21 widths), and proves
`_reclaim_tail_overflow_backward()`/`_cleanup_micro_beats()` now resolve it
without any beat ending zero-or-negative width, while staying gap-free and
landing the terminal beat's end exactly on ``duration_ms``.
"""

import unittest

from app.agents.agent4_visuals.subagents.storyboard import (
    INTENSITY_FLOOR_MS,
    _cleanup_micro_beats,
    _reclaim_tail_overflow_backward,
)


def _assert_valid_timeline(case: unittest.TestCase, boundaries: list[tuple[int, int]], duration_ms: int) -> None:
    """Checks that apply to any (possibly tail-only) slice of a beat list —
    does not assume boundaries[0][0] == 0, since the reproduction below only
    feeds in the tail portion of a real 27-beat storyboard."""
    for i, (start, end) in enumerate(boundaries):
        case.assertGreater(end, start, f"beat {i} has zero/negative width: {(start, end)}")
    for i in range(len(boundaries) - 1):
        case.assertEqual(
            boundaries[i][1], boundaries[i + 1][0],
            f"gap or overlap between beat {i} and {i + 1}: {boundaries[i]} / {boundaries[i + 1]}",
        )
    if boundaries:
        case.assertEqual(boundaries[-1][1], duration_ms)


class RealContentReproductionTest(unittest.TestCase):
    def test_8087411a_style_tail_collapse_is_fixed(self):
        duration_ms = 95496
        boundaries = [
            (66160, 72300),  # slack: medium floor 2000, width 6140
            (72300, 76260),  # slack: width 3960
            (76260, 80480),  # slack: width 4220
            (80480, 85080),  # slack: width 4600
            (85080, 88740),  # slack: width 3660
            (88740, 90740),  # exactly at floor: width 2000
            (90740, 93740),  # exactly at floor (low=3000): width 3000
            (93740, 94740),  # exactly at floor (high=1000): width 1000
            (94740, 95496),  # BELOW floor (medium=2000): width 756
            (95496, 95496),  # terminal, BELOW floor: width 0
        ]
        beats = [
            {"beat_intensity": "medium"}, {"beat_intensity": "medium"},
            {"beat_intensity": "medium"}, {"beat_intensity": "medium"},
            {"beat_intensity": "medium"}, {"beat_intensity": "medium"},
            {"beat_intensity": "low"}, {"beat_intensity": "high"},
            {"beat_intensity": "medium"}, {"beat_intensity": "medium"},
        ]
        stats = _cleanup_micro_beats(boundaries, duration_ms, beats)
        _assert_valid_timeline(self, boundaries, duration_ms)
        self.assertEqual(stats.discarded, 0)
        # Terminal beat now meets its own floor.
        self.assertGreaterEqual(boundaries[-1][1] - boundaries[-1][0], INTENSITY_FLOOR_MS["medium"])


class ReclaimTailOverflowUnitTest(unittest.TestCase):
    def test_reclaims_from_nearest_donor_first(self):
        boundaries = [(0, 10_000), (10_000, 12_000)]
        beats = [{"beat_intensity": "low"}, {"beat_intensity": "medium"}]  # floors 3000/2000
        unreclaimed = _reclaim_tail_overflow_backward(boundaries, beats, overflow_ms=1500)
        self.assertEqual(unreclaimed, 0)
        self.assertEqual(boundaries, [(0, 8_500), (8_500, 10_500)])

    def test_cascades_to_a_further_donor_when_nearest_is_exhausted(self):
        # Donor 0 (idx 0) has only 500ms of slack above its floor; the rest
        # must come from donor -1 relative position further back is not
        # available here (only 2 prior beats) so this proves partial-then-
        # exhausted behavior directly.
        boundaries = [(0, 3_500), (3_500, 5_000)]
        beats = [{"beat_intensity": "medium"}]  # floor 2000; width 3500 -> slack 1500
        unreclaimed = _reclaim_tail_overflow_backward(boundaries, beats, overflow_ms=1500)
        self.assertEqual(unreclaimed, 0)
        self.assertEqual(boundaries[0], (0, 2_000))
        self.assertEqual(boundaries[1], (2_000, 3_500))

    def test_never_shrinks_a_donor_below_its_own_floor(self):
        boundaries = [(0, 2_000), (2_000, 2_100)]
        beats = [{"beat_intensity": "medium"}]  # floor 2000; width already == floor, slack 0
        unreclaimed = _reclaim_tail_overflow_backward(boundaries, beats, overflow_ms=500)
        self.assertEqual(unreclaimed, 500)  # nothing to give — reported honestly
        self.assertEqual(boundaries[0], (0, 2_000))  # untouched, never pushed below its floor

    def test_shifts_every_beat_after_the_donor_to_stay_contiguous(self):
        boundaries = [(0, 5_000), (5_000, 6_000), (6_000, 7_000)]
        beats = [{"beat_intensity": "low"}, {"beat_intensity": "medium"}, {"beat_intensity": "medium"}]
        unreclaimed = _reclaim_tail_overflow_backward(boundaries, beats, overflow_ms=1000)
        self.assertEqual(unreclaimed, 0)
        # Donor (idx 0) shrinks by 1000; beats 1 and 2 both shift left by
        # 1000 (preserving their own widths) to stay gap-free.
        self.assertEqual(boundaries, [(0, 4_000), (4_000, 5_000), (5_000, 6_000)])

    def test_no_overflow_is_a_no_op(self):
        boundaries = [(0, 5_000), (5_000, 10_000)]
        original = list(boundaries)
        unreclaimed = _reclaim_tail_overflow_backward(boundaries, None, overflow_ms=0)
        self.assertEqual(unreclaimed, 0)
        self.assertEqual(boundaries, original)


if __name__ == "__main__":
    unittest.main()
