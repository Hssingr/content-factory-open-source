"""Runtime proof for MINOR check 24 (recurring prop family across the whole
beat set).

No external APIs are involved. These tests exercise the real
``validate_storyboard`` boundary. This check exists because the windowed/
exact-match repetition checks (9-11, 15-16) cannot see the same concrete
object recurring many beats apart under different environment/motif/effect
combinations — the audited run's sink at beats 0, 13, and 23 went
unflagged by every existing check. See
code_report/214377ac_visual_storyboard_quality_optimizations.md finding 5.
"""

from __future__ import annotations

import unittest

from app.agents.agent4_visuals.subagents.storyboard_validator import validate_storyboard


ENVIRONMENTS = ["indoor_office", "urban_street", "laboratory", "vehicle", "corridor_interior"]
EFFECTS = ["cut", "pan", "push_in", "zoom_out", "fade_in"]


def beat(order: int, visual_intent: str, flux_prompt: str, *, script_text: str = "") -> dict:
    return {
        "beat_order": order,
        "audio_start_ms": order * 3000,
        "audio_end_ms": (order + 1) * 3000,
        "script_text": script_text or "The story continues to a new moment.",
        "visual_intent": visual_intent,
        "visual_type": "action",
        "visual_category": "object",
        "environment": ENVIRONMENTS[order % len(ENVIRONMENTS)],
        "flux_prompt": flux_prompt,
        "effect": EFFECTS[order % len(EFFECTS)],
        "color_grade": "desaturated",
        "transition_to_next": "cut",
        "motif": "object",
        "beat_intensity": "medium",
        "suggested_duration_sec": 3.0,
        "media_strategy": "flux_generated",
        "media_url": "",
    }


def filler_beat(order: int) -> dict:
    return beat(order, "an unrelated moment in the story", "a generic office corridor, sharp focus.")


def repetition_issues(beats: list[dict]) -> list[dict]:
    return [issue for issue in validate_storyboard(beats) if issue["check"] == "prop_family_repetition"]


class PropFamilyRepetitionValidatorTest(unittest.TestCase):
    def test_three_far_apart_occurrences_with_no_callback_is_flagged(self) -> None:
        beats = [
            beat(0, "a man carries a white porcelain sink through a lobby",
                 "a man carrying a white porcelain sink through a corporate lobby, photorealistic."),
            *[filler_beat(i) for i in range(1, 13)],
            beat(13, "the free insulin claim spreads online",
                 "a man holding a porcelain sink beside a laptop, photorealistic."),
            *[filler_beat(i) for i in range(14, 23)],
            beat(23, "two years after that sink",
                 "a utility sink installed in a storage room, photorealistic."),
        ]

        issues = repetition_issues(beats)

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["severity"], "MINOR")
        self.assertIn("sink", issues[0]["description"])

    def test_explicit_callback_marker_on_the_later_occurrence_exempts_it(self) -> None:
        beats = [
            beat(0, "a man carries a white porcelain sink through a lobby",
                 "a man carrying a white porcelain sink through a corporate lobby, photorealistic."),
            *[filler_beat(i) for i in range(1, 13)],
            beat(13, "the free insulin claim spreads online",
                 "a man holding a porcelain sink beside a laptop, photorealistic."),
            *[filler_beat(i) for i in range(14, 23)],
            beat(23, "two years later, back at the same sink",
                 "a utility sink installed in a storage room, photorealistic."),
        ]

        self.assertEqual(repetition_issues(beats), [])

    def test_callback_marker_on_an_adjacent_beat_still_exempts_it(self) -> None:
        beats = [
            beat(0, "a man carries a white porcelain sink through a lobby",
                 "a man carrying a white porcelain sink through a corporate lobby, photorealistic."),
            *[filler_beat(i) for i in range(1, 13)],
            beat(13, "the free insulin claim spreads online",
                 "a man holding a porcelain sink beside a laptop, photorealistic."),
            *[filler_beat(i) for i in range(14, 22)],
            beat(22, "two years later", "a calendar page turning, photorealistic."),
            beat(23, "the storage room", "a utility sink installed in a storage room, photorealistic."),
        ]

        self.assertEqual(repetition_issues(beats), [])

    def test_only_two_occurrences_is_not_flagged(self) -> None:
        beats = [
            beat(0, "a man carries a white porcelain sink through a lobby",
                 "a man carrying a white porcelain sink through a corporate lobby, photorealistic."),
            *[filler_beat(i) for i in range(1, 13)],
            beat(13, "the free insulin claim spreads online",
                 "a man holding a porcelain sink beside a laptop, photorealistic."),
        ]

        self.assertEqual(repetition_issues(beats), [])

    def test_independent_families_are_tracked_and_flagged_separately(self) -> None:
        beats = [
            beat(0, "a phone buzzes with a notification",
                 "a smartphone lighting up on a nightstand, photorealistic."),
            beat(1, "a red line drops sharply on a trading floor",
                 "a red stock ticker graph on a trading floor, photorealistic."),
            *[filler_beat(i) for i in range(2, 11)],
            beat(11, "the phone rings in an empty hallway",
                 "a phone ringing in an empty hallway, photorealistic."),
            beat(12, "the numbers keep falling",
                 "a financial chart dropping in a dim room, photorealistic."),
            *[filler_beat(i) for i in range(13, 22)],
            beat(22, "the phone buzzes one last time",
                 "a phone lighting up on a kitchen counter, photorealistic."),
            beat(23, "the losses are total",
                 "a stock chart flatlining in a dim room, photorealistic."),
        ]

        issues = repetition_issues(beats)
        flagged_families = {
            "phone" if "phone" in issue["description"] else "financial_graph"
            for issue in issues
        }

        self.assertEqual(len(issues), 2)
        self.assertEqual(flagged_families, {"phone", "financial_graph"})


if __name__ == "__main__":
    unittest.main()
