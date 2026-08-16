"""Runtime proof for MAJOR check 23 (flux_prompt self-contradiction).

No external APIs are involved. These tests exercise the real
``validate_storyboard`` boundary so the finding shape is the same one a
future duplicate-prompt-repair fix (6b) or universal-artifact-clause fix
(6a) will be measured against. See
code_report/214377ac_visual_storyboard_quality_optimizations.md finding 6.
"""

from __future__ import annotations

import unittest

from app.agents.agent4_visuals.subagents.storyboard_validator import validate_storyboard


def beat(order: int, flux_prompt: str) -> dict:
    return {
        "beat_order": order,
        "audio_start_ms": order * 3000,
        "audio_end_ms": (order + 1) * 3000,
        "script_text": "The scene continues.",
        "visual_intent": "a concrete physical scene",
        "visual_type": "action",
        "visual_category": "object",
        "environment": "other",
        "flux_prompt": flux_prompt,
        "effect": "cut",
        "color_grade": "desaturated",
        "transition_to_next": "cut",
        "motif": "object",
        "beat_intensity": "medium",
        "suggested_duration_sec": 3.0,
        "media_strategy": "flux_generated",
        "media_url": "",
    }


def contradiction_issues(beats: list[dict]) -> list[dict]:
    return [issue for issue in validate_storyboard(beats) if issue["check"] == "prompt_contradiction"]


class PromptContradictionValidatorTest(unittest.TestCase):
    def test_two_conflicting_composition_distances_is_flagged(self) -> None:
        beats = [beat(0, "an office lobby, wide shot framing, eye-level angle, close-up framing.")]

        issues = contradiction_issues(beats)

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["severity"], "MAJOR")
        self.assertIn("shot distance", issues[0]["description"])

    def test_two_conflicting_composition_angles_is_flagged(self) -> None:
        beats = [beat(0, "an office lobby, close-up framing, low-angle upward view, "
                          "high-angle downward view.")]

        issues = contradiction_issues(beats)

        self.assertEqual(len(issues), 1)
        self.assertIn("camera angle", issues[0]["description"])

    def test_single_composition_clause_is_not_flagged(self) -> None:
        beats = [beat(0, "an office lobby, close-up framing, eye-level angle.")]

        self.assertEqual(contradiction_issues(beats), [])

    def test_no_logos_alongside_a_positive_logo_mention_is_flagged(self) -> None:
        beats = [beat(
            0,
            "a bird-logo-shaped wall panel in a corporate lobby, photorealistic, "
            "no watermark, no signature, no visible date or timestamp, no logos.",
        )]

        issues = contradiction_issues(beats)

        self.assertEqual(len(issues), 1)
        self.assertIn("'logo'", issues[0]["description"])

    def test_no_logos_with_no_positive_mention_is_not_flagged(self) -> None:
        # The common, correct case: UNIVERSAL_NO_ARTIFACT_CLAUSE appended to
        # an ordinary beat with no logo subject at all.
        beats = [beat(
            0,
            "an office lobby with a marble floor, photorealistic, "
            "no watermark, no signature, no visible date or timestamp, no logos.",
        )]

        self.assertEqual(contradiction_issues(beats), [])

    def test_no_visible_logos_with_intervening_word_is_still_detected(self) -> None:
        beats = [beat(
            0,
            "a large logo mounted above the entrance, photorealistic, "
            "no visible logos in the background.",
        )]

        issues = contradiction_issues(beats)

        self.assertEqual(len(issues), 1)

    def test_empty_prompt_is_skipped(self) -> None:
        beats = [beat(0, "")]

        self.assertEqual(contradiction_issues(beats), [])

    def test_clean_prompt_with_no_negation_at_all_is_not_flagged(self) -> None:
        beats = [beat(0, "an office lobby with a marble floor, photorealistic, sharp focus.")]

        self.assertEqual(contradiction_issues(beats), [])

    def test_without_logos_is_recognized_as_negation(self) -> None:
        # 214377ac audit finding 6a follow-up: the shared negation predicate
        # (has_positive_word_mention) must recognize "without X" as negation,
        # not just "no X" — a real contradiction still fires when a genuine
        # positive mention is also present.
        beats = [beat(
            0,
            "a company logo mounted on the sign, storefront without logos elsewhere, "
            "photorealistic.",
        )]

        issues = contradiction_issues(beats)

        self.assertEqual(len(issues), 1)
        self.assertIn("'logo'", issues[0]["description"])

    def test_logo_free_alongside_a_positive_mention_is_flagged(self) -> None:
        beats = [beat(
            0,
            "a company logo mounted on the sign, a logo-free delivery van parked nearby, "
            "photorealistic.",
        )]

        issues = contradiction_issues(beats)

        self.assertEqual(len(issues), 1)

    def test_logo_free_alone_with_no_positive_mention_is_not_flagged(self) -> None:
        beats = [beat(0, "a logo-free storefront facade, photorealistic.")]

        self.assertEqual(contradiction_issues(beats), [])

    def test_unbranded_alone_is_not_flagged(self) -> None:
        beats = [beat(0, "an unbranded delivery van parked outside, photorealistic.")]

        self.assertEqual(contradiction_issues(beats), [])


class NonCanonicalFramingContradictionTest(unittest.TestCase):
    """Fix batch item 2 (code_report/prompt_mutation_pipeline_audit.md Tier
    2a): a non-canonical wide/establishing/aerial framing statement in
    Claude's own prose, co-occurring with an appended canonical composition
    clause, is the same class of self-contradiction as two canonical
    phrases stacked — just phrased differently. Fixture is the real
    audited f71183e3 beat 1 prompt."""

    def test_wide_establishing_shot_plus_canonical_close_up_is_flagged(self) -> None:
        beats = [beat(
            1,
            "a narrow cobblestone lane, coffeehouse signs hanging overhead, "
            "wide establishing shot, overcast diffuse daylight, "
            "cinematic_cartoon illustration, no readable text, no logos, "
            "close-up framing, low-angle upward view.",
        )]

        issues = contradiction_issues(beats)

        self.assertEqual(len(issues), 1)
        self.assertIn("wide establishing shot", issues[0]["description"])
        self.assertIn("close-up framing", issues[0]["description"])

    def test_aerial_view_plus_canonical_angle_is_flagged(self) -> None:
        beats = [beat(
            2,
            "a walled city on the horizon, aerial view of the encampment, "
            "photorealistic, over-the-shoulder angle.",
        )]

        self.assertEqual(len(contradiction_issues(beats)), 1)

    def test_panoramic_plus_canonical_distance_is_flagged(self) -> None:
        beats = [beat(
            3,
            "endless campfires across the plain, wide panoramic shot, "
            "photorealistic, medium shot framing.",
        )]

        self.assertEqual(len(contradiction_issues(beats)), 1)

    def test_wide_establishing_shot_alone_with_no_canonical_clause_is_not_flagged(self) -> None:
        # A beat that only ever states its framing once (no appended
        # canonical clause at all) has nothing to contradict.
        beats = [beat(
            4,
            "a quiet suburban street, wide establishing shot at eye level, "
            "photorealistic.",
        )]

        self.assertEqual(contradiction_issues(beats), [])

    def test_bare_from_above_describing_light_is_not_flagged(self) -> None:
        # Deliberately excluded from _NONCANONICAL_DISTANCE_RE: a corpus
        # review showed "from above" overwhelmingly describes light-source
        # direction in this pipeline's real prompts, not camera position.
        # Must never be treated as a framing contradiction.
        beats = [beat(
            5,
            "folded hands on a desk, faint lantern light from above, "
            "photorealistic, close-up framing, eye-level angle.",
        )]

        self.assertEqual(contradiction_issues(beats), [])


if __name__ == "__main__":
    unittest.main()
