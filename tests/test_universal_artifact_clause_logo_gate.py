"""Runtime proof for 6a: UNIVERSAL_NO_ARTIFACT_CLAUSE's "no logos" sub-clause
is dropped whenever the prompt genuinely requests a logo/brand-mark/emblem
to be visible ANYWHERE — a whole-prompt, negation-aware scan, not a
primary-subject-window one.

History: a window-limited version (mirroring `_is_primary_subject_text_prop()`'s
structured-field-or-early-window rule) was tried first and proven wrong
against the real persisted beats for run 214377ac-20f2-4af6-a88f-a50d8312dbd6
— beat 0 requests "a bird-logo-shaped wall panel... blurred in background",
described well past any reasonable primary-subject window, so the
window-limited check left ALL 28 beats unchanged, including the audit's own
named example. `_is_primary_subject_logo()` now calls
`storyboard_validator.has_positive_word_mention()` — the same negation-aware,
whole-prompt predicate check 23 (`prompt_contradiction`) uses — so the two
mechanisms can never disagree. Re-running the 28-beat diff against the real
data with this version: exactly beat 0 changes, zero others. See
code_report/214377ac_visual_storyboard_quality_optimizations.md finding 6a.
"""

from __future__ import annotations

import unittest

from app.agents.agent4_visuals.services.flux_generator import (
    UNIVERSAL_NO_ARTIFACT_CLAUSE,
    _NO_ARTIFACT_CLAUSE_BASE,
    _is_primary_subject_logo,
    build_no_artifact_clause,
)


def beat(flux_prompt: str, **overrides) -> dict:
    base = {
        "beat_order": 0,
        "flux_prompt": flux_prompt,
        "visual_type": "b-roll",
        "motif": "object",
    }
    base.update(overrides)
    return base


class OrdinaryBeatsAreByteIdentical(unittest.TestCase):
    """A beat with no genuine logo request anywhere must produce the exact,
    unchanged UNIVERSAL_NO_ARTIFACT_CLAUSE string."""

    def test_plain_office_beat_is_unchanged(self) -> None:
        prompt = "cinematic cartoon illustration, an empty office lobby with a marble floor"
        clause = build_no_artifact_clause(beat(prompt), prompt)
        self.assertEqual(clause, UNIVERSAL_NO_ARTIFACT_CLAUSE)
        self.assertIn("no logos", clause)

    def test_document_beat_is_unchanged(self) -> None:
        prompt = "cinematic cartoon illustration, a stack of papers on a wooden desk"
        clause = build_no_artifact_clause(beat(prompt, visual_type="document"), prompt)
        self.assertEqual(clause, UNIVERSAL_NO_ARTIFACT_CLAUSE)

    def test_the_boilerplate_no_logos_clause_alone_is_unchanged(self) -> None:
        # The universal clause itself always carries "no logos" — a beat
        # with no OTHER logo mention must not be mistaken for a positive
        # request just because the negated boilerplate is present.
        prompt = (
            "cinematic cartoon illustration, an empty corporate lobby at night, "
            "no watermark, no signature, no visible date or timestamp, no logos"
        )
        clause = build_no_artifact_clause(beat(prompt), prompt)
        self.assertEqual(clause, UNIVERSAL_NO_ARTIFACT_CLAUSE)


class RealAuditedCaseNowChanges(unittest.TestCase):
    """The exact real, persisted beat 0 prompt from run 214377ac… — a logo
    mentioned only as background/context, well outside any primary-subject
    window. This must now be detected and the clause narrowed."""

    _REAL_BEAT_0_PROMPT = (
        "cinematic_cartoon illustration, white porcelain sink cradled in "
        "both arms at chest height, close-up angled shot, glossy "
        "tech-company lobby with glass turnstiles and a large illuminated "
        "bird-logo-shaped wall panel blurred in background, bright "
        "fluorescent lobby lighting, bold clean outlines, flat bright "
        "color fills, stylized illustration, no text, no logos, "
        "no watermark, no signature, no visible date or timestamp, no logos"
    )

    def test_real_beat_0_is_detected_as_a_logo_request(self) -> None:
        self.assertTrue(_is_primary_subject_logo(beat(self._REAL_BEAT_0_PROMPT), self._REAL_BEAT_0_PROMPT))

    def test_real_beat_0_clause_is_narrowed(self) -> None:
        clause = build_no_artifact_clause(beat(self._REAL_BEAT_0_PROMPT), self._REAL_BEAT_0_PROMPT)
        self.assertEqual(clause, _NO_ARTIFACT_CLAUSE_BASE)
        self.assertNotIn("no logos", clause)
        self.assertIn("no watermark", clause)


class LogoRequestAnywhereInThePromptNarrowsTheClause(unittest.TestCase):
    def test_logo_named_immediately_after_the_style_marker_is_detected(self) -> None:
        prompt = "cinematic cartoon illustration, a company logo mounted above the entrance"
        self.assertTrue(_is_primary_subject_logo(beat(prompt), prompt))
        clause = build_no_artifact_clause(beat(prompt), prompt)
        self.assertEqual(clause, _NO_ARTIFACT_CLAUSE_BASE)

    def test_logo_mentioned_only_as_background_context_is_still_detected(self) -> None:
        prompt = (
            "cinematic cartoon illustration, an empty conference room with "
            "chairs stacked against the far wall near a faded company logo"
        )
        self.assertTrue(_is_primary_subject_logo(beat(prompt), prompt))

    def test_brand_mark_phrase_is_detected(self) -> None:
        prompt = "cinematic cartoon illustration, a large brand mark on the wall"
        self.assertTrue(_is_primary_subject_logo(beat(prompt), prompt))

    def test_emblem_phrase_is_detected(self) -> None:
        prompt = "cinematic cartoon illustration, a metal emblem bolted to the gate"
        self.assertTrue(_is_primary_subject_logo(beat(prompt), prompt))


class NegativeContextNeverTriggersNarrowing(unittest.TestCase):
    """Guards required: "no logos" must not count as a positive mention,
    and negative-context forms (logo-free, unbranded, without logos, logos
    removed) must not trigger narrowing."""

    def test_no_logos_alone_is_not_positive(self) -> None:
        prompt = "cinematic cartoon illustration, an office lobby, no logos"
        self.assertFalse(_is_primary_subject_logo(beat(prompt), prompt))

    def test_logo_free_is_not_positive(self) -> None:
        prompt = "cinematic cartoon illustration, a logo-free storefront facade"
        self.assertFalse(_is_primary_subject_logo(beat(prompt), prompt))

    def test_unbranded_is_not_positive(self) -> None:
        prompt = "cinematic cartoon illustration, an unbranded delivery van parked outside"
        self.assertFalse(_is_primary_subject_logo(beat(prompt), prompt))

    def test_without_logos_is_not_positive(self) -> None:
        prompt = "cinematic cartoon illustration, a storefront without logos on display"
        self.assertFalse(_is_primary_subject_logo(beat(prompt), prompt))

    def test_logos_removed_is_not_positive(self) -> None:
        prompt = "cinematic cartoon illustration, a delivery truck with its logos removed"
        self.assertFalse(_is_primary_subject_logo(beat(prompt), prompt))

    def test_negative_context_clause_still_produces_the_full_clause(self) -> None:
        prompt = "cinematic cartoon illustration, a logo-free storefront facade"
        clause = build_no_artifact_clause(beat(prompt), prompt)
        self.assertEqual(clause, UNIVERSAL_NO_ARTIFACT_CLAUSE)


class UsesCurrentPromptTextNotStaleBeatField(unittest.TestCase):
    def test_caller_supplied_flux_prompt_overrides_the_beats_own_stale_field(self) -> None:
        # Mirrors has_bright_lighting_evidence()'s convention: the gate must
        # evaluate the CURRENT (possibly already sanitized) prompt text a
        # caller passes in, not the beat dict's own original flux_prompt.
        stale = beat("cinematic cartoon illustration, an empty office lobby")
        current_prompt = "cinematic cartoon illustration, a large company logo on the wall"
        self.assertTrue(_is_primary_subject_logo(stale, current_prompt))
        self.assertFalse(_is_primary_subject_logo(stale))  # falls back to the stale field


if __name__ == "__main__":
    unittest.main()
