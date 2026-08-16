"""Runtime proof for 6c: consolidated architectural/freestanding signage
group in `_TEXT_PROP_MATERIAL_REFRAMES`, checked before the document group.

Root cause (Gate B, code_report/214377ac_visual_storyboard_quality_optimizations.md
finding 6c), confirmed against real persisted data from run
214377ac-20f2-4af6-a88f-a50d8312dbd6:

- Beat 21's surviving `visual_intent` ("A blank single-letter sign panel
  being mounted...") matched the document group's bare "letter" keyword —
  `\bletter\b` matches inside "single-**letter**" because the hyphen is a
  real regex word boundary — even though the same text also matched the
  correct dedicated sign group. The document group won only because it was
  checked first in table order.
- Beat 18's original prompt (not persisted — only inferred from the
  post-sanitization text and the deterministic candidate-selection math)
  used "signage", which was the *board* group's own exclusive keyword (the
  dedicated sign group's `\bsign\b` pattern structurally cannot match
  "signage" — the trailing "-age" breaks the boundary), producing the wrong
  (chalk/price-board) reframe for an architectural building sign.

Fix: one consolidated signage group (building/wall/storefront sign, sign,
street sign, name tag, label, id card, license) checked FIRST, and the
document group's bare "letter" replaced with multi-word phrases ("a
letter", "handwritten letter", "love letter") so a hyphenated compound that
only contains the bare word can no longer collide with it.
"""

from __future__ import annotations

import unittest

from app.agents.agent4_visuals.services.flux_generator import (
    _TEXT_PROP_MATERIAL_REFRAMES,
    derive_text_prop_prompt,
)

_SIGNAGE_KEYWORDS, _SIGNAGE_CANDIDATES = _TEXT_PROP_MATERIAL_REFRAMES[0]
_DOCUMENT_KEYWORDS, _DOCUMENT_CANDIDATES = _TEXT_PROP_MATERIAL_REFRAMES[1]
_BOARD_KEYWORDS, _BOARD_CANDIDATES = next(
    (kw, cand) for kw, cand in _TEXT_PROP_MATERIAL_REFRAMES if kw[0] == "board"
)


def _resolved_group(result: str) -> str:
    if any(candidate in result for candidate in _SIGNAGE_CANDIDATES):
        return "signage"
    if any(candidate in result for candidate in _DOCUMENT_CANDIDATES):
        return "document"
    if any(candidate in result for candidate in _BOARD_CANDIDATES):
        return "board"
    return "other"


class TableStructureTest(unittest.TestCase):
    def test_signage_group_is_checked_first(self) -> None:
        self.assertIn("sign", _SIGNAGE_KEYWORDS)
        self.assertIn("signage", _SIGNAGE_KEYWORDS)

    def test_document_group_is_checked_second(self) -> None:
        self.assertIn("document", _DOCUMENT_KEYWORDS)

    def test_signage_and_storefront_removed_from_board_group(self) -> None:
        self.assertNotIn("signage", _BOARD_KEYWORDS)
        self.assertNotIn("storefront", _BOARD_KEYWORDS)

    def test_document_group_no_longer_has_the_bare_letter_keyword(self) -> None:
        self.assertNotIn("letter", _DOCUMENT_KEYWORDS)
        self.assertIn("a letter", _DOCUMENT_KEYWORDS)
        self.assertIn("handwritten letter", _DOCUMENT_KEYWORDS)
        self.assertIn("love letter", _DOCUMENT_KEYWORDS)

    def test_no_standalone_sign_group_remains(self) -> None:
        # The old separate ("sign", "street sign", ...) group must be fully
        # merged into the new signage group, not left as a duplicate.
        sign_only_groups = [
            kw for kw, _cand in _TEXT_PROP_MATERIAL_REFRAMES
            if kw != _SIGNAGE_KEYWORDS and "sign" in kw
        ]
        self.assertEqual(sign_only_groups, [])


class RealBeat21RegressionTest(unittest.TestCase):
    """The exact real, surviving visual_intent from beat 21 of run
    214377ac…, used as the flux_prompt too (simulating what the lost
    original prompt likely resembled) — must now resolve to the signage
    group, never document."""

    _REAL_VISUAL_INTENT = (
        "A blank single-letter sign panel being mounted in place of the "
        "old logo, symbolizing the rebrand without showing legible text."
    )

    def test_resolves_to_signage_not_document(self) -> None:
        beat = {
            "beat_order": 21,
            "flux_prompt": (
                "cinematic cartoon illustration of a blank single-letter sign "
                "panel being mounted in place of the old logo"
            ),
            "visual_intent": self._REAL_VISUAL_INTENT,
        }
        result = derive_text_prop_prompt(beat)
        self.assertEqual(_resolved_group(result), "signage")

    def test_hyphenated_single_letter_does_not_match_the_multiword_document_phrases(self) -> None:
        # Direct proof of the hyphen-boundary guard: none of the new
        # multi-word document phrases match "single-letter" the way the old
        # bare "letter" keyword did.
        from app.agents.agent4_visuals.services.flux_generator import _plural_aware_keyword_pattern
        haystack = self._REAL_VISUAL_INTENT.lower()
        for phrase in ("a letter", "handwritten letter", "love letter"):
            self.assertIsNone(
                _plural_aware_keyword_pattern(phrase).search(haystack),
                f"{phrase!r} unexpectedly matched inside {haystack!r}",
            )


class RealBeat18RegressionTest(unittest.TestCase):
    """Beat 18's original prompt is not recoverable (not persisted — see
    the diagnostic-gap note below), so this fixture uses "signage" directly
    (the confirmed board-group-exclusive keyword the group match was traced
    to) rather than claiming to reproduce the lost original text verbatim."""

    def test_signage_mention_resolves_to_signage_not_board(self) -> None:
        beat = {
            "beat_order": 18,
            "flux_prompt": (
                "cinematic cartoon illustration of a large weathered blue "
                "bird-shaped signage panel leaning against a bare office wall"
            ),
            "visual_intent": (
                "A cracked, weathered blue bird-shaped sign lying discarded "
                "against an office wall."
            ),
        }
        result = derive_text_prop_prompt(beat)
        self.assertEqual(_resolved_group(result), "signage")


class HyphenatedCompoundGuardTest(unittest.TestCase):
    """General guard beyond the one real fixture: no new multi-word document
    phrase may match a hyphenated compound containing only the bare word."""

    def test_various_hyphenated_letter_compounds_do_not_match(self) -> None:
        # Each compound has "letter" as the SECOND half of a hyphenated
        # word, with no article/adjective immediately before it within the
        # compound — the shape that broke the old bare "letter" keyword.
        # ("a letter-perfect performance" is deliberately excluded: "a
        # letter" is a genuine, correct substring there — "letter" is the
        # FIRST half of that compound, not the hyphen-joined second half.)
        from app.agents.agent4_visuals.services.flux_generator import _plural_aware_keyword_pattern
        compounds = ("a single-letter sign", "a two-letter code", "a block-letter sign")
        for text in compounds:
            for phrase in ("a letter", "handwritten letter", "love letter"):
                self.assertIsNone(
                    _plural_aware_keyword_pattern(phrase).search(text.lower()),
                    f"{phrase!r} unexpectedly matched inside {text!r}",
                )


class GenuineDocumentMentionsStillWorkTest(unittest.TestCase):
    """Regression: a genuine (non-hyphenated, non-signage-adjacent) letter/
    document mention must still resolve to the document group."""

    def test_a_letter_still_resolves_to_document(self) -> None:
        beat = {
            "beat_order": 3,
            "flux_prompt": "watercolor illustration, she opens a letter from her sister",
            "visual_intent": "she opens a letter from her sister",
        }
        result = derive_text_prop_prompt(beat)
        self.assertEqual(_resolved_group(result), "document")

    def test_handwritten_letter_still_resolves_to_document(self) -> None:
        beat = {
            "beat_order": 4,
            "flux_prompt": "watercolor illustration, a handwritten letter on the desk",
            "visual_intent": "a handwritten letter on the desk",
        }
        result = derive_text_prop_prompt(beat)
        self.assertEqual(_resolved_group(result), "document")

    def test_document_word_itself_still_resolves_to_document(self) -> None:
        beat = {
            "beat_order": 5,
            "flux_prompt": "watercolor illustration, a legal document on the table",
            "visual_intent": "a legal document on the table",
            "visual_type": "document",
        }
        result = derive_text_prop_prompt(beat)
        self.assertEqual(_resolved_group(result), "document")


class GenuineBoardMentionsStillWorkTest(unittest.TestCase):
    def test_notice_board_still_resolves_to_board_without_signage_or_storefront(self) -> None:
        # "notice board" (not "price board" — that phrase is a separate,
        # pre-existing gap: it is listed in _TEXT_PROP_MATERIAL_REFRAMES's
        # board group but was never in _TEXT_PROP_KEYWORDS, the detection
        # gate, so a "price board" beat never reaches derive_text_prop_prompt()
        # in production at all. Out of scope for 6c; not fixed here.)
        beat = {
            "beat_order": 6,
            "flux_prompt": "watercolor illustration, a notice board outside the shop",
            "visual_intent": "a notice board outside the shop",
        }
        result = derive_text_prop_prompt(beat)
        self.assertEqual(_resolved_group(result), "board")


if __name__ == "__main__":
    unittest.main()
