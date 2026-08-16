"""Live-canary fix, content 3ff882b4-6852-4e7e-a854-c638402b8273 (real run):

A beat whose original, on-topic prompt read "...a stack of freshly printed
nineteen forties newspapers sliding off a printing press conveyor..." was
silently reframed into a completely unrelated "wax seal on parchment" scene
because the reframe-table lookup used a strict `\\bnewspaper\\b` match, which
does not match the plural "newspapers" — so the correct, on-topic reframe
group was never selected, and the lookup fell through to a generic
`motif == "document"` fallback with zero connection to the real scene.

Keyword matching now tolerates a trailing "s"/"es" plural
(`_plural_aware_keyword_pattern`) — this remains true and load-bearing
after fix batch item 1 (code_report/prompt_mutation_pipeline_audit.md
Tier 1), even though the destructive reframe-table lookup itself is gone:
plural-aware matching still drives both `is_text_prop_beat()`'s detection
gate and `_is_primary_subject_text_prop()`'s classification.

The era-preservation regex (`_ERA_DESCRIPTOR_RE`) this file used to test
directly no longer exists — it was only ever a helper for reconstructing
an era phrase into the now-deleted reframed prompt. Era/period language is
no longer at risk of being dropped at all: the fix means the original
prompt (era phrase included) is never discarded in the first place.
"""

from app.agents.agent4_visuals.services.flux_generator import (
    _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE,
    _is_primary_subject_text_prop,
    _matched_text_prop_keyword,
    _plural_aware_keyword_pattern,
    derive_text_prop_prompt,
    is_text_prop_beat,
)


def _beat(flux_prompt: str, **extra) -> dict:
    return {
        "beat_order": 12,
        "flux_prompt": flux_prompt,
        "visual_intent": extra.pop("visual_intent", ""),
        "motif": extra.pop("motif", "document"),
        "visual_type": extra.pop("visual_type", "document"),
        "environment": extra.pop("environment", "industrial"),
        **extra,
    }


_ORIGINAL_PROMPT = (
    "caricature illustration, exaggerated proportions, a stack of freshly "
    "printed nineteen forties newspapers sliding off a printing press "
    "conveyor at an oblique angle, dim industrial interior, no watermark, "
    "no signature, no visible date or timestamp, no logos"
)


def test_plural_newspapers_still_detected_and_classified_primary():
    beat = _beat(_ORIGINAL_PROMPT)
    assert is_text_prop_beat(beat)
    assert _matched_text_prop_keyword(beat) is not None
    # motif/visual_type are "document" here, and the prompt's own text
    # names "newspapers" (plural) — the narrowed motif short-circuit
    # (fix batch item 1) still correctly classifies this primary, because
    # the plural-aware match finds a real keyword in the prompt text itself.
    assert _is_primary_subject_text_prop(beat)


def test_plural_form_original_scene_and_era_both_survive_verbatim():
    # The exact real defect this file is named for: previously the plural
    # miss caused the reframe to fall through to a generic template that
    # dropped the newspaper/printing-press scene AND the "nineteen forties"
    # era entirely. Now nothing is discarded — the fix for this defect is
    # structural (never rebuild the prompt), not a smarter regex.
    beat = _beat(_ORIGINAL_PROMPT)
    out = derive_text_prop_prompt(beat)
    assert "newspapers" in out.lower()
    assert "printing press" in out.lower()
    assert "nineteen forties" in out.lower()
    assert "dim industrial interior" in out.lower()
    assert _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE in out


def test_singular_newspaper_still_detected_unchanged_regression():
    # Same phrasing/shape as the plural case — proves plural-matching is
    # additive and doesn't disturb the already-working singular case.
    beat = _beat(
        "cinematic cartoon illustration, bold clean outlines, "
        "Straight-on view of a newspaper headline",
        motif="document", visual_type="document", environment="other",
    )
    assert _is_primary_subject_text_prop(beat)
    out = derive_text_prop_prompt(beat)
    assert "newspaper headline" in out
    assert _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE in out


def test_plural_calendar_and_document_keywords_also_match():
    # visual_intent left empty deliberately — a non-empty default here would
    # itself contain a text-prop keyword and contaminate every iteration's
    # match (matched_text_prop_keyword scans flux_prompt+visual_intent+motif
    # combined and returns the first _TEXT_PROP_KEYWORDS-order hit, not the
    # first hit by text position).
    for keyword_singular, keyword_plural in [
        ("document", "documents"),
        ("poster", "posters"),
        ("sign", "signs"),
        ("calendar", "calendars"),
        ("book", "books"),
    ]:
        beat_singular = _beat(f"cinematic cartoon illustration of a {keyword_singular} on a table",
                               visual_intent="", motif="other", visual_type="b-roll", environment="other")
        beat_plural = _beat(f"cinematic cartoon illustration of {keyword_plural} on a table",
                             visual_intent="", motif="other", visual_type="b-roll", environment="other")
        assert _matched_text_prop_keyword(beat_singular) == keyword_singular
        assert _matched_text_prop_keyword(beat_plural) == keyword_singular, (
            f"plural {keyword_plural!r} failed to match keyword {keyword_singular!r}"
        )


def test_hyphenated_single_letter_does_not_match_multiword_letter_phrases():
    # Folded in from the deleted tests/test_signage_document_group_consolidation.py
    # (that file tested the now-deleted reframe-table's group resolution;
    # this specific regression — a hyphenated compound like "single-letter"
    # must not match the multi-word "a letter"/"handwritten letter"/"love
    # letter" phrases via the hyphen's own word-boundary — is still real and
    # still worth guarding directly on the pattern-matching primitive).
    compounds = ("a single-letter sign", "a two-letter code", "a block-letter sign")
    for text in compounds:
        for phrase in ("a letter", "handwritten letter", "love letter"):
            assert _plural_aware_keyword_pattern(phrase).search(text.lower()) is None, (
                f"{phrase!r} unexpectedly matched inside {text!r}"
            )


def test_genuine_letter_mention_still_matches():
    # _TEXT_PROP_KEYWORDS (the detection list) carries the bare "letter"
    # keyword — a separate list from the deleted reframe table's own
    # "a letter"/"handwritten letter"/"love letter" multi-word phrases
    # (which existed only to dodge a hyphenated-compound false positive at
    # the reframe-GROUP-selection layer, not at detection).
    beat = _beat(
        "watercolor illustration, she opens a letter from her sister",
        motif="other", visual_type="b-roll",
    )
    assert _matched_text_prop_keyword(beat) == "letter"
