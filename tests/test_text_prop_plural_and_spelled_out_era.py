"""Live-canary fix, content 3ff882b4-6852-4e7e-a854-c638402b8273 (real run):

A beat whose original, on-topic prompt read "...a stack of freshly printed
nineteen forties newspapers sliding off a printing press conveyor..." was
silently reframed into a completely unrelated "wax seal on parchment" scene
(confirmed by inspecting the actual generated image) because:

  1. The reframe-table lookup used a strict `\\bnewspaper\\b` match, which does
     not match the plural "newspapers" — so the correct, on-topic "newspaper"
     reframe group was never selected, and the lookup fell through to a
     generic `motif == "document"` fallback with zero connection to the real
     scene.
  2. Even when a reframe group IS correctly selected, the era-preservation
     regex only recognized digit-year eras ("1940s"), never this codebase's
     own "nineteen forties" spelled-out convention — so the reframed prompt
     lost its period setting entirely.

Both are fixed in `flux_generator.py`: keyword matching now tolerates a
trailing "s"/"es" plural, and `_ERA_DESCRIPTOR_RE` recognizes spelled-out
decades.
"""

from app.agents.agent4_visuals.services.flux_generator import (
    _ERA_DESCRIPTOR_RE,
    _is_primary_subject_text_prop,
    _matched_text_prop_keyword,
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


def test_plural_newspapers_still_resolves_to_the_newspaper_reframe_not_document_fallback():
    beat = _beat(_ORIGINAL_PROMPT)
    assert is_text_prop_beat(beat)
    assert _matched_text_prop_keyword(beat) is not None
    assert _is_primary_subject_text_prop(beat)

    out = derive_text_prop_prompt(beat)

    # Must land on the content-specific "newspaper" reframe group, not the
    # generic "document"/wax-seal fallback that previously fired because the
    # plural form failed to match.
    assert "newsprint" in out or "newspaper" in out.lower()
    assert "wax seal" not in out
    # The literal source noun itself must not survive (that's the whole
    # point of the reframe — no readable-text object left in frame).
    assert "newspapers" not in out.lower()


def test_plural_form_preserves_spelled_out_era_in_reframed_prompt():
    beat = _beat(_ORIGINAL_PROMPT)
    out = derive_text_prop_prompt(beat)
    assert "nineteen forties" in out.lower()


def test_plural_form_preserves_environment_in_reframed_prompt():
    beat = _beat(_ORIGINAL_PROMPT)
    out = derive_text_prop_prompt(beat)
    assert "industrial interior" in out


def test_era_descriptor_regex_matches_spelled_out_decades():
    assert _ERA_DESCRIPTOR_RE.findall("nineteen forties Harlem street") == ["nineteen forties"]
    assert _ERA_DESCRIPTOR_RE.findall("It's Harlem, nineteen forty-seven.") == ["nineteen forty-seven"]
    assert _ERA_DESCRIPTOR_RE.findall("nineteen twenties speakeasy") == ["nineteen twenties"]
    # Still matches the pre-existing digit-year and named-period forms.
    assert _ERA_DESCRIPTOR_RE.findall("the 1940s look") == ["1940s"]
    assert _ERA_DESCRIPTOR_RE.findall("a medieval castle") == ["medieval"]
    # Never a false positive on an ordinary sentence with no era marker.
    assert _ERA_DESCRIPTOR_RE.findall("documentary photograph, no era mentioned") == []


def test_singular_newspaper_still_works_unchanged_regression():
    # Same phrasing/shape as the pre-existing
    # test_text_object_classes_are_reframed_with_one_consolidated_clause —
    # proves the plural-matching change is additive and doesn't disturb the
    # already-working singular case.
    beat = _beat(
        "cinematic cartoon illustration, bold clean outlines, "
        "Straight-on view of a newspaper headline",
        motif="document", visual_type="document", environment="other",
    )
    out = derive_text_prop_prompt(beat)
    assert "newsprint texture" in out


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
