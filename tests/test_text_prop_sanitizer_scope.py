"""Runtime proof for Task 2a (code_report/TODO, 2026-08-05): the text-prop
handler only chooses the PRIMARY-subject clause when the text-bearing
object is the prompt's own primary subject — not merely present somewhere
in the scene — and never emits a generic "the object" placeholder.

Updated for fix batch item 1 (code_report/prompt_mutation_pipeline_audit.md
Tier 1): the destructive full-reframe rewrite is gone. Both the primary and
peripheral paths now keep the beat's own original prompt intact and only
append one clause — see test_text_prop_material_reframe.py for the fuller
append-only contract coverage. This file focuses on the primary/peripheral
SCOPING decision itself (`_is_primary_subject_text_prop()`), including the
narrowed motif=="document" short-circuit.
"""

from app.agents.agent4_visuals.services.flux_generator import (
    _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE,
    _is_primary_subject_text_prop,
    derive_text_prop_prompt,
    is_text_prop_beat,
)


def _beat(flux_prompt: str, **extra) -> dict:
    return {
        "beat_order": 0,
        "flux_prompt": flux_prompt,
        "visual_intent": extra.pop("visual_intent", ""),
        "motif": extra.pop("motif", "other"),
        "visual_type": extra.pop("visual_type", "b-roll"),
        "environment": extra.pop("environment", "other"),
        **extra,
    }


def test_peripheral_newspaper_mention_survives_intact_with_deemphasis():
    beat = _beat(
        "cinematic cartoon illustration of a busy morning market street, "
        "vendors calling out, a folded newspaper tucked under a passerby's "
        "arm, warm sunlight",
        environment="urban_street",
    )
    assert is_text_prop_beat(beat)
    assert not _is_primary_subject_text_prop(beat)

    out = derive_text_prop_prompt(beat)
    # The original scene survives — it is not replaced with anything.
    assert "busy morning market street" in out
    assert "vendors calling out" in out
    # The text-bearing element is de-emphasized, not removed.
    assert "newspaper out of focus and unreadable" in out
    assert "the object" not in out
    assert _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE not in out


def test_ledger_as_window_primary_subject_keeps_original_and_appends_clause():
    beat = _beat(
        "cinematic cartoon illustration of an open ledger on a wooden desk, "
        "ink-stained pages, warm afternoon light",
        environment="indoor_office",
    )
    assert is_text_prop_beat(beat)
    # motif/visual_type are "other"/"b-roll" here — primary-subject status
    # comes from the window-text rule (ledger sits within the first 8 words
    # of the body), not the motif short-circuit.
    assert _is_primary_subject_text_prop(beat)

    out = derive_text_prop_prompt(beat)
    # The subject itself is no longer erased — this is the core behavior
    # change: the original prompt is preserved verbatim.
    assert "ledger" in out.lower()
    assert out.startswith("cinematic cartoon illustration of an open ledger")
    assert _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE in out
    assert "the object" not in out


def test_document_visual_type_with_matching_prompt_text_is_primary():
    beat = _beat(
        "cinematic cartoon illustration of a cluttered desk scene, "
        "papers scattered everywhere, a single report visible at the edge of frame",
        visual_type="document",
        environment="indoor_office",
    )
    # visual_type=="document" alone is no longer sufficient — it also needs
    # a real keyword match in the prompt/visual_intent TEXT. This beat's own
    # text says "report" (a real _TEXT_PROP_KEYWORDS entry), so it still
    # qualifies as primary.
    assert _is_primary_subject_text_prop(beat)
    out = derive_text_prop_prompt(beat)
    assert "report" in out.lower()
    assert _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE in out
    assert "the object" not in out


def test_document_motif_alone_with_no_textual_match_is_no_longer_primary():
    # The exact real defect the narrowing fixes: motif=="document" tagged by
    # Claude, but the beat's own prompt text names nothing text-bearing at
    # all (a person carrying an unlabeled crate, say). Before the fix, the
    # motif tag alone was sufficient to force the destructive path.
    beat = _beat(
        "cinematic cartoon illustration of a warehouse worker carrying a "
        "plain wooden crate across a loading dock, morning light",
        motif="document",
        environment="industrial",
    )
    assert not _is_primary_subject_text_prop(beat)
    out = derive_text_prop_prompt(beat)
    assert "wooden crate" in out
    assert _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE not in out


def test_no_output_ever_contains_the_object_placeholder_across_all_keywords():
    from app.agents.agent4_visuals.services.flux_generator import _TEXT_PROP_KEYWORDS

    for keyword in _TEXT_PROP_KEYWORDS:
        primary = _beat(f"cinematic cartoon illustration of a {keyword} close up, detail shot")
        peripheral = _beat(
            f"cinematic cartoon illustration of a wide establishing shot of a room, "
            f"with a {keyword} barely visible far in the background"
        )
        assert "the object" not in derive_text_prop_prompt(primary)
        assert "the object" not in derive_text_prop_prompt(peripheral)
