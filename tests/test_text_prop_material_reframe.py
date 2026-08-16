"""Fix batch item 1 (code_report/prompt_mutation_pipeline_audit.md Tier 1):
the destructive full-reframe path is deleted. `derive_text_prop_prompt()`
now only APPENDS a no-legible-text clause to the beat's own original
prompt — it never discards or rebuilds the scene.

Historical context: the deleted path fired unconditionally on any beat
tagged motif=="document", regardless of whether the prompt's own text
requested any legible text at all. A real corpus audit found beats whose
original prompt explicitly said "plain unmarked payroll envelopes...
blank timecards" (zero text-rendering risk) still got discarded and
replaced with a generic, story-blind template. A corpus-wide search
additionally found zero of 2482 persisted beats where the story genuinely
needs legible on-screen text.
"""

import pytest

from app.agents.agent4_visuals.services.flux_generator import (
    _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE,
    _strip_meta_rule_fragments,
    derive_text_prop_prompt,
)


@pytest.mark.parametrize(
    "subject",
    ["signed document", "price board", "street sign", "phone screen",
     "newspaper headline", "map caption", "checklist", "book cover",
     "storefront signage", "banknote"],
)
def test_original_prompt_survives_verbatim_for_every_keyword(subject):
    original = f"cinematic cartoon illustration, bold clean outlines, Straight-on view of a {subject}"
    result = derive_text_prop_prompt({
        "flux_prompt": original,
        "visual_intent": subject,
        "motif": "document",
    })
    assert original in result
    assert result.startswith(original)


def test_primary_subject_gets_the_positive_no_legible_text_clause():
    result = derive_text_prop_prompt({
        "flux_prompt": "cinematic cartoon illustration, an open ledger on a wooden desk",
        "visual_intent": "an open ledger",
        "motif": "document",
    })
    assert _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE in result
    # The original subject noun is NOT erased — this is the whole point of
    # the fix (the old table-driven reframe used to remove it entirely).
    assert "ledger" in result.lower()


def test_peripheral_mention_gets_the_deemphasis_clause_not_the_primary_one():
    result = derive_text_prop_prompt({
        "flux_prompt": (
            "cinematic cartoon illustration of a busy market street, vendors "
            "calling out, a folded newspaper tucked under a passerby's arm"
        ),
        "visual_intent": "",
        "motif": "other",
        "visual_type": "b-roll",
    })
    assert "newspaper out of focus and unreadable in the background" in result
    assert _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE not in result


def test_motif_document_alone_with_no_prompt_text_match_is_now_peripheral():
    # The exact real defect this fix closes: a beat tagged motif="document"
    # whose own prompt text has zero text-rendering risk. Before the fix,
    # the motif tag alone forced this into the destructive full-reframe
    # path. Now it isn't even classified primary-subject — no keyword
    # matches the prompt/visual_intent text at all — so it falls through
    # to the generic "text" de-emphasis label.
    beat = {
        "flux_prompt": (
            "A stack of plain unmarked payroll envelopes bound with a rubber "
            "band sitting on a metal desk, blank timecards fanned beside them"
        ),
        "visual_intent": "unsigned payroll envelopes waiting on a desk",
        "motif": "document",
    }
    result = derive_text_prop_prompt(beat)
    assert "unmarked payroll envelopes" in result
    assert "blank timecards" in result
    assert _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE not in result


def test_motif_document_with_real_keyword_in_prompt_text_is_still_primary():
    # A beat tagged motif="document" whose prompt ALSO genuinely names a
    # text-prop keyword ("report") must still be treated as primary-subject
    # — the narrowing only removes the motif-tag-alone false positive, it
    # does not disable the check when there's a real match.
    beat = {
        "flux_prompt": "cinematic cartoon illustration of a cluttered desk, a single report visible at the edge",
        "visual_intent": "",
        "motif": "document",
    }
    result = derive_text_prop_prompt(beat)
    assert _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE in result
    assert "report" in result.lower()


def test_rule_vocabulary_is_stripped_from_the_original_before_appending():
    # The append-only paths keep the original prompt verbatim, which would
    # otherwise let instructional vocabulary Claude sometimes leaks
    # ("title card", "no readable text") survive into the final prompt —
    # the old destructive path only avoided this by accident (it discarded
    # the whole original prompt). _strip_meta_rule_fragments() closes this.
    result = derive_text_prop_prompt({
        "beat_order": 4,
        "flux_prompt": "watercolor illustration, muted palette, a document, title card, no readable text",
        "visual_intent": "Make a title card with legible words; prompt rule says no readable text",
        "motif": "document",
    })
    lowered = result.lower()
    # "legible words" is deliberately excluded from this forbidden set: it
    # is now part of _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE's own, always-
    # appended wording ("...no legible words") — a legitimate descriptive
    # clause, not leaked instructional vocabulary. The other four fragments
    # can only appear here if they leaked from the STRIPPED original.
    for forbidden in ("title card", "title-card", "no readable text", "prompt rule"):
        assert forbidden not in lowered
    assert result.startswith("watercolor illustration, muted palette, a document")
    assert result.endswith(_PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE)


def test_strip_meta_rule_fragments_unit():
    assert _strip_meta_rule_fragments(
        "a document, title card, no readable text, on a desk"
    ) == "a document, on a desk"
    assert _strip_meta_rule_fragments("a plain photo of a cat") == "a plain photo of a cat"
    assert _strip_meta_rule_fragments("") == ""


def test_empty_original_prompt_falls_back_to_bare_clause():
    primary = derive_text_prop_prompt({"flux_prompt": "", "visual_intent": "a case file on a desk", "motif": "document"})
    assert primary == _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE

    # No keyword anywhere (flux_prompt/visual_intent/motif all empty) — the
    # de-emphasis clause falls back to the generic "text" label rather than
    # naming a specific (nonexistent) match.
    peripheral = derive_text_prop_prompt({"flux_prompt": "", "visual_intent": "", "motif": ""})
    assert peripheral == "text out of focus and unreadable in the background"


def test_output_never_contains_the_generic_object_placeholder():
    from app.agents.agent4_visuals.services.flux_generator import _TEXT_PROP_KEYWORDS

    for keyword in _TEXT_PROP_KEYWORDS:
        primary = derive_text_prop_prompt({
            "flux_prompt": f"cinematic cartoon illustration of a {keyword} close up, detail shot",
            "visual_intent": "", "motif": "document",
        })
        peripheral = derive_text_prop_prompt({
            "flux_prompt": (
                f"cinematic cartoon illustration of a wide establishing shot of a room, "
                f"with a {keyword} barely visible far in the background"
            ),
            "visual_intent": "", "motif": "other", "visual_type": "b-roll",
        })
        assert "the object" not in primary
        assert "the object" not in peripheral
