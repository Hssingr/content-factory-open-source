"""Runtime proof for Python-owned verbatim recurring-character descriptors."""

from unittest.mock import patch

from app.agents.agent2_discovery import system_prompt as agent2_prompt
from app.agents.agent4_visuals.services import flux_generator
from app.agents.agent4_visuals.services.visual_orchestrator import (
    _inject_character_descriptors,
)
from app.agents.agent4_visuals.subagents.storyboard_validator import (
    repair_duplicate_flux_prompts,
)


MARA = {
    "name": "Mara Voss",
    "apparent_age_band": "mid-30s",
    "build": "lean athletic build",
    "hair_color": "black",
    "hair_length": "chin-length",
    "hair_style": "side-parted waves",
    "facial_hair": "none",
    "distinguishing_facial_features": "a narrow face and a scar through the left eyebrow",
    "clothing_garment": "wool field coat",
    "clothing_colors": "forest green and charcoal",
    "signature_accessory": "a brass compass on a brown leather cord",
}
BLUEPRINT = {"character_descriptors": [MARA]}
CANONICAL = flux_generator.canonical_character_descriptor(MARA)


def _person(order: int, action: str) -> dict:
    return {
        "beat_order": order,
        "visual_category": "person",
        "visual_intent": f"Mara Voss, young woman with cropped hair, {action}",
        "flux_prompt": (
            "cinematic cartoon illustration, bold clean outlines, Mara Voss, "
            f"young woman with cropped blond hair and a red dress, {action}"
        ),
        "environment": "other",
    }


def test_schema_requires_the_complete_fixed_feature_set():
    # signature_accessory is deliberately excluded (214377ac audit finding 2)
    # — it is the one optional field; an empty string is a valid answer.
    item = agent2_prompt._STORY_BLUEPRINT_SCHEMA["properties"]["character_descriptors"]["items"]
    assert set(item["required"]) == {
        "name", "apparent_age_band", "build", "hair_color", "hair_length", "hair_style",
        "facial_hair", "distinguishing_facial_features", "clothing_garment",
        "clothing_colors",
    }
    assert "minLength" not in item["properties"]["signature_accessory"]


def test_multiple_person_beats_receive_byte_identical_canonical_substrings():
    beats = _inject_character_descriptors(
        [_person(0, "opens the archive door"), _person(1, "runs across the courtyard")],
        BLUEPRINT,
    )
    assert all(beat["flux_prompt"].count(CANONICAL) == 1 for beat in beats)
    assert all(beat["flux_prompt"].startswith("cinematic cartoon illustration, bold clean outlines,") for beat in beats)
    assert all("cropped blond hair" not in beat["flux_prompt"] for beat in beats)
    assert beats[0][flux_generator.CANONICAL_CHARACTER_DESCRIPTOR_KEY][0].encode() == \
           beats[1][flux_generator.CANONICAL_CHARACTER_DESCRIPTOR_KEY][0].encode()


def test_event_derived_accessory_never_reaches_an_unrelated_beats_prompt():
    # End-to-end proof of the 214377ac audit finding 2 fix: a character
    # whose signature_accessory was lifted from the hook's one-time prop
    # must never inject that prop into an UNRELATED beat's flux_prompt.
    blueprint = {
        "hook": "A man carries a sink through a lobby.",
        "major_turns": ["He is later forced into court over an unrelated dispute."],
        "character_descriptors": [{**MARA, "name": "Elon Musk", "signature_accessory": "white porcelain sink"}],
    }
    unrelated_beat = {
        "beat_order": 5,
        "visual_category": "person",
        "visual_intent": "Elon Musk sits in a boardroom during a tense meeting",
        "flux_prompt": "cinematic cartoon illustration, Elon Musk sits in a boardroom",
        "environment": "other",
    }
    result = _inject_character_descriptors([unrelated_beat], blueprint)[0]
    assert "sink" not in result["flux_prompt"].lower()
    assert "signature accessory" not in result["flux_prompt"].lower()
    # The rest of the canonical descriptor is still injected — only the
    # event-derived accessory clause is dropped, not the whole descriptor.
    assert "apparent age: mid-30s" in result["flux_prompt"]


def test_verified_real_person_provenance_reaches_matching_identity_beats():
    blueprint = {
        "character_descriptors": [{
            **MARA,
            "reference_image": "cache/cid/mara.jpg",
            "reference_verified_real_person": True,
        }],
    }
    matching, unrelated = _inject_character_descriptors(
        [_person(0, "opens the archive door"), {
            **_person(1, "waits outside"),
            "visual_intent": "An unknown visitor waits outside",
            "flux_prompt": "cinematic cartoon illustration, an unknown visitor waits outside",
        }],
        blueprint,
    )
    assert matching["character_reference_images"] == ["cache/cid/mara.jpg"]
    assert matching["reference_verified_real_person"] is True
    assert "reference_verified_real_person" not in unrelated


def test_unique_surname_resolves_to_canonical_character_reference():
    blueprint = {"character_descriptors": [{**MARA, "reference_image": "cache/cid/mara.jpg"}]}
    surname_beat = _person(2, "opens a door")
    surname_beat["visual_intent"] = "Voss opens the archive door"
    surname_beat["flux_prompt"] = "cinematic cartoon illustration, Voss opening an archive door"
    result = _inject_character_descriptors([surname_beat], blueprint)[0]
    assert result["matched_character_names"] == ["Mara Voss"]
    assert result["character_reference_images"] == ["cache/cid/mara.jpg"]


def test_explicit_hook_character_grounds_anonymous_opening_in_identity():
    blueprint = {
        "hook_character_name": "Mara Voss",
        "character_descriptors": [{**MARA, "reference_image": "cache/cid/mara.jpg"}],
    }
    hook = {
        **_person(0, "carries a brass case through the lobby"),
        "visual_category": "object",
        "visual_intent": "A woman carries a brass case through the lobby",
        "flux_prompt": "cinematic cartoon illustration, hands carrying a brass case through a lobby",
    }
    result = _inject_character_descriptors([hook], blueprint)[0]
    assert result["visual_category"] == "person"
    assert result["matched_character_names"] == ["Mara Voss"]
    assert result["character_reference_images"] == ["cache/cid/mara.jpg"]
    assert CANONICAL in result["flux_prompt"]


def test_legacy_hook_uses_unique_character_prop_to_resolve_anonymous_subject():
    blueprint = {
        "hook": "A woman carries a brass compass through the station",
        "character_descriptors": [{**MARA, "reference_image": "cache/cid/mara.jpg"}],
    }
    hook = {
        **_person(0, "carries a brass compass through the station"),
        "visual_category": "object",
        "visual_intent": "A woman carries a brass compass through the station",
        "flux_prompt": "cinematic cartoon illustration, hands carrying a brass compass",
    }
    result = _inject_character_descriptors([hook], blueprint)[0]
    assert result["matched_character_names"] == ["Mara Voss"]
    assert result["character_reference_images"] == ["cache/cid/mara.jpg"]


def test_descriptor_survives_sanitizer_defect_rewrite_and_duplicate_repair():
    beat = _person(2, "sorts a case file")
    beat["motif"] = "document"
    beat = _inject_character_descriptors([beat], BLUEPRINT)[0]

    sanitized = flux_generator.derive_text_prop_prompt(beat)
    assert CANONICAL in sanitized

    rewritten = flux_generator._build_defect_rewrite_prompt(beat, 2)
    assert CANONICAL in rewritten
    assert rewritten.startswith("cinematic cartoon illustration, bold clean outlines,")

    beat["flux_prompt"] = sanitized
    repaired, repairs = repair_duplicate_flux_prompts(
        [beat],
        issues=[{"check": "flux_prompt_exact_duplicate", "beat_order": 2}],
    )
    assert repairs
    assert repaired[0]["flux_prompt"].count(CANONICAL) == 1


def test_canonical_descriptor_degrades_gracefully_with_empty_accessory():
    # 214377ac audit finding 2: signature_accessory is now optional — an
    # empty accessory must produce a descriptor line missing that ONE
    # clause, never disqualify the whole descriptor (which would silently
    # disable identity locking for the character entirely).
    no_accessory = {**MARA, "signature_accessory": ""}
    line = flux_generator.canonical_character_descriptor(no_accessory)
    assert line  # descriptor still produced
    assert "signature accessory" not in line
    assert line.startswith("Mara Voss — apparent age: mid-30s;")
    assert line.endswith("wool field coat in forest green and charcoal")

    with_accessory = flux_generator.canonical_character_descriptor(MARA)
    assert "signature accessory: a brass compass on a brown leather cord" in with_accessory
    # Every other field is still required — a missing non-accessory field
    # still disqualifies the whole descriptor line.
    missing_hair_color = {**MARA, "hair_color": ""}
    assert flux_generator.canonical_character_descriptor(missing_hair_color) == ""


def test_no_recurring_character_injects_nothing():
    original = _person(0, "opens the archive door")
    before = dict(original)
    result = _inject_character_descriptors([original], {"character_descriptors": []})
    assert result[0] == before
    assert flux_generator.CANONICAL_CHARACTER_DESCRIPTOR_KEY not in result[0]


def test_hook_character_match_failed_logged_when_name_matches_no_descriptor(caplog):
    blueprint = {
        "hook_character_name": "Nonexistent Person",
        "character_descriptors": [{**MARA, "reference_image": "cache/cid/mara.jpg"}],
    }
    hook = {
        "beat_order": 0,
        "visual_category": "object",
        "visual_intent": "a stranger stands in a doorway",
        "flux_prompt": "cinematic cartoon illustration, a stranger stands in a doorway",
        "environment": "other",
    }
    with caplog.at_level("WARNING", logger="app.agents.agent4_visuals.services.visual_orchestrator"):
        result = _inject_character_descriptors([hook], blueprint, content_id="cid-123")

    assert result[0].get("matched_character_names") is None
    assert "HOOK_CHARACTER_MATCH_FAILED" in caplog.text
    assert "reason=no_descriptor_text_match" in caplog.text
    assert "cid-123" in caplog.text


def test_hook_character_match_failed_logged_when_hook_beat_has_no_character_at_all(caplog):
    blueprint = {"character_descriptors": [{**MARA, "reference_image": "cache/cid/mara.jpg"}]}
    hook = {
        "beat_order": 0,
        "visual_category": "object",
        "visual_intent": "a sink is carried through a lobby",
        "flux_prompt": "cinematic cartoon illustration, a sink carried through a lobby",
        "environment": "other",
    }
    with caplog.at_level("WARNING", logger="app.agents.agent4_visuals.services.visual_orchestrator"):
        result = _inject_character_descriptors([hook], blueprint, content_id="cid-456")

    assert result[0]["visual_category"] == "object"
    assert "HOOK_CHARACTER_MATCH_FAILED" in caplog.text
    assert "reason=hook_beat_no_character_identified" in caplog.text
    assert "cid-456" in caplog.text


def test_hook_character_match_failed_not_logged_when_resolution_succeeds(caplog):
    blueprint = {
        "hook_character_name": "Mara Voss",
        "character_descriptors": [{**MARA, "reference_image": "cache/cid/mara.jpg"}],
    }
    hook = {
        **_person(0, "carries a brass case through the lobby"),
        "visual_category": "object",
        "visual_intent": "A woman carries a brass case through the lobby",
        "flux_prompt": "cinematic cartoon illustration, hands carrying a brass case through a lobby",
    }
    with caplog.at_level("WARNING", logger="app.agents.agent4_visuals.services.visual_orchestrator"):
        _inject_character_descriptors([hook], blueprint, content_id="cid-789")

    assert "HOOK_CHARACTER_MATCH_FAILED" not in caplog.text


def test_coverage_gap_logged_for_a_recurring_name_with_no_descriptor(caplog):
    beats = [
        {
            "beat_order": 1,
            "visual_category": "person",
            "visual_intent": "Yaccarino stands beside the entrance",
            "flux_prompt": "cinematic cartoon illustration, an executive by the entrance",
            "environment": "other",
        },
        {
            "beat_order": 2,
            "visual_category": "person",
            "visual_intent": "Yaccarino addresses the staff",
            "flux_prompt": "cinematic cartoon illustration, an executive addressing staff",
            "environment": "other",
        },
    ]
    with caplog.at_level("WARNING", logger="app.agents.agent4_visuals.services.visual_orchestrator"):
        _inject_character_descriptors(beats, BLUEPRINT, content_id="cid-abc")

    assert "CHARACTER_DESCRIPTOR_COVERAGE_GAP" in caplog.text
    assert "name=Yaccarino" in caplog.text
    assert "occurrences=2" in caplog.text
    assert "cid-abc" in caplog.text


def test_coverage_gap_not_logged_for_a_name_already_covered_by_a_descriptor(caplog):
    blueprint = {"character_descriptors": [{**MARA, "reference_image": "cache/cid/mara.jpg"}]}
    beats = [
        _person(0, "opens the archive door"),
        {
            **_person(1, "opens a door"),
            "visual_intent": "Voss opens the archive door",
            "flux_prompt": "cinematic cartoon illustration, Voss opening an archive door",
        },
    ]
    with caplog.at_level("WARNING", logger="app.agents.agent4_visuals.services.visual_orchestrator"):
        _inject_character_descriptors(beats, blueprint, content_id="cid-def")

    assert "CHARACTER_DESCRIPTOR_COVERAGE_GAP" not in caplog.text


def test_every_person_beat_generates_its_own_image_after_anchor_retirement():
    beats = _inject_character_descriptors(
        [_person(0, "opens a door"), _person(1, "crosses a room"), _person(2, "raises a lamp")],
        BLUEPRINT,
    )
    calls = []

    def generate(beat, *_args, **_kwargs):
        calls.append(beat["beat_order"])
        return f"cache/cid/{beat['beat_order']}.jpg"

    with (
        patch.object(flux_generator, "generate_beat_image_with_routing", side_effect=generate),
        patch.object(flux_generator, "_dedupe_generated_image_once", side_effect=lambda _b, path, *_a, **_k: path),
        patch.object(flux_generator, "_ensure_beat_image_healthy", side_effect=lambda _b, path, *_a, **_k: path),
        patch.object(flux_generator, "fill_failed_beats_from_neighbors", return_value=0),
        patch.object(flux_generator.time, "sleep"),
    ):
        generated = flux_generator.generate_all_beat_images(beats, "cid", width=1080, height=1920)

    assert calls == [0, 1, 2]
    assert len({beat["media_url"] for beat in generated}) == 3


def test_character_descriptor_injection_logs_before_and_after_prompt(caplog):
    # Fix batch item 5 (code_report/prompt_mutation_pipeline_audit.md Tier
    # 2b): _strip_character_paraphrase() had no before/after record
    # anywhere, making suspected over-deletion unmeasurable. This log line
    # closes that gap, matching TEXT_PROP_PROMPT_SANITIZED's shape.
    import logging

    beat = _person(0, "opens a door")
    original_prompt = beat["flux_prompt"]

    with caplog.at_level(logging.INFO, logger="app.agents.agent4_visuals.services.visual_orchestrator"):
        result = _inject_character_descriptors([beat], BLUEPRINT)[0]

    matching = [r for r in caplog.records if "CHARACTER_DESCRIPTOR_INJECTED" in r.message]
    assert len(matching) == 1
    logged = matching[0].message
    assert "beat=0" in logged
    # The original (pre-strip) prompt still names the wrong hair/dress
    # Claude wrote — recoverable from the log even though it's gone from
    # the final, persisted flux_prompt.
    assert "cropped blond hair and a red dress" in logged
    assert original_prompt[:50] in logged
    # The final prompt is the canonical descriptor, not Claude's paraphrase.
    assert CANONICAL in logged
    assert result["flux_prompt"] in logged
