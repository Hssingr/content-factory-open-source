"""Phase 4 audit (roadmaps/llm_provider_switch_roadmap.md §7): every real
``input_schema`` passed to ``call_llm_structured``/
``call_llm_structured_with_usage`` anywhere in the codebase, checked against
OpenAI function-calling's accepted JSON Schema subset.

Finding (see code_report/llm_provider_switch_phase4_schema_audit.md for the
full write-up): all 17 real schemas use only basic, universally-supported
JSON Schema vocabulary (type/properties/required/items/enum/
additionalProperties/minimum/maximum/minItems/maxItems/minLength/
uniqueItems, plus a two-field nullable-type-union in
_CONCEPT_VALIDATION_SCHEMA). Zero use of composition/reference/pattern-
matching keywords anywhere. Because Phase 2 deliberately chose regular
function-calling over OpenAI's `strict: true` Structured Outputs mode
(roadmap §7 Phase 2's own rationale — `strict: true` requires every
property listed as required and `additionalProperties: false`, which would
have forced a schema rewrite), none of this needed to change.

This file is both the audit's proof-of-work and an ongoing regression
guard: a future schema addition that introduces a risky keyword fails here
before it ever reaches a live call. It cannot prove OpenAI's API actually
accepts or reliably follows these schemas — only a real call, which this
codebase is forbidden from making (CLAUDE.md §19.1), can prove that; that
verification is the operator's job on the next live run.
"""

from __future__ import annotations

import unittest

from app.services.openai_schema_lint import find_risky_keywords

from app.agents.agent1_setup import system_prompt as agent1_system_prompt
from app.agents.agent2_discovery import system_prompt as agent2_system_prompt
from app.agents.agent2_discovery.services import story_generator
from app.agents.agent4_visuals import system_prompt as agent4_system_prompt
from app.agents.agent4_visuals.subagents import storyboard
from app.agents.agent6_metadata import system_prompt as agent6_system_prompt

# Every real input_schema constant passed to call_llm_structured/
# call_llm_structured_with_usage anywhere in the codebase, as of this audit
# (roadmaps/llm_provider_switch_roadmap.md §7 Phase 4). If a new structured
# call is added, add its schema here too — this list IS the audit surface.
_ALL_REAL_SCHEMAS: dict[str, dict] = {
    "agent1_setup._PUBLISH_TIMING_SCHEMA": agent1_system_prompt._PUBLISH_TIMING_SCHEMA,
    "agent1_setup._CONCEPT_VALIDATION_SCHEMA": agent1_system_prompt._CONCEPT_VALIDATION_SCHEMA,
    "agent1_setup._RESEARCH_NARRATIVE_SCHEMA": agent1_system_prompt._RESEARCH_NARRATIVE_SCHEMA,
    "story_generator._STORY_PREMISE_SCHEMA": story_generator._STORY_PREMISE_SCHEMA,
    "story_generator._STORY_PREMISE_REVISION_SCHEMA": story_generator._STORY_PREMISE_REVISION_SCHEMA,
    "story_generator._STORY_EXPANSION_SCHEMA": story_generator._STORY_EXPANSION_SCHEMA,
    "agent2_system_prompt._STORY_BLUEPRINT_SCHEMA": agent2_system_prompt._STORY_BLUEPRINT_SCHEMA,
    "agent2_system_prompt._SECTION_GENERATION_SCHEMA": agent2_system_prompt._SECTION_GENERATION_SCHEMA,
    "agent2_system_prompt._NATIVE_ADAPTATION_SCHEMA": agent2_system_prompt._NATIVE_ADAPTATION_SCHEMA,
    "agent2_system_prompt._SINGLE_STORY_SCORING_SCHEMA": agent2_system_prompt._SINGLE_STORY_SCORING_SCHEMA,
    "agent2_system_prompt._SHORTS_PLAN_SCHEMA": agent2_system_prompt._SHORTS_PLAN_SCHEMA,
    "agent2_system_prompt._SHORT_EPISODE_SCHEMA": agent2_system_prompt._SHORT_EPISODE_SCHEMA,
    "agent2_system_prompt._SOLO_SHORT_SCHEMA": agent2_system_prompt._SOLO_SHORT_SCHEMA,
    "agent6_system_prompt._THUMBNAIL_PROMPT_SCHEMA": agent6_system_prompt._THUMBNAIL_PROMPT_SCHEMA,
    "agent6_system_prompt._PLATFORM_METADATA_SCHEMA": agent6_system_prompt._PLATFORM_METADATA_SCHEMA,
    "agent4_system_prompt._STORYBOARD_BATCH_SCHEMA": agent4_system_prompt._STORYBOARD_BATCH_SCHEMA,
    "storyboard._SHORT_REMAP_SCHEMA": storyboard._SHORT_REMAP_SCHEMA,
}


class EveryRealSchemaIsFreeOfRiskyKeywordsTest(unittest.TestCase):
    def test_no_schema_anywhere_uses_a_risky_keyword(self) -> None:
        for label, schema in _ALL_REAL_SCHEMAS.items():
            with self.subTest(schema=label):
                hits = find_risky_keywords(schema)
                self.assertEqual(hits, [], f"{label} uses risky keyword(s): {hits}")

    def test_every_schema_is_a_top_level_object_type(self) -> None:
        """OpenAI function-calling requires `parameters` to be a JSON Schema
        object at the root — a structural requirement, not a keyword-risk
        one, so it gets its own explicit check."""
        for label, schema in _ALL_REAL_SCHEMAS.items():
            with self.subTest(schema=label):
                self.assertEqual(schema.get("type"), "object", f"{label} is not type=object at its root")

    def test_seventeen_schemas_are_actually_covered(self) -> None:
        """Guards against this list silently going stale (a schema renamed/
        removed without updating _ALL_REAL_SCHEMAS above would otherwise
        just quietly audit fewer schemas than exist)."""
        self.assertEqual(len(_ALL_REAL_SCHEMAS), 17)


class StoryboardSchemaPriorityTest(unittest.TestCase):
    """roadmap §7 Phase 4: "agent4_visuals's storyboard schema is the single
    highest-stakes, highest-token-volume structured call in the pipeline —
    treat its OpenAI compatibility proof as the priority item in this
    phase, not an afterthought." Called out with its own dedicated test,
    on top of the generic sweep above, checking the nested per-beat schema
    explicitly too (the sweep only walks the outer schema — the walk is
    recursive, so nested risky keywords are already covered, but this test
    names the beat schema explicitly for a reader scanning test names)."""

    def test_storyboard_batch_schema_is_clean(self) -> None:
        self.assertEqual(
            find_risky_keywords(agent4_system_prompt._STORYBOARD_BATCH_SCHEMA), []
        )

    def test_beat_schema_is_clean(self) -> None:
        self.assertEqual(find_risky_keywords(agent4_system_prompt._BEAT_SCHEMA), [])

    def test_beat_schema_has_every_property_required(self) -> None:
        """Confirms a real finding from the audit, not just an absence: the
        per-beat schema already lists every property in `required` with
        `additionalProperties: False` — i.e. it already satisfies OpenAI's
        stricter `strict: true` Structured Outputs mode too, even though
        Phase 2 doesn't use that mode. Documents the finding as a runtime
        fact, not just prose in a report that can drift from the code."""
        schema = agent4_system_prompt._BEAT_SCHEMA
        self.assertEqual(set(schema["properties"].keys()), set(schema["required"]))
        self.assertFalse(schema["additionalProperties"])


class RiskyKeywordDetectorActuallyFiresTest(unittest.TestCase):
    """Per CLAUDE.md §19.4's discipline: a check that only ever stays silent
    is not proof it works. Deliberately construct schemas carrying each
    risky keyword and confirm the detector actually catches every one —
    the real audit tests above only prove today's schemas are clean, not
    that this detector would notice if one weren't."""

    def test_top_level_ref_is_caught(self) -> None:
        hits = find_risky_keywords({"type": "object", "$ref": "#/$defs/thing"})
        self.assertEqual(hits, ["$ref@<root>"])

    def test_nested_anyof_inside_properties_is_caught(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "value": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            },
        }
        hits = find_risky_keywords(schema)
        self.assertEqual(hits, ["anyOf@properties.value"])

    def test_pattern_properties_inside_an_array_item_is_caught(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "items_field": {
                    "type": "array",
                    "items": {"type": "object", "patternProperties": {"^x-": {"type": "string"}}},
                },
            },
        }
        hits = find_risky_keywords(schema)
        self.assertEqual(hits, ["patternProperties@properties.items_field.items"])

    def test_every_risky_keyword_is_individually_detected(self) -> None:
        from app.services.openai_schema_lint import RISKY_KEYWORDS
        for keyword in RISKY_KEYWORDS:
            with self.subTest(keyword=keyword):
                hits = find_risky_keywords({"type": "object", keyword: True})
                self.assertEqual(hits, [f"{keyword}@<root>"])

    def test_clean_schema_produces_no_hits(self) -> None:
        clean = {
            "type": "object",
            "properties": {
                "n": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string"}},
            },
            "required": ["n"],
            "additionalProperties": False,
        }
        self.assertEqual(find_risky_keywords(clean), [])


if __name__ == "__main__":
    unittest.main()
