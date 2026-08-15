import unittest
from unittest.mock import patch

from pydantic import ValidationError

from app.config import Settings
from app.agents.agent4_visuals import system_prompt
from app.agents.agent4_visuals.services import flux_generator, image_router
from scripts.local_quality import summarize_image_routing


ZERO_FACTS = {
    "subject_count": 0,
    "subjects_must_differ": False,
    "spatial_constraint": "none",
    "physical_action": "none",
    "render_risk": [],
}


class FactSchemaTest(unittest.TestCase):
    def test_storyboard_schema_requires_fact_vector_and_removed_old_tier(self):
        required = set(system_prompt._BEAT_SCHEMA["required"])
        self.assertTrue(set(ZERO_FACTS).issubset(required))
        self.assertNotIn("image_complexity_tier", system_prompt._BEAT_SCHEMA["properties"])
        self.assertGreaterEqual(tuple(map(int, system_prompt.PROMPT_VERSION.split("."))), (6, 2))

    def test_blueprint_schema_requires_explicit_hook_character_link(self):
        from app.agents.agent2_discovery import system_prompt as agent2_prompt
        self.assertIn("hook_character_name", agent2_prompt._STORY_BLUEPRINT_SCHEMA["required"])

    def test_threshold_and_floor_configuration_validation(self):
        cfg = Settings(_env_file=None)
        self.assertEqual((cfg.image_routing_default_threshold,
                          cfg.image_routing_high_threshold,
                          cfg.image_routing_cover_frame_floor), (2, 4, "default"))
        with self.assertRaises(ValidationError):
            Settings(_env_file=None, image_routing_default_threshold=4,
                     image_routing_high_threshold=4)
        with self.assertRaises(ValidationError):
            Settings(_env_file=None, image_routing_cover_frame_floor="pro")


class FailCheapLoggingTest(unittest.TestCase):
    def test_invalid_field_logs_once_per_content_and_field(self):
        image_router._WARNED_INVALID_FACTS.clear()
        with self.assertLogs(image_router.logger, level="WARNING") as logs:
            image_router.score_visual_complexity_facts({}, "same-content")
            image_router.score_visual_complexity_facts({}, "same-content")
        combined = "\n".join(logs.output)
        for field in ZERO_FACTS:
            self.assertEqual(combined.count(f"field={field} "), 1)


class RoutingAuditPersistenceTest(unittest.TestCase):
    def test_route_persists_score_facts_and_contributions_on_beat(self):
        beat = {
            "beat_order": 4, "media_strategy": "flux_generated", "media_url": "",
            "flux_prompt": "two people at opposite sides of a glass partition",
            "character_reference_images": [],
            **{**ZERO_FACTS, "subject_count": 2, "subjects_must_differ": True,
               "spatial_constraint": "precise"},
        }
        with (
            patch.object(flux_generator, "generate_beat_image", return_value="cache/c/x.jpg"),
            patch.object(flux_generator.settings, "image_routing_enabled", True),
            patch.object(flux_generator.settings, "image_model_high", "seedream_5_pro"),
        ):
            flux_generator.generate_beat_image_with_routing(beat, "c", {})
        self.assertEqual(beat["image_complexity_score"], 4)
        self.assertEqual(beat["image_complexity_tier"], "high")
        self.assertEqual(beat["image_complexity_facts"]["subject_count"], 2)
        self.assertEqual(beat["image_complexity_contributions"]["spatial_constraint"], 2)


class RoutingSummaryTest(unittest.TestCase):
    def test_summary_reports_histogram_and_field_contributions(self):
        records = [{
            "selected_model": "seedream_5_pro", "trigger": "none",
            "complexity_tier": "high", "complexity_score": 5,
            "complexity_contributions": {
                "subject_count": 1, "spatial_constraint": 2, "render_risk": 2,
            },
        }]
        summary = summarize_image_routing.summarize_records(records, "3mp")
        self.assertEqual(summary["by_complexity_tier"], {"high": 1})
        self.assertEqual(summary["score_histogram"]["5+"], 1)
        self.assertEqual(summary["field_contributions"]["render_risk"], 1)


if __name__ == "__main__":
    unittest.main()
