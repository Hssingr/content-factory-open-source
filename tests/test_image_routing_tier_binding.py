import unittest
from unittest.mock import patch

from pydantic import ValidationError

from app.config import Settings
from app.agents.agent4_visuals.services import image_router
from app.agents.agent4_visuals.services import flux_generator
from app.services import flux_client


def beat(**values):
    result = {"beat_order": 3, "media_strategy": "flux_generated", "media_url": "", "visual_category": "object", "beat_intensity": "medium", "script_text": "ordinary"}
    result.update(values)
    return result


class TierBindingTest(unittest.TestCase):
    def test_aliases_resolve_without_renaming_internal_keys(self):
        self.assertEqual(image_router.resolve_tier_binding("flux_schnell"), "schnell")
        self.assertEqual(image_router.resolve_tier_binding("flux_dev"), "dev")
        self.assertEqual(image_router.resolve_tier_binding("seedream_4_5"), "seedream_4_5")

    def test_ladder_and_unbound_fallthrough(self):
        high = image_router.select_route(
            beat(beat_order=0, subject_count=2, subjects_must_differ=True,
                 spatial_constraint="precise", physical_action="none", render_risk=[]),
            "c", routing_enabled=True, high_binding="seedream_4_5",
        )
        self.assertEqual(high.model_key, "seedream_4_5")
        default = image_router.select_route(beat(beat_order=0), "c", routing_enabled=True)
        self.assertEqual(default.model_key, "dev")
        cheap = image_router.select_route(beat(), "c", routing_enabled=True)
        self.assertEqual(cheap.model_key, "schnell")

    def test_identity_precedes_high_when_reference_metadata_exists(self):
        original = flux_client.MODEL_CAPABILITIES["seedream_4_5"]["supports_reference"]
        flux_client.MODEL_CAPABILITIES["seedream_4_5"]["supports_reference"] = True
        try:
            route = image_router.select_route(
                beat(beat_order=0, character_reference_images=["https://example/ref.jpg"]), "c",
                routing_enabled=True, high_binding="flux_dev", identity_binding="seedream_4_5",
            )
            self.assertEqual(route.model_key, "seedream_4_5")
        finally:
            flux_client.MODEL_CAPABILITIES["seedream_4_5"]["supports_reference"] = original

    def test_default_configuration_uses_current_tier_bindings(self):
        cfg = Settings(_env_file=None)
        bindings = (
            cfg.image_model_cheap, cfg.image_model_default,
            cfg.image_model_high, cfg.image_model_identity,
            cfg.image_model_identity_fallback,
        )
        self.assertEqual(bindings, (
            "flux_2_flash", "gpt_image_2_medium",
            "seedream_5_pro", "seedream_5_pro_edit", "nano_banana_2_edit",
        ))

    def test_invalid_and_incapable_bindings_fail_configuration(self):
        with self.assertRaises(ValidationError):
            Settings(_env_file=None, image_model_default="not_a_model")
        with self.assertRaises(ValidationError):
            Settings(_env_file=None, image_model_identity="flux_dev")
        with self.assertRaises(ValidationError):
            Settings(_env_file=None, image_model_identity_fallback="flux_dev")
        Settings(_env_file=None, image_model_high="", image_model_identity="")

    def test_kill_switch_forces_configured_cheap(self):
        route = image_router.select_route(beat(beat_order=0), "c", routing_enabled=False, cheap_binding="seedream_4_5", high_binding="flux_dev")
        self.assertEqual(route.model_key, "seedream_4_5")


class SeedreamClientTest(unittest.TestCase):
    def test_registry_metadata(self):
        caps = flux_client.MODEL_CAPABILITIES["seedream_4_5"]
        self.assertEqual(caps["endpoint"], "fal-ai/bytedance/seedream/v4.5/text-to-image")
        self.assertEqual(caps["flat_price_usd"], 0.040)

    def test_seedream_payload_presets_and_supported_keys_only(self):
        expected = {(1920, 1080): "landscape_16_9", (1080, 1920): "portrait_16_9", (1024, 1024): "square_hd"}
        for dimensions, preset in expected.items():
            payload = flux_client.build_fal_payload("seedream_4_5", "p", width=dimensions[0], height=dimensions[1], seed=7)
            self.assertEqual(payload, {"prompt": "p", "num_images": 1, "image_size": preset, "seed": 7, "enable_safety_checker": True})

    def test_existing_flux_payloads_are_unchanged(self):
        schnell = flux_client.build_fal_payload("schnell", "p", seed=7)
        self.assertEqual(schnell, {"prompt": "p", "num_images": 1, "output_format": "jpeg", "image_size": {"width": 1920, "height": 1080}, "num_inference_steps": 8, "seed": 7, "enable_safety_checker": True})
        dev = flux_client.build_fal_payload("dev", "p")
        self.assertEqual(dev["guidance_scale"], 3.5)
        self.assertEqual(dev["num_inference_steps"], 28)

    def test_flux_and_seedream_cache_material_never_collide(self):
        flux = flux_client.build_cache_key_material("dev", "same")
        seedream = flux_client.build_cache_key_material("seedream_4_5", "same")
        self.assertNotEqual(flux, seedream)
        self.assertIn("model=seedream_4_5", seedream)

    def test_new_model_registry_and_payload_adapters(self):
        expected_endpoints = {
            "flux_2_flash": "fal-ai/flux-2/flash",
            "seedream_5_lite": "bytedance/seedream/v5/lite/text-to-image",
            "gpt_image_2_medium": "fal-ai/gpt-image-2",
            "seedream_5_pro": "bytedance/seedream/v5/pro/text-to-image",
            "seedream_5_pro_edit": "bytedance/seedream/v5/pro/edit",
            "nano_banana_2_edit": "fal-ai/nano-banana-2/edit",
        }
        for key, endpoint in expected_endpoints.items():
            self.assertEqual(flux_client.MODEL_CAPABILITIES[key]["endpoint"], endpoint)

        gpt = flux_client.build_fal_payload("gpt_image_2_medium", "p")
        self.assertEqual(gpt["quality"], "medium")
        self.assertNotIn("guidance_scale", gpt)
        lite = flux_client.build_fal_payload("seedream_5_lite", "p")
        self.assertEqual(lite["image_size"], "landscape_16_9")
        edit = flux_client.build_fal_payload(
            "seedream_5_pro_edit", "p",
            reference_image_urls=("https://example/ref.jpg",),
        )
        self.assertEqual(edit["image_urls"], ["https://example/ref.jpg"])
        nano = flux_client.build_fal_payload(
            "nano_banana_2_edit", "p", width=1080, height=1920,
            reference_image_urls=("https://example/ref.jpg",),
        )
        self.assertEqual(nano, {
            "prompt": "p", "num_images": 1, "aspect_ratio": "9:16",
            "output_format": "jpeg",
            "image_urls": ["https://example/ref.jpg"], "resolution": "1K",
            "limit_generations": True,
        })


class SemanticRoutingTest(unittest.TestCase):
    _ZERO = dict(subject_count=0, subjects_must_differ=False,
                 spatial_constraint="none", physical_action="none", render_risk=[])

    def test_each_fact_value_and_risk_cap(self):
        cases = [
            ({"subject_count": 0}, 0), ({"subject_count": 1}, 0),
            ({"subject_count": 2}, 1), ({"subject_count": 5}, 1),
            ({"subjects_must_differ": False}, 0), ({"subjects_must_differ": True}, 1),
            ({"spatial_constraint": "none"}, 0), ({"spatial_constraint": "simple"}, 1),
            ({"spatial_constraint": "precise"}, 2),
            ({"physical_action": "none"}, 0), ({"physical_action": "simple"}, 1),
            ({"physical_action": "complex"}, 2),
            ({"render_risk": []}, 0), ({"render_risk": ["hands"]}, 1),
            ({"render_risk": ["hands", "reflection", "crowd"]}, 2),
        ]
        for values, expected in cases:
            with self.subTest(values=values):
                score, _facts, _parts = image_router.score_visual_complexity_facts(
                    {**self._ZERO, **values}, "c"
                )
                self.assertEqual(score, expected)

    def test_threshold_boundaries_are_configurable(self):
        facts = {**self._ZERO, "subject_count": 2, "physical_action": "simple"}
        self.assertEqual(image_router.classify_visual_complexity(facts), "default")
        self.assertEqual(image_router.classify_visual_complexity(
            facts, default_threshold=3, high_threshold=4), "cheap")
        facts["physical_action"] = "complex"
        facts["spatial_constraint"] = "simple"
        self.assertEqual(image_router.classify_visual_complexity(facts), "high")

    def test_counted_objects_does_not_double_count_multiple_subjects(self):
        score, _facts, contributions = image_router.score_visual_complexity_facts(
            {**self._ZERO, "subject_count": 5, "render_risk": ["counted_objects"]}, "c"
        )
        self.assertEqual(score, 1)
        self.assertEqual(contributions["render_risk"], 0)

    def test_all_malformed_fields_fail_cheap(self):
        malformed = beat(subject_count=True, subjects_must_differ="yes",
                         spatial_constraint="extreme", physical_action=7,
                         render_risk=["unknown"])
        score, facts, _parts = image_router.score_visual_complexity_facts(malformed, "malformed")
        self.assertEqual(score, 0)
        self.assertEqual(facts, self._ZERO)
        self.assertEqual(image_router.score_visual_complexity_facts(None, "payload")[0], 0)

    def test_named_regression_empty_corridor_is_score_zero_cheap(self):
        corridor = beat(script_text="an empty corridor", **self._ZERO)
        score, _facts, _parts = image_router.score_visual_complexity_facts(corridor, "c")
        self.assertEqual((score, image_router.classify_visual_complexity(corridor)), (0, "cheap"))

    def test_named_regression_twins_is_score_four_high(self):
        twins = beat(
            script_text="two identical twins in different mirrors, only one holding a knife",
            **{**self._ZERO, "subject_count": 2, "subjects_must_differ": True,
               "spatial_constraint": "precise"},
        )
        score, _facts, _parts = image_router.score_visual_complexity_facts(twins, "c")
        self.assertEqual((score, image_router.classify_visual_complexity(twins)), (4, "high"))

    def test_identity_keeps_underlying_complexity(self):
        route = image_router.select_route(
            beat(character_reference_images=["https://example/john.jpg"],
                 **{**self._ZERO, "spatial_constraint": "precise", "physical_action": "complex"}),
            "c", routing_enabled=True, cheap_binding="flux_2_flash",
            default_binding="gpt_image_2_medium", high_binding="seedream_5_pro",
            identity_binding="seedream_5_pro_edit",
        )
        self.assertEqual(route.model_key, "seedream_5_pro_edit")
        self.assertEqual(route.complexity_tier, "high")
        self.assertTrue(route.identity_required)

    def test_cover_and_thumbnail_floors_apply_after_scoring(self):
        cover = image_router.select_route(beat(beat_order=0, **self._ZERO), "c",
                                          routing_enabled=True, cover_frame_floor="default")
        thumb = image_router.select_route(beat(beat_order=4, thumbnail_candidate=True, **self._ZERO), "c",
                                          routing_enabled=True, cover_frame_floor="high",
                                          high_binding="seedream_5_pro")
        self.assertEqual(cover.complexity_tier, "default")
        self.assertEqual(thumb.complexity_tier, "high")


class IdentityPolicyFallbackTest(unittest.TestCase):
    def test_verified_real_person_policy_rejection_falls_back_once(self):
        calls = []

        def generate(*args, **kwargs):
            calls.append(kwargs)
            if kwargs["model_key"] == "seedream_5_pro_edit":
                raise flux_client.ImageContentPolicyViolation("partner_validation_failed")
            return "cache/c/fallback.jpg"

        identity_beat = beat(
            visual_category="person",
            character_reference_images=["cache/c/person.jpg"],
            reference_verified_real_person=True,
        )
        with (
            patch.object(flux_generator, "generate_beat_image", side_effect=generate),
            patch.object(flux_generator.settings, "image_routing_enabled", True),
            patch.object(flux_generator.settings, "image_model_identity", "seedream_5_pro_edit"),
            patch.object(flux_generator.settings, "image_model_identity_fallback", "nano_banana_2_edit"),
        ):
            result = flux_generator.generate_beat_image_with_routing(identity_beat, "c", {})
        self.assertEqual(result, "cache/c/fallback.jpg")
        self.assertEqual([call["model_key"] for call in calls], [
            "seedream_5_pro_edit", "nano_banana_2_edit",
        ])
        self.assertTrue(all(call["allow_safe_fallback"] is False for call in calls))
        self.assertTrue(all(call["allow_prompt_fallback"] is False for call in calls))

    def test_non_policy_failure_does_not_switch_identity_provider(self):
        identity_beat = beat(
            visual_category="person",
            character_reference_images=["cache/c/person.jpg"],
            reference_verified_real_person=True,
        )
        with patch.object(flux_generator, "generate_beat_image", return_value=None) as generate:
            result = flux_generator.generate_beat_image_with_routing(identity_beat, "c", {})
        self.assertIsNone(result)
        generate.assert_called_once()

    def test_fallback_policy_rejection_stops_after_one_provider_switch(self):
        calls = []

        def reject(*args, **kwargs):
            calls.append(kwargs["model_key"])
            raise flux_client.ImageContentPolicyViolation("partner_validation_failed")

        identity_beat = beat(
            visual_category="person",
            character_reference_images=["cache/c/person.jpg"],
            reference_verified_real_person=True,
        )
        with (
            patch.object(flux_generator, "generate_beat_image", side_effect=reject),
            patch.object(flux_generator.settings, "image_model_identity", "seedream_5_pro_edit"),
            patch.object(flux_generator.settings, "image_model_identity_fallback", "nano_banana_2_edit"),
        ):
            result = flux_generator.generate_beat_image_with_routing(identity_beat, "c", {})
        self.assertIsNone(result)
        self.assertEqual(calls, ["seedream_5_pro_edit", "nano_banana_2_edit"])

    def test_unverified_character_does_not_use_real_person_policy_fallback(self):
        identity_beat = beat(
            visual_category="person",
            character_reference_images=["cache/c/fictional.jpg"],
            reference_verified_real_person=False,
        )
        with patch.object(
            flux_generator, "generate_beat_image",
            side_effect=flux_client.ImageContentPolicyViolation("partner_validation_failed"),
        ) as generate:
            result = flux_generator.generate_beat_image_with_routing(identity_beat, "c", {})
        self.assertIsNone(result)
        generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
