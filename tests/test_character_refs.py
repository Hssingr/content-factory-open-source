from __future__ import annotations

import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.agents.agent4_visuals.services import character_refs, visual_orchestrator
from app.models import Content
from app.services.story_blueprint_resolution import resolve_effective_story_blueprint


def descriptor(name="John"):
    return {
        "name": name,
        "apparent_age_band": "early thirties",
        "build": "lean",
        "hair_color": "black",
        "hair_length": "short",
        "hair_style": "wavy",
        "facial_hair": "none",
        "distinguishing_facial_features": "round face and blue eyes",
        "clothing_garment": "brown trench coat",
        "clothing_colors": "brown and cream",
        "signature_accessory": "silver wristwatch",
    }


class FakeDb:
    def __init__(self, parent=None):
        self.parent = parent
        self.flush_count = 0

    def get(self, model, row_id):
        if model is Content and self.parent and row_id == self.parent.id:
            return self.parent
        return None

    def flush(self):
        self.flush_count += 1


class CharacterReferenceTest(unittest.TestCase):
    def test_neutral_prompt_excludes_story_wardrobe_and_accessory(self):
        prompt = character_refs.build_neutral_reference_prompt(descriptor())
        self.assertIn("round face and blue eyes", prompt)
        self.assertIn("neutral expression", prompt)
        self.assertNotIn("trench coat", prompt)
        self.assertNotIn("wristwatch", prompt)

    def test_parent_owned_reference_is_persisted_and_idempotent_for_child(self):
        parent_id = uuid.uuid4()
        parent = SimpleNamespace(
            id=parent_id,
            is_short_episode=False,
            parent_content_id=None,
            story_blueprint={"character_descriptors": [descriptor()]},
        )
        child = SimpleNamespace(
            id=uuid.uuid4(),
            is_short_episode=True,
            parent_content_id=parent_id,
            story_blueprint=None,
        )
        db = FakeDb(parent)
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            def generate(*args, **kwargs):
                calls.append((args, kwargs))
                generated = Path(tmp) / "cache" / str(parent_id) / "generated.jpg"
                generated.parent.mkdir(parents=True, exist_ok=True)
                generated.write_bytes(b"jpeg")
                return str(generated.relative_to(tmp))

            with (
                patch.object(character_refs.settings, "media_path", tmp),
                patch.object(character_refs.settings, "image_routing_enabled", True),
                patch.object(character_refs.settings, "image_model_identity", "seedream_5_pro_edit"),
                patch.object(character_refs.settings, "image_model_high", "seedream_5_pro"),
                patch.object(character_refs, "_resolve_and_store_real_person", return_value=(None, False)),
                patch.object(character_refs, "generate_beat_image", side_effect=generate),
            ):
                first = character_refs.ensure_character_references(child, db)
                second = character_refs.ensure_character_references(child, db)

            reference = first["character_descriptors"][0]["reference_image"]
            self.assertTrue(reference.startswith(f"cache/{parent_id}/characters/"))
            self.assertTrue((Path(tmp) / reference).is_file())
            self.assertEqual(second["character_descriptors"][0]["reference_image"], reference)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1]["model_key"], "seedream_5_pro")
            self.assertEqual(db.flush_count, 1)

    def test_matching_beat_receives_only_its_character_reference(self):
        blueprint = {
            "character_descriptors": [
                {**descriptor("John"), "reference_image": "cache/p/characters/john.jpg"},
                {**descriptor("Alice"), "reference_image": "cache/p/characters/alice.jpg"},
            ]
        }
        beat = {
            "visual_category": "person",
            "flux_prompt": "John searches the kitchen",
            "visual_intent": "John searches alone",
        }
        visual_orchestrator._inject_character_descriptors([beat], blueprint)
        self.assertEqual(beat["matched_character_names"], ["John"])
        self.assertEqual(
            beat["character_reference_images"],
            ["cache/p/characters/john.jpg"],
        )

    def test_shared_resolution_keeps_solo_short_own_blueprint(self):
        own = {"character_descriptors": [descriptor("Solo")]}
        solo = SimpleNamespace(
            id=uuid.uuid4(), is_short_episode=True,
            parent_content_id=None, story_blueprint=own,
        )
        self.assertIs(resolve_effective_story_blueprint(solo, FakeDb()), own)


if __name__ == "__main__":
    unittest.main()
