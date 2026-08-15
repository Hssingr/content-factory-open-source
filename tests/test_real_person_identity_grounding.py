from __future__ import annotations

import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.agents.agent4_visuals.services import character_refs
from app.services import real_person_identity
from app.services.real_person_identity import ReferenceCandidate
from app.models import Content


def descriptor(name="John"):
    return {
        "name": name, "apparent_age_band": "adult", "build": "average",
        "hair_color": "brown", "hair_length": "short", "hair_style": "straight",
        "facial_hair": "none", "distinguishing_facial_features": "angular face",
        "clothing_garment": "coat", "clothing_colors": "gray",
        "signature_accessory": "none",
    }


class FakeDb:
    def __init__(self):
        self.flush_count = 0

    def get(self, model, row_id):
        return None

    def flush(self):
        self.flush_count += 1


class ResolverTest(unittest.TestCase):
    def test_google_key_is_sent_in_header_not_logged_url(self):
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"itemListElement": []},
        )
        with (
            patch.object(real_person_identity.settings, "google_knowledge_graph_api_key", "secret-key"),
            patch.object(real_person_identity.httpx, "get", return_value=response) as get,
        ):
            real_person_identity.resolve_google_person_identity("Elon Musk")
        self.assertNotIn("key", get.call_args.kwargs["params"])
        self.assertEqual(get.call_args.kwargs["headers"]["X-Goog-Api-Key"], "secret-key")

    def test_wikimedia_requests_use_policy_compliant_identification(self):
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"search": []},
        )
        with patch.object(real_person_identity.httpx, "get", return_value=response) as get:
            real_person_identity.resolve_wikimedia_person_identity("Nobody")
        headers = get.call_args.kwargs["headers"]
        self.assertIn("github.com/Hssingr/content-factory", headers["User-Agent"])
        self.assertEqual(headers["Api-User-Agent"], headers["User-Agent"])

    def test_google_exact_person_with_image_is_authoritative(self):
        payload = {"itemListElement": [{"result": {
            "@id": "kg:/m/einstein", "name": "Albert Einstein",
            "@type": ["Thing", "Person"],
            "image": {"contentUrl": "https://images.example/einstein.jpg", "license": "https://license"},
        }}]}
        with (
            patch.object(real_person_identity.settings, "google_knowledge_graph_api_key", "key"),
            patch.object(real_person_identity, "_get_json", return_value=payload),
        ):
            candidate, known = real_person_identity.resolve_google_person_identity("Albert Einstein")
        self.assertTrue(known)
        self.assertEqual(candidate.source, "google_knowledge_graph")

    def test_ambiguous_google_result_is_not_accepted(self):
        entity = {"name": "John Smith", "@type": ["Person"], "image": {"contentUrl": "https://x/a.jpg"}}
        with (
            patch.object(real_person_identity.settings, "google_knowledge_graph_api_key", "key"),
            patch.object(real_person_identity, "_get_json", return_value={"itemListElement": [{"result": entity}, {"result": entity}]}),
        ):
            candidate, known = real_person_identity.resolve_google_person_identity("John Smith")
        self.assertIsNone(candidate)
        self.assertTrue(known)

    def test_wikidata_requires_human_and_uses_commons_p18(self):
        responses = [
            {"search": [{"id": "Q937", "label": "Albert Einstein"}]},
            {"entities": {"Q937": {"claims": {
                "P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q5"}}}}],
                "P18": [{"mainsnak": {"datavalue": {"value": "Einstein.jpg"}}}],
            }}}},
            {"query": {"pages": {"1": {"imageinfo": [{
                "url": "https://upload.wikimedia.org/einstein.jpg",
                "descriptionurl": "https://commons.wikimedia.org/wiki/File:Einstein.jpg",
                "extmetadata": {"LicenseUrl": {"value": "https://creativecommons.org/licenses/by-sa/4.0"}},
            }]}}}},
        ]
        with patch.object(real_person_identity, "_get_json", side_effect=responses):
            candidate, known = real_person_identity.resolve_wikimedia_person_identity("Albert Einstein")
        self.assertTrue(known)
        self.assertEqual(candidate.source, "wikimedia_commons")
        self.assertEqual(candidate.entity_id, "Q937")


class SourcePriorityTest(unittest.TestCase):
    def test_reference_download_uses_same_compliant_identity_headers(self):
        candidate = ReferenceCandidate("https://upload.wikimedia.org/image.jpg", "wikimedia_commons", "Q1")
        response = SimpleNamespace(
            content=b"not-an-image",
            raise_for_status=lambda: None,
        )
        with patch.object(character_refs.httpx, "get", return_value=response) as get:
            character_refs._download_reference_candidate(candidate, Path("unused"))
        headers = get.call_args.kwargs["headers"]
        self.assertIn("github.com/Hssingr/content-factory", headers["User-Agent"])
        self.assertEqual(headers["Api-User-Agent"], headers["User-Agent"])

    def test_google_success_does_not_call_wikimedia(self):
        google = ReferenceCandidate("https://g/image.jpg", "google_knowledge_graph", "kg:1")
        with (
            patch.object(character_refs, "resolve_google_person_identity", return_value=(google, True)),
            patch.object(character_refs, "resolve_wikimedia_person_identity") as wiki,
            patch.object(character_refs, "_download_reference_candidate", return_value=True),
        ):
            candidate, known = character_refs._resolve_and_store_real_person("Napoleon", Path("unused"))
        self.assertIs(candidate, google)
        self.assertTrue(known)
        wiki.assert_not_called()

    def test_failed_google_download_falls_back_to_wikimedia(self):
        google = ReferenceCandidate("https://g/image.jpg", "google_knowledge_graph", "kg:1")
        wiki = ReferenceCandidate("https://w/image.jpg", "wikimedia_commons", "Q1")
        with (
            patch.object(character_refs, "resolve_google_person_identity", return_value=(google, True)),
            patch.object(character_refs, "resolve_wikimedia_person_identity", return_value=(wiki, True)),
            patch.object(character_refs, "_download_reference_candidate", side_effect=[False, True]),
        ):
            candidate, known = character_refs._resolve_and_store_real_person("Napoleon", Path("unused"))
        self.assertIs(candidate, wiki)
        self.assertTrue(known)


class PersistedProvenanceTest(unittest.TestCase):
    def _run_generated(self, known_real_person: bool):
        content_id = uuid.uuid4()
        content = SimpleNamespace(
            id=content_id, is_short_episode=False, parent_content_id=None,
            story_blueprint={"character_descriptors": [descriptor("Napoleon")]},
        )
        db = FakeDb()
        with tempfile.TemporaryDirectory() as tmp:
            def generate(*args, **kwargs):
                path = Path(tmp) / "cache" / str(content_id) / "generated.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"jpeg")
                return str(path.relative_to(tmp))

            with (
                patch.object(character_refs.settings, "media_path", tmp),
                patch.object(character_refs.settings, "image_routing_enabled", True),
                patch.object(character_refs.settings, "image_model_identity", "seedream_5_pro_edit"),
                patch.object(character_refs, "_resolve_and_store_real_person", return_value=(None, known_real_person)),
                patch.object(character_refs, "generate_beat_image", side_effect=generate),
            ):
                return character_refs.ensure_character_references(content, db)

    def test_known_person_without_trustworthy_image_is_marked_generated_fallback(self):
        character = self._run_generated(True)["character_descriptors"][0]
        self.assertEqual(character["reference_image_source"], "generated_real_person_fallback")
        self.assertFalse(character["reference_verified_real_person"])

    def test_unknown_or_fictional_character_keeps_generated_behavior(self):
        character = self._run_generated(False)["character_descriptors"][0]
        self.assertEqual(character["reference_image_source"], "generated_character")
        self.assertFalse(character["reference_verified_real_person"])

    def test_legacy_phase2_reference_is_grounded_once_then_idempotent(self):
        content_id = uuid.uuid4()
        content = SimpleNamespace(
            id=content_id, is_short_episode=False, parent_content_id=None,
            story_blueprint={"character_descriptors": [descriptor("Albert Einstein")]},
        )
        db = FakeDb()
        candidate = ReferenceCandidate(
            "https://example/einstein.jpg", "wikimedia_commons", "Q937",
            source_page_url="https://commons.wikimedia.org/wiki/File:Einstein.jpg",
        )
        with tempfile.TemporaryDirectory() as tmp:
            relative = f"cache/{content_id}/characters/einstein.jpg"
            existing = Path(tmp) / relative
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"phase2-generated-face")
            content.story_blueprint["character_descriptors"][0]["reference_image"] = relative

            def resolve(_name, target):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"verified-face")
                return candidate, True

            with (
                patch.object(character_refs.settings, "media_path", tmp),
                patch.object(character_refs.settings, "image_routing_enabled", True),
                patch.object(character_refs.settings, "image_model_identity", "seedream_5_pro_edit"),
                patch.object(character_refs, "_resolve_and_store_real_person", side_effect=resolve) as resolver,
            ):
                first = character_refs.ensure_character_references(content, db)
                second = character_refs.ensure_character_references(content, db)

            grounded = first["character_descriptors"][0]
            self.assertEqual(grounded["reference_image_source"], "wikimedia_commons")
            self.assertTrue(grounded["reference_verified_real_person"])
            self.assertEqual(second, first)
            resolver.assert_called_once()


if __name__ == "__main__":
    unittest.main()
