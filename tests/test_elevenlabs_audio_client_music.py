"""Phase 7 mocked ElevenLabs Music boundary and cache tests."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.services import elevenlabs_audio_client as client


class MusicClientTest(unittest.TestCase):
    def test_compose_uses_prompt_mode_and_joins_chunks(self) -> None:
        sdk = SimpleNamespace(music=SimpleNamespace(compose=lambda **kwargs: iter([b"a", b"b"])))
        with patch.object(client, "get_client", return_value=sdk):
            result = client._call_music_compose("tense score", music_length_ms=12_000)
        self.assertEqual(result, b"ab")

    def test_generate_music_measures_actual_not_requested_duration(self) -> None:
        with patch.object(client, "_call_music_compose", return_value=b"mp3"), \
             patch.object(client, "_normalize_audio_design_loudness", return_value=b"normalized"), \
             patch.object(client, "_measure_bytes_duration_ms", return_value=11_420):
            audio, measured = client.generate_music("score", music_length_ms=12_000)
        self.assertEqual(audio, b"normalized")
        self.assertEqual(measured, 11_420)

    def test_detailed_surface_is_available_but_not_used_by_public_wrapper(self) -> None:
        sdk = SimpleNamespace(music=SimpleNamespace(compose_detailed=lambda **kwargs: iter([b"multi", b"part"])))
        with patch.object(client, "get_client", return_value=sdk):
            self.assertEqual(client._call_music_compose_detailed(prompt="x"), b"multipart")

    def test_music_cache_hit_avoids_generation_and_remeasures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(client.settings, "media_path", tmp):
            with patch.object(client, "generate_music", return_value=(b"music", 9_900)) as generate:
                path, duration = client.generate_music_cached("score", "cid", music_length_ms=10_000)
            self.assertEqual(duration, 9_900)
            self.assertTrue((Path(tmp) / path).exists())
            with patch.object(client, "generate_music") as second, \
                 patch.object(client, "measure_audio_duration_ms", return_value=9_850):
                same_path, measured = client.generate_music_cached("score", "cid", music_length_ms=10_000)
            second.assert_not_called()
            self.assertEqual((same_path, measured), (path, 9_850))


if __name__ == "__main__":
    unittest.main()
