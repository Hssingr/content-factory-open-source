"""Runtime proof for Phase 3 of code_report/elevenlabs_audio_design_roadmap.md
— the on-disk cache lifecycle for `generate_sound_effect_cached()`.

No live API calls (CLAUDE.md §19.1): `get_client()` is monkeypatched per
test to return a fake object exposing `.text_to_sound_effects.convert(**kwargs)`
— never a real `ElevenLabs(...)` instance is constructed anywhere in this
file, mirroring `tests/test_elevenlabs_audio_client_sfx_call.py`'s
convention exactly.

Duration measurement uses real ffmpeg/ffprobe (a hard dependency of this
codebase already, per CLAUDE.md §10.3/§27.3) against real, tiny mp3 clips —
not a mock of the measurement effect.
"""

from __future__ import annotations

import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.config import settings
from app.services import elevenlabs_audio_client as eac


def _make_real_mp3(seconds: float, freq: float = 440.0) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tone.mp3"
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={seconds}",
                "-c:a", "libmp3lame", "-b:a", "128k", str(path),
            ],
            check=True, capture_output=True,
        )
        return path.read_bytes()


class _FakeSoundEffectsConvert:
    def __init__(self, chunks: list[bytes] | None = None):
        self.chunks = chunks if chunks is not None else [b"FAKE_MP3"]
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self.chunks)


class _FakeElevenLabsClient:
    def __init__(self, convert_fn):
        self.text_to_sound_effects = types.SimpleNamespace(convert=convert_fn)


class CacheMissTest(unittest.TestCase):
    def test_first_call_hits_the_client_and_writes_a_file(self) -> None:
        real_mp3 = _make_real_mp3(0.3)
        convert = _FakeSoundEffectsConvert(chunks=[real_mp3])
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp), \
                 patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
                rel_path, duration_ms = eac.generate_sound_effect_cached(
                    "a door slams shut", "content-abc", duration_seconds=5.0,
                )
            self.assertEqual(len(convert.calls), 1)
            self.assertGreater(duration_ms, 0)
            full_path = Path(tmp) / rel_path
            self.assertTrue(full_path.exists())
            self.assertTrue(full_path.read_bytes().startswith(b"ID3"))
            self.assertNotEqual(full_path.read_bytes(), real_mp3)

    def test_cache_path_matches_the_documented_convention(self) -> None:
        convert = _FakeSoundEffectsConvert(chunks=[_make_real_mp3(0.2)])
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp), \
                 patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
                rel_path, _ = eac.generate_sound_effect_cached(
                    "wind blowing", "content-xyz", asset_type="sfx",
                )
        parts = Path(rel_path).parts
        # {media_path}/cache/audio_design/{content_id}/{asset_type}/{prompt_hash}.mp3
        self.assertEqual(parts[0], "cache")
        self.assertEqual(parts[1], "audio_design")
        self.assertEqual(parts[2], "content-xyz")
        self.assertEqual(parts[3], "sfx")
        self.assertTrue(parts[4].endswith(".mp3"))

    def test_returned_path_is_relative_not_absolute(self) -> None:
        convert = _FakeSoundEffectsConvert(chunks=[_make_real_mp3(0.2)])
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp), \
                 patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
                rel_path, _ = eac.generate_sound_effect_cached("click", "content-1")
        self.assertFalse(Path(rel_path).is_absolute())

    def test_cache_directory_is_created_when_missing(self) -> None:
        convert = _FakeSoundEffectsConvert(chunks=[_make_real_mp3(0.2)])
        with TemporaryDirectory() as tmp:
            # media_path itself exists (TemporaryDirectory), but cache/audio_design/... doesn't yet.
            self.assertFalse((Path(tmp) / "cache").exists())
            with patch.object(settings, "media_path", tmp), \
                 patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
                eac.generate_sound_effect_cached("thunder", "content-2")
            self.assertTrue((Path(tmp) / "cache" / "audio_design" / "content-2" / "sfx").is_dir())


class CacheHitTest(unittest.TestCase):
    def test_second_identical_call_makes_zero_additional_client_calls(self) -> None:
        real_mp3 = _make_real_mp3(0.4)
        convert = _FakeSoundEffectsConvert(chunks=[real_mp3])
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp), \
                 patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
                path1, duration1 = eac.generate_sound_effect_cached(
                    "a door slams shut", "content-abc", duration_seconds=5.0,
                )
                self.assertEqual(len(convert.calls), 1)

                path2, duration2 = eac.generate_sound_effect_cached(
                    "a door slams shut", "content-abc", duration_seconds=5.0,
                )
            # The real proof: the SDK was never called a second time.
            self.assertEqual(len(convert.calls), 1)
            self.assertEqual(path1, path2)
            # Duration is freshly re-measured from disk each time, not a
            # stored value — for the identical unchanged file this is the
            # same real length.
            self.assertEqual(duration1, duration2)

    def test_cache_hit_duration_is_freshly_measured_not_stored(self) -> None:
        """Prove the cache-hit path really calls ffprobe again (not a cached
        number) by overwriting the file between calls and observing the
        returned duration actually changes."""
        convert = _FakeSoundEffectsConvert(chunks=[_make_real_mp3(0.3)])
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp), \
                 patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
                rel_path, first_duration = eac.generate_sound_effect_cached(
                    "steady tone", "content-fresh",
                )
                full_path = Path(tmp) / rel_path
                full_path.write_bytes(_make_real_mp3(1.5))

                _, second_duration = eac.generate_sound_effect_cached(
                    "steady tone", "content-fresh",
                )
            # Still only ONE real client call (the second was a cache hit
            # by prompt/params — the on-disk bytes were swapped out from
            # under it purely to prove re-measurement, not a real second
            # generation).
            self.assertEqual(len(convert.calls), 1)
            self.assertNotEqual(first_duration, second_duration)
            self.assertGreater(second_duration, first_duration)


class NoCollisionTest(unittest.TestCase):
    def test_different_content_ids_never_collide(self) -> None:
        convert = _FakeSoundEffectsConvert(chunks=[_make_real_mp3(0.2)])
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp), \
                 patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
                path_a, _ = eac.generate_sound_effect_cached("same prompt", "content-A")
                path_b, _ = eac.generate_sound_effect_cached("same prompt", "content-B")
        self.assertNotEqual(path_a, path_b)
        self.assertEqual(len(convert.calls), 2)

    def test_sfx_and_ambience_never_collide_for_identical_prompt(self) -> None:
        convert = _FakeSoundEffectsConvert(chunks=[_make_real_mp3(0.2)])
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp), \
                 patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
                sfx_path, _ = eac.generate_sound_effect_cached(
                    "rain", "content-same", asset_type="sfx",
                )
                ambience_path, _ = eac.generate_sound_effect_cached(
                    "rain", "content-same", asset_type="ambience",
                )
        self.assertNotEqual(sfx_path, ambience_path)
        self.assertEqual(len(convert.calls), 2)
        # asset_type must drive the real request's loop flag.
        self.assertFalse(convert.calls[0]["loop"])
        self.assertTrue(convert.calls[1]["loop"])

    def test_different_requested_durations_never_collide(self) -> None:
        convert = _FakeSoundEffectsConvert(chunks=[_make_real_mp3(0.2)])
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp), \
                 patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
                path_5s, _ = eac.generate_sound_effect_cached(
                    "theme", "content-dur", duration_seconds=5.0,
                )
                path_10s, _ = eac.generate_sound_effect_cached(
                    "theme", "content-dur", duration_seconds=10.0,
                )
        self.assertNotEqual(path_5s, path_10s)
        self.assertEqual(len(convert.calls), 2)

    def test_cache_key_extra_disambiguates_identical_prompts(self) -> None:
        convert = _FakeSoundEffectsConvert(chunks=[_make_real_mp3(0.2)])
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp), \
                 patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
                path_beat1, _ = eac.generate_sound_effect_cached(
                    "footsteps", "content-multi", cache_key_extra="beat-1",
                )
                path_beat2, _ = eac.generate_sound_effect_cached(
                    "footsteps", "content-multi", cache_key_extra="beat-2",
                )
        self.assertNotEqual(path_beat1, path_beat2)
        self.assertEqual(len(convert.calls), 2)


class AmbienceLoopDerivationTest(unittest.TestCase):
    def test_ambience_asset_type_forces_loop_true_without_caller_specifying_it(self) -> None:
        convert = _FakeSoundEffectsConvert(chunks=[_make_real_mp3(0.2)])
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp), \
                 patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
                eac.generate_sound_effect_cached(
                    "distant rain on a rooftop", "content-amb", asset_type="ambience",
                )
        self.assertTrue(convert.calls[-1]["loop"])

    def test_sfx_asset_type_never_sets_loop(self) -> None:
        convert = _FakeSoundEffectsConvert(chunks=[_make_real_mp3(0.2)])
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp), \
                 patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
                eac.generate_sound_effect_cached(
                    "a door slams shut", "content-sfx-loop", asset_type="sfx",
                )
        self.assertFalse(convert.calls[-1]["loop"])


if __name__ == "__main__":
    unittest.main()
