"""Runtime proof for Phase 2 of code_report/elevenlabs_audio_design_roadmap.md
— the real ElevenLabs Sound Effects call (`_call_sound_effect()` /
`generate_sound_effect()`), its bounded transport retry, permanent-error
short-circuit, and independent ffprobe duration measurement.

No live API calls (CLAUDE.md §19.1): `get_client()` is monkeypatched per
test to return a fake object exposing `.text_to_sound_effects.convert(**kwargs)`
— never a real `ElevenLabs(...)` instance is constructed anywhere in this
file, matching `tests/test_transport_retry_and_language_second_chance.py`'s
convention of importing the real SDK module (for its real `ApiError`
exception shape) without stubbing `sys.modules`, since only the paid call
itself needs mocking, not the SDK's importable classes.

Duration measurement uses real ffmpeg/ffprobe (a hard dependency of this
codebase already, per CLAUDE.md §10.3/§27.3) to synthesize and then
independently measure a real mp3 clip — not a mock of the measurement
effect, matching this repo's own established convention for audio-duration
proofs (`test_loudness_normalization.py`, `test_tier1_audio_continuity.py`).
"""

from __future__ import annotations

import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from elevenlabs.core import ApiError as RealElevenLabsApiError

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
    """Fake `client.text_to_sound_effects.convert` — records every call's
    kwargs and either returns an iterator of byte chunks or raises,
    optionally failing the first N calls before succeeding (transient-retry
    simulation)."""

    def __init__(self, chunks: list[bytes] | None = None, exc: Exception | None = None, fail_times: int = 0):
        self.chunks = chunks if chunks is not None else [b"FAKE_MP3"]
        self.exc = exc
        self.fail_times = fail_times
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) <= self.fail_times:
            raise self.exc or ConnectionError("simulated transient failure")
        if self.exc and not self.fail_times:
            raise self.exc
        return iter(self.chunks)


class _FakeElevenLabsClient:
    def __init__(self, convert_fn):
        self.text_to_sound_effects = types.SimpleNamespace(convert=convert_fn)


class CallSoundEffectLowLevelTest(unittest.TestCase):
    def test_success_joins_chunks_and_forwards_payload(self) -> None:
        convert = _FakeSoundEffectsConvert(chunks=[b"AAAA", b"BBBB"])
        with patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
            result = eac._call_sound_effect(
                "a door slams shut", duration_seconds=5.0, loop=True, prompt_influence=0.7,
            )
        self.assertEqual(result, b"AAAABBBB")
        sent = convert.calls[-1]
        self.assertEqual(sent["text"], "a door slams shut")
        self.assertEqual(sent["duration_seconds"], 5.0)
        self.assertTrue(sent["loop"])
        self.assertEqual(sent["prompt_influence"], 0.7)
        self.assertEqual(sent["model_id"], "eleven_text_to_sound_v2")
        self.assertEqual(sent["output_format"], "mp3_44100_128")

    def test_hard_failure_propagates(self) -> None:
        convert = _FakeSoundEffectsConvert(exc=RuntimeError("boom"))
        with patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
            with self.assertRaises(RuntimeError):
                eac._call_sound_effect("click")

    def test_no_caching_every_call_hits_the_fake_client(self) -> None:
        """Phase 2 explicitly ships no caching (Phase 3 scope) — two calls
        for the identical prompt must both reach the client."""
        convert = _FakeSoundEffectsConvert(chunks=[b"X"])
        with patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
            eac._call_sound_effect("same prompt")
            eac._call_sound_effect("same prompt")
        self.assertEqual(len(convert.calls), 2)


class PermanentProviderErrorTest(unittest.TestCase):
    def test_quota_exceeded_is_permanent(self) -> None:
        exc = RealElevenLabsApiError(status_code=403, body={"detail": {"code": "quota_exceeded"}})
        self.assertTrue(eac.is_permanent_provider_error(exc))

    def test_invalid_api_key_is_permanent(self) -> None:
        exc = RealElevenLabsApiError(status_code=401, body={"detail": {"code": "invalid_api_key"}})
        self.assertTrue(eac.is_permanent_provider_error(exc))

    def test_authentication_failed_is_permanent(self) -> None:
        exc = RealElevenLabsApiError(status_code=401, body={"detail": "authentication_failed"})
        self.assertTrue(eac.is_permanent_provider_error(exc))

    def test_bare_401_with_unrecognized_body_is_still_permanent(self) -> None:
        exc = RealElevenLabsApiError(status_code=401, body=None)
        self.assertTrue(eac.is_permanent_provider_error(exc))

    def test_5xx_is_not_permanent(self) -> None:
        exc = RealElevenLabsApiError(status_code=503, body={"detail": "server busy"})
        self.assertFalse(eac.is_permanent_provider_error(exc))

    def test_non_api_error_is_not_permanent(self) -> None:
        self.assertFalse(eac.is_permanent_provider_error(ConnectionError("reset by peer")))


class TransportRetryTest(unittest.TestCase):
    def test_transient_failure_retries_then_succeeds(self) -> None:
        convert = _FakeSoundEffectsConvert(chunks=[b"OK"], exc=ConnectionError("flaky"), fail_times=2)
        with patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)), \
             patch.object(eac.time, "sleep") as mock_sleep:
            result = eac._call_with_transport_retry(
                lambda: eac._call_sound_effect("retry me"), unit_label="test-unit",
            )
        self.assertEqual(result, b"OK")
        self.assertEqual(len(convert.calls), 3)
        self.assertEqual(mock_sleep.call_count, 2)

    def test_exhausted_attempts_reraise_last_error(self) -> None:
        convert = _FakeSoundEffectsConvert(exc=ConnectionError("always fails"), fail_times=999)
        with patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)), \
             patch.object(eac.time, "sleep"):
            with self.assertRaises(ConnectionError):
                eac._call_with_transport_retry(
                    lambda: eac._call_sound_effect("dead"), unit_label="test-unit",
                )
        self.assertEqual(len(convert.calls), eac._TRANSPORT_ATTEMPTS)

    def test_permanent_error_short_circuits_no_retry(self) -> None:
        exc = RealElevenLabsApiError(status_code=401, body={"detail": {"code": "invalid_api_key"}})
        convert = _FakeSoundEffectsConvert(exc=exc)
        with patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)), \
             patch.object(eac.time, "sleep") as mock_sleep:
            with self.assertRaises(RealElevenLabsApiError):
                eac._call_with_transport_retry(
                    lambda: eac._call_sound_effect("perm"), unit_label="test-unit",
                )
        self.assertEqual(len(convert.calls), 1)
        mock_sleep.assert_not_called()

    def test_type_error_propagates_immediately_no_retry(self) -> None:
        calls = []

        def raise_type_error():
            calls.append(1)
            raise TypeError("unexpected keyword argument")

        with patch.object(eac.time, "sleep") as mock_sleep:
            with self.assertRaises(TypeError):
                eac._call_with_transport_retry(raise_type_error, unit_label="test-unit")
        self.assertEqual(len(calls), 1)
        mock_sleep.assert_not_called()


class GenerateSoundEffectTest(unittest.TestCase):
    def test_returns_bytes_and_the_real_measured_duration_not_the_request(self) -> None:
        real_mp3 = _make_real_mp3(1.0)
        convert = _FakeSoundEffectsConvert(chunks=[real_mp3])
        with patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
            audio_bytes, duration_ms = eac.generate_sound_effect(
                "a door slams shut", duration_seconds=5.0,
            )
        self.assertTrue(audio_bytes.startswith(b"ID3"))
        self.assertNotEqual(audio_bytes, real_mp3)  # generation-time loudnorm re-encodes
        # Requested 5.0s; the real synthesized clip is ~1.0s — proves the
        # returned duration is the REAL measured length, never the
        # requested target (CLAUDE.md §10.3's "always ffprobe" rule; §5 of
        # the roadmap: "no stated tolerance/drift figure for SFX").
        self.assertNotAlmostEqual(duration_ms, 5000, delta=200)
        self.assertAlmostEqual(duration_ms, 1000, delta=150)

    def test_empty_bytes_measured_as_zero_duration(self) -> None:
        convert = _FakeSoundEffectsConvert(chunks=[b""])
        with patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
            audio_bytes, duration_ms = eac.generate_sound_effect("silence")
        self.assertEqual(audio_bytes, b"")
        self.assertEqual(duration_ms, 0)

    def test_loop_true_is_forwarded_for_ambience_reuse(self) -> None:
        """Phase 6 (Ambience) will call this exact function with loop=True —
        no separate ambience call function exists (see the module docstring).
        Empty chunk bytes here since this test only cares about the request
        payload, not the (real, ffprobe-measured) duration path — covered
        separately above."""
        convert = _FakeSoundEffectsConvert(chunks=[b""])
        with patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)):
            eac.generate_sound_effect("ambience test", loop=True)
        self.assertTrue(convert.calls[-1]["loop"])

    def test_retries_transparently_before_returning(self) -> None:
        real_mp3 = _make_real_mp3(0.3)
        convert = _FakeSoundEffectsConvert(chunks=[real_mp3], exc=ConnectionError("flaky"), fail_times=1)
        with patch.object(eac, "get_client", return_value=_FakeElevenLabsClient(convert)), \
             patch.object(eac.time, "sleep"):
            audio_bytes, duration_ms = eac.generate_sound_effect("retry then succeed")
        self.assertTrue(audio_bytes.startswith(b"ID3"))
        self.assertNotEqual(audio_bytes, real_mp3)  # generation-time loudnorm re-encodes
        self.assertEqual(len(convert.calls), 2)
        self.assertGreater(duration_ms, 0)


if __name__ == "__main__":
    unittest.main()
