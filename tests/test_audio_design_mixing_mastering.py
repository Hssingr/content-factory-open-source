"""Phase 8 ducking props and real-ffmpeg loudness normalization tests."""

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from app.agents.agent5_render.services.remotion_builder import _build_audio_mix_props
from app.services import elevenlabs_audio_client as client


def _tone_mp3(volume_db: float) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tone.mp3"
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-af", f"volume={volume_db}dB", "-c:a", "libmp3lame", "-b:a", "128k", str(path),
        ], check=True, capture_output=True)
        return path.read_bytes()


def _lufs(data: bytes) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "audio.mp3"
        path.write_bytes(data)
        proc = subprocess.run(
            ["ffmpeg", "-i", str(path), "-af", "ebur128", "-f", "null", "-"],
            capture_output=True,
        )
        match = re.search(r"Integrated loudness:\s*\n\s*I:\s*(-?\d+\.?\d*) LUFS", proc.stderr.decode(errors="replace"))
        if not match:
            raise AssertionError("ffmpeg did not report integrated loudness")
        return float(match.group(1))


class AudioDesignMasteringTest(unittest.TestCase):
    def test_continuous_beds_normalize_to_narration_baseline(self) -> None:
        quiet = _tone_mp3(-35)
        for asset_type in ("music", "ambience"):
            normalized = client._normalize_audio_design_loudness(quiet, asset_type)
            self.assertAlmostEqual(_lufs(normalized), -15.0, delta=2.0)

    def test_sfx_normalizes_to_foreground_target(self) -> None:
        normalized = client._normalize_audio_design_loudness(_tone_mp3(-35), "sfx")
        self.assertAlmostEqual(_lufs(normalized), -18.0, delta=2.0)

    def test_whisper_words_become_merged_relative_speech_windows(self) -> None:
        words = [
            {"word": "one", "start": 10.0, "end": 10.4},
            {"word": "two", "start": 10.45, "end": 10.8},
            {"word": "three", "start": 11.2, "end": 11.5},
        ]
        mix = _build_audio_mix_props(words, timeline_start_ms=10_000, duration_ms=2_000)
        self.assertEqual(mix["speech_ranges"], [
            {"start_ms": 0, "end_ms": 800},
            {"start_ms": 1200, "end_ms": 1500},
        ])
        self.assertAlmostEqual(mix["duck_multiplier"], 0.316227, places=5)
        self.assertEqual((mix["attack_ms"], mix["release_ms"], mix["crossfade_ms"]), (120, 240, 400))

    def test_remotion_component_uses_frame_volume_functions(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "remotion/src/components/AudioDesignTracks.tsx").read_text()
        self.assertIn("duckingGainAtFrame", source)
        self.assertIn("volume={(frame)", source)
        self.assertIn("crossfade_ms", source)


if __name__ == "__main__":
    unittest.main()
