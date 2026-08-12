"""Phase 8 ducking props and real-ffmpeg loudness normalization tests."""

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.config import settings
from app.agents.agent5_render.services.remotion_builder import (
    _build_audio_mix_props,
    build_main_props,
    build_short_props,
)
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


def _bursty_bed_mp3() -> bytes:
    """A quiet tone bed with two brief, much louder bursts — a synthetic
    stand-in for a generated music/ambience clip's own uncontrolled
    transient swings (a real one measured 7-12dB, per the live-canary
    finding above _AUDIO_DESIGN_COMPRESSOR_THRESHOLD_DB)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bursty.mp3"
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=220:duration=4",
            "-af",
            "volume=volume=-15dB,"
            "volume=volume=24dB:enable='between(t,1,1.3)',"
            "volume=volume=24dB:enable='between(t,2.5,2.8)'",
            "-c:a", "libmp3lame", "-b:a", "128k", str(path),
        ], check=True, capture_output=True)
        return path.read_bytes()


def _mean_volume_db(data: bytes, start_sec: float, duration_sec: float) -> float:
    """Mean (RMS-ish) volume of one time window, in dB — used to compare the
    loudness of a quiet stretch against a burst before/after compression."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "audio.mp3"
        path.write_bytes(data)
        proc = subprocess.run(
            [
                "ffmpeg", "-ss", str(start_sec), "-t", str(duration_sec), "-i", str(path),
                "-af", "volumedetect", "-f", "null", "-",
            ],
            capture_output=True,
        )
        match = re.search(r"mean_volume:\s*(-?\d+\.?\d*) dB", proc.stderr.decode(errors="replace"))
        if not match:
            raise AssertionError("ffmpeg did not report volumedetect mean_volume")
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

    def test_filter_chain_adds_compressor_for_beds_only(self) -> None:
        for asset_type in ("music", "ambience"):
            chain = client._build_audio_design_filter_chain(asset_type)
            self.assertIn("acompressor=", chain)
            self.assertTrue(chain.index("acompressor=") < chain.index("loudnorm="))
        sfx_chain = client._build_audio_design_filter_chain("sfx")
        self.assertNotIn("acompressor=", sfx_chain)
        self.assertIn("loudnorm=", sfx_chain)

    def test_bed_compressor_narrows_the_quiet_to_loud_gap(self) -> None:
        # Isolate the compressor's own effect from loudnorm's separate
        # peak-limiting behavior by applying just the compressor stage of
        # the music/ambience filter chain, then compare the loudness gap
        # between a quiet stretch and a loud burst before/after.
        bursty = _bursty_bed_mp3()
        chain = client._build_audio_design_filter_chain("music")
        compressor_only = chain.split(",")[0]
        self.assertTrue(compressor_only.startswith("acompressor="))
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "in.mp3"
            out_path = Path(tmp) / "out.mp3"
            in_path.write_bytes(bursty)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(in_path), "-af", compressor_only,
                    "-c:a", "libmp3lame", "-b:a", "128k", str(out_path),
                ],
                check=True, capture_output=True,
            )
            compressed = out_path.read_bytes()

        raw_gap = _mean_volume_db(bursty, 1.05, 0.15) - _mean_volume_db(bursty, 0.0, 0.8)
        compressed_gap = _mean_volume_db(compressed, 1.05, 0.15) - _mean_volume_db(compressed, 0.0, 0.8)
        # The compressor should measurably narrow the gap between the burst
        # and the quiet floor — the perceptual "background keeps jumping"
        # symptom the live-canary finding traced to uncontrolled bed
        # transients surviving loudnorm's LRA setting untouched.
        self.assertLess(compressed_gap, raw_gap - 3.0)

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

    def test_wider_merge_gap_merges_a_pause_the_default_treats_as_separate(self) -> None:
        # Live-canary follow-up (content 8087411a): the same 400ms inter-word
        # gap that the previous test shows splitting into two speech_ranges
        # under the 120ms default is well inside a short-form inter-phrase
        # pause (up to 350-500ms by design) and should stay merged into one
        # continuous range under the wider short-form merge gap.
        words = [
            {"word": "one", "start": 10.0, "end": 10.4},
            {"word": "two", "start": 10.45, "end": 10.8},
            {"word": "three", "start": 11.2, "end": 11.5},
        ]
        mix = _build_audio_mix_props(
            words, timeline_start_ms=10_000, duration_ms=2_000,
            merge_gap_ms=settings.short_audio_duck_merge_gap_ms,
        )
        self.assertEqual(mix["speech_ranges"], [{"start_ms": 0, "end_ms": 1500}])

    def test_build_short_props_uses_the_wider_merge_gap_setting(self) -> None:
        words = [
            {"word": "one", "start_ms": 0, "end_ms": 400},
            {"word": "two", "start_ms": 800, "end_ms": 1200},
        ]
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                path = build_short_props(
                    content_id="cid", language="en",
                    audio_file_path=f"{tmp}/audio.mp3",
                    short={
                        "short_index": 0, "start_ms": 0, "end_ms": 2000,
                        "sections": [{
                            "section_order": 0, "audio_start_ms": 0, "audio_end_ms": 2000,
                            "media_url": "cache/abc/one.jpg", "media_type": "image",
                            "effect": "slow_zoom", "color_grade": "neutral",
                            "visual_intent": "", "visual_type": "b-roll",
                            "transition_to_next": "cut",
                        }],
                        "part_label": "", "total_parts": 1,
                    },
                    karaoke_subtitles=[],
                    whisper_words=words,
                )
                props = json.loads(Path(path).read_text())
        # A 400ms gap is inside the short-form merge threshold (600ms
        # default) — both words collapse into one continuous speech_range.
        self.assertEqual(props["audio_mix"]["speech_ranges"], [{"start_ms": 0, "end_ms": 1200}])

    def test_build_main_props_keeps_the_narrower_long_form_merge_gap(self) -> None:
        # Same 400ms gap, but through the long-form (main) props builder —
        # it must stay split into two ranges under the unchanged 120ms
        # default, proving the wider gap is short-form-scoped only.
        words = [
            {"word": "one", "start_ms": 0, "end_ms": 400},
            {"word": "two", "start_ms": 800, "end_ms": 1200},
        ]
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                path = build_main_props(
                    content_id="cid", language="en",
                    audio_file_path=f"{tmp}/audio.mp3", duration_ms=2000,
                    sections=[{
                        "section_order": 0, "audio_start_ms": 0, "audio_end_ms": 2000,
                        "media_url": "cache/abc/one.jpg", "media_type": "image",
                        "effect": "slow_zoom", "color_grade": "neutral",
                        "visual_intent": "", "visual_type": "b-roll",
                        "transition_to_next": "cut",
                    }],
                    standard_subtitles=[], karaoke_subtitles=[],
                    whisper_words=words,
                )
                props = json.loads(Path(path).read_text())
        self.assertEqual(props["audio_mix"]["speech_ranges"], [
            {"start_ms": 0, "end_ms": 400},
            {"start_ms": 800, "end_ms": 1200},
        ])

    def test_remotion_component_uses_frame_volume_functions(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "remotion/src/components/AudioDesignTracks.tsx").read_text()
        self.assertIn("duckingGainAtFrame", source)
        self.assertIn("volume={(frame)", source)
        self.assertIn("crossfade_ms", source)


if __name__ == "__main__":
    unittest.main()
