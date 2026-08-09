"""Runtime proof for the TikTok short-native pacing pass (operator request,
2026-08-09): Shorts (Solo Shorts and child-of-parent Shorts alike) should
feel fast, energetic, and continuous, while parent long-form narration and
visual pacing stay completely unaffected.

Covers the narration (Agent 3 TTS) side of the pass:
  - reveal-pause insertion cap is lower for is_short_episode=True and driven
    by settings.short_audio_max_reveal_pause_insertions, not a hardcoded 10
  - blank lines/paragraph breaks are flattened before a Short reaches TTS
  - interior-silence compression uses the tighter short-specific ceilings
    (real ffmpeg — synthesizes audio with a known silence gap and
    independently re-measures the result, never mocks the effect)
  - narration speed is multiplied by settings.short_tts_speed_multiplier for
    every TTS model that exposes real speed control (ElevenLabs non-v3,
    Cartesia sonic-3/3.5 generation_config), is left untouched for eleven_v3
    (no numeric speed control exists), and steps Cartesia sonic-2's legacy
    string-enum speed up one tier instead

Visual (Agent 4 storyboard) hook-window/hold-cap coverage lives in
tests/test_parent_visual_hold_cap.py; this file does not duplicate it.

Per CLAUDE.md §19.1: no live API calls. Real ffmpeg is used for the audio
tests (matching tests/test_tier1_audio_continuity.py's convention); only the
paid Cartesia/ElevenLabs SDK imports are stubbed.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.modules.setdefault("elevenlabs", SimpleNamespace(ElevenLabs=object))
sys.modules.setdefault("elevenlabs.types", SimpleNamespace(VoiceSettings=object))
sys.modules.setdefault("elevenlabs.core", SimpleNamespace(ApiError=Exception))

from app.agents.agent3_audio.services import tts
from app.config import settings


def _make_pattern_mp3(segments: list[tuple[str, float]], freq: float = 440.0) -> bytes:
    """Build a real MP3 from a (kind, seconds) pattern: kind is 'tone' or 'silence'."""
    parts = []
    for kind, secs in segments:
        if kind == "tone":
            parts.append(f"sine=frequency={freq}:duration={secs}")
        else:
            parts.append(f"anullsrc=r=44100:cl=mono,atrim=duration={secs}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pattern.mp3"
        inputs: list[str] = []
        filters: list[str] = []
        for i, expr in enumerate(parts):
            inputs += ["-f", "lavfi", "-i", expr.split(",")[0]]
            if expr.startswith("anullsrc"):
                filters.append(f"[{i}:a]atrim=duration={segments[i][1]}[s{i}]")
            else:
                filters.append(f"[{i}:a]acopy[s{i}]")
        concat_in = "".join(f"[s{i}]" for i in range(len(parts)))
        filter_complex = ";".join(filters) + f";{concat_in}concat=n={len(parts)}:v=0:a=1[out]"
        subprocess.run(
            ["ffmpeg", "-y", *inputs, "-filter_complex", filter_complex,
             "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "192k", str(path)],
            check=True, capture_output=True,
        )
        return path.read_bytes()


def _duration_s(mp3_bytes: bytes) -> float:
    return tts._measure_mp3_bytes_duration_ms(mp3_bytes) / 1000.0


class RevealPauseCapTest(unittest.TestCase):
    """_apply_pacing_markers()'s Short pause budget is settings-driven.

    _REVEAL_SENTENCE_RE only treats a sentence as a *candidate* when it opens
    with one of a fixed set of phrases (That/Then/.../The truth/It turned
    out/...); _is_reveal_beat_sentence() then requires a combined evidence
    score >= 2 from four keyword categories. Every sentence below is crafted
    to satisfy both, so each is one real, countable insertion opportunity.
    """

    _TEXT = (
        "He found the letter. That truth was a lie all along. "
        "She discovered the tape. Then the recording proved the door had been "
        "locked from the outside. They uncovered the file. The truth was that "
        "the photo had already vanished. He recognized the voice. It turned "
        "out the body had been hidden inside the house the whole time."
    )

    def test_short_episode_uses_configured_cap(self):
        with patch.object(settings, "short_audio_max_reveal_pause_insertions", 1):
            out = tts._apply_pacing_markers(
                self._TEXT, tone="neutral", tts_model="sonic-2", is_short_episode=True,
            )
        self.assertEqual(out.count("..."), 1)

    def test_short_episode_cap_of_zero_disables_insertion(self):
        with patch.object(settings, "short_audio_max_reveal_pause_insertions", 0):
            out = tts._apply_pacing_markers(
                self._TEXT, tone="neutral", tts_model="sonic-2", is_short_episode=True,
            )
        self.assertEqual(out.count("..."), 0)

    def test_long_form_cap_is_unaffected_by_short_setting(self):
        with patch.object(settings, "short_audio_max_reveal_pause_insertions", 0):
            out = tts._apply_pacing_markers(
                self._TEXT, tone="neutral", tts_model="sonic-2", is_short_episode=False,
            )
        # Long-form still uses the untouched module constant (6), not the
        # short-episode setting — this text has 4 qualifying reveal sentences.
        self.assertEqual(out.count("..."), 4)


class BlankLineFlattenTest(unittest.TestCase):
    """prepare_script_for_tts() flattens paragraph breaks for Shorts.

    Note: step 3 of prepare_script_for_tts (the long-sentence splitter) joins
    every sentence back together with a single ASCII space regardless of
    shape, so no newline of any kind survives into the FINAL prepared text
    for long-form content either — this was already true before this change.
    The short-only flatten step added here is therefore a defense-in-depth/
    documentation measure (guards against a future change to the sentence
    splitter re-exposing blank-line pauses for Shorts specifically), not an
    observable change to prepare_script_for_tts()'s long-form output. What
    this test proves is that the new step exists, is short-episode-scoped in
    the source, and does not corrupt content when it runs.
    """

    _SCRIPT = "He opened the door.\n\nInside, the room was empty.\nNothing moved."

    def test_short_episode_has_no_newlines_reaching_normalization(self):
        prepared = tts.prepare_script_for_tts(
            self._SCRIPT, "en", "neutral", tts_model="sonic-2", is_short_episode=True,
        )
        self.assertNotIn("\n", prepared)
        self.assertIn("He opened the door.", prepared)
        self.assertIn("Nothing moved.", prepared)

    def test_flatten_step_is_scoped_to_is_short_episode_in_source(self):
        import inspect
        source = inspect.getsource(tts.prepare_script_for_tts)
        idx = source.index("_ANY_NEWLINE_RUN_RE")
        guard_window = source[max(0, idx - 120):idx]
        self.assertIn("if is_short_episode:", guard_window)


class CompressInteriorSilenceShapeAwareTest(unittest.TestCase):
    """_compress_interior_silence() uses the tighter Short ceilings."""

    def test_short_episode_cap_is_tighter_than_long_form(self):
        blob = _make_pattern_mp3([("tone", 1.0), ("silence", 2.0), ("tone", 1.0)])
        long_form_out = tts._compress_interior_silence(blob, is_short_episode=False)
        short_out = tts._compress_interior_silence(blob, is_short_episode=True)
        self.assertLess(_duration_s(short_out), _duration_s(long_form_out))
        # Short output should land near its own (350ms) cap, not the long-form one.
        self.assertAlmostEqual(
            _duration_s(short_out) - 2.0,
            settings.short_audio_max_interior_silence_ms / 1000.0,
            delta=0.25,
        )

    def test_short_episode_respects_configured_cap_value(self):
        # Three gaps: the two longest get the "dramatic" allowance regardless
        # of the ordinary cap, so use the third (smallest) gap to isolate the
        # ordinary-cap behavior — mirrors
        # test_tier1_audio_continuity.py's test_third_longest_silence_keeps_normal_cap.
        blob = _make_pattern_mp3([
            ("tone", 1.0), ("silence", 1.5),
            ("tone", 1.0), ("silence", 2.0),
            ("tone", 1.0), ("silence", 1.2),
            ("tone", 1.0),
        ])
        with patch.object(settings, "short_audio_max_interior_silence_ms", 350):
            out_default = tts._compress_interior_silence(blob, is_short_episode=True)
        with patch.object(settings, "short_audio_max_interior_silence_ms", 100):
            out_tighter = tts._compress_interior_silence(blob, is_short_episode=True)
        self.assertLess(_duration_s(out_tighter), _duration_s(out_default))


class SpeedMultiplierTest(unittest.TestCase):
    """ElevenLabs/Cartesia speed resolution honors settings.short_tts_speed_multiplier."""

    def _voice(self, **overrides):
        base = dict(
            tts_model="eleven_multilingual_v2",
            emotion="neutral",
            speed_profile="normal",
            speed_override=None,
            stability_override=None,
            similarity_override=None,
            style_override=None,
            use_speaker_boost=True,
            v3_stability_preset=None,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_elevenlabs_non_v3_gets_multiplier(self):
        with patch.object(settings, "short_tts_speed_multiplier", 1.10):
            baseline = tts._resolve_voice_settings(self._voice())
            boosted = tts._resolve_voice_settings(self._voice(), is_short_episode=True)
        self.assertAlmostEqual(boosted["speed"], min(1.2, baseline["speed"] * 1.10), places=6)
        self.assertGreater(boosted["speed"], baseline["speed"])

    def test_eleven_v3_speed_is_never_boosted(self):
        with patch.object(settings, "short_tts_speed_multiplier", 1.10):
            baseline = tts._resolve_voice_settings(self._voice(tts_model="eleven_v3"))
            boosted = tts._resolve_voice_settings(
                self._voice(tts_model="eleven_v3"), is_short_episode=True,
            )
        self.assertEqual(boosted["speed"], baseline["speed"])

    def test_multiplier_disabled_at_1_0_is_a_no_op(self):
        with patch.object(settings, "short_tts_speed_multiplier", 1.0):
            baseline = tts._resolve_voice_settings(self._voice())
            boosted = tts._resolve_voice_settings(self._voice(), is_short_episode=True)
        self.assertAlmostEqual(boosted["speed"], baseline["speed"], places=6)

    def test_cartesia_generation_config_speed_gets_multiplier(self):
        cv = self._voice(tts_model="sonic-3.5", speed_override=None)
        with patch.object(settings, "short_tts_speed_multiplier", 1.10):
            baseline = tts._resolve_cartesia_numeric_speed(cv, "normal")
            boosted = tts._resolve_cartesia_numeric_speed(cv, "normal", is_short_episode=True)
        self.assertAlmostEqual(boosted, min(tts._CARTESIA_NUMERIC_SPEED_MAX, baseline * 1.10), places=6)

    def test_cartesia_legacy_speed_steps_up_one_tier(self):
        cv = self._voice(tts_model="sonic-2")
        with patch.object(settings, "short_tts_speed_multiplier", 1.10):
            long_form_kwargs = tts._build_cartesia_tts_kwargs(
                tts_model="sonic-2", transcript="hi", voice_id="v1",
                channel_voice=cv, emotion="neutral", speed_profile="normal",
            )
            short_kwargs = tts._build_cartesia_tts_kwargs(
                tts_model="sonic-2", transcript="hi", voice_id="v1",
                channel_voice=cv, emotion="neutral", speed_profile="normal",
                is_short_episode=True,
            )
        self.assertEqual(long_form_kwargs["_experimental_voice_controls"]["speed"], "normal")
        self.assertEqual(short_kwargs["_experimental_voice_controls"]["speed"], "fast")

    def test_cartesia_legacy_speed_unaffected_when_multiplier_disabled(self):
        cv = self._voice(tts_model="sonic-2")
        with patch.object(settings, "short_tts_speed_multiplier", 1.0):
            short_kwargs = tts._build_cartesia_tts_kwargs(
                tts_model="sonic-2", transcript="hi", voice_id="v1",
                channel_voice=cv, emotion="neutral", speed_profile="normal",
                is_short_episode=True,
            )
        self.assertEqual(short_kwargs["_experimental_voice_controls"]["speed"], "normal")


if __name__ == "__main__":
    unittest.main()
