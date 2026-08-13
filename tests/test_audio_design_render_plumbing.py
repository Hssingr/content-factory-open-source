"""Runtime proof for Phase 4 of code_report/elevenlabs_audio_design_roadmap.md
— render-layer plumbing for music/ambience/SFX props, proven end-to-end with
a hand-fed fixture (one hardcoded SFX cue, one hardcoded music bed) exactly
as the phase's own acceptance criteria describe.

Chain under test:
  caller-supplied {"path", ...} dicts
    -> app.agents.agent5_render.services.video._process_language()
    -> remotion_builder.build_main_props() / build_short_props()
    -> real persisted props JSON's "music"/"ambience"/"sfx_cues" keys

Mirrors tests/test_channel_watermark.py's structure and conventions exactly
— same MagicMock-db + patch.object pattern, same real (not mocked)
build_main_props()/build_short_props() calls writing a real JSON file to a
temp media_path. Only the paid/heavy boundaries are stubbed (the
Remotion/ffmpeg render call itself, and the subtitle builders).

What this file does NOT and cannot prove (CLAUDE.md §19.1/§19.4): a real
Remotion render actually producing an audible extra track in the output MP4
— that requires a live `npx remotion render` call, which this environment
is not permitted to run. The `tsc --noEmit` clean-compile proof for the
TypeScript side (remotion/src/types.ts, .../compositions/MainVideo.tsx,
.../compositions/Short.tsx, .../components/AudioDesignTracks.tsx) was run
separately, outside this test suite, per this codebase's established
Remotion verification method. A real render with a real hand-fed fixture,
manually reviewed for correct relative timing and audible tracks, remains
the operator's own step outside Claude Code.

No live external API calls anywhere (CLAUDE.md §19.1).
"""

from __future__ import annotations

import json
import sys
import unittest
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.modules.setdefault("fal_client", SimpleNamespace(SyncClient=None, FalClientError=Exception))
sys.modules.setdefault("elevenlabs", SimpleNamespace(ElevenLabs=object))
sys.modules.setdefault("elevenlabs.types", SimpleNamespace(VoiceSettings=object))
sys.modules.setdefault("openai", SimpleNamespace(OpenAI=object))

from app.config import settings
from app.agents.agent5_render.services import video as video_module
from app.agents.agent5_render.services.remotion_builder import (
    _assert_audio_cues_within_bounds,
    _build_ambience_props,
    _build_music_props,
    _build_sfx_cues_props,
    build_main_props,
    build_short_props,
)

# The hand-fed fixture the roadmap's Phase 4 acceptance criteria describe:
# "one hardcoded SFX cue, one hardcoded music bed".
FIXTURE_MUSIC = {"path": "cache/audio_design/content-x/music/beat.mp3", "volume": 0.4}
FIXTURE_AMBIENCE = {"path": "cache/audio_design/content-x/ambience/rain.mp3", "volume": 0.3}
FIXTURE_SFX_CUES = [
    {"path": "cache/audio_design/content-x/sfx/door.mp3", "start_ms": 1000, "duration_ms": 800, "volume": 0.9},
]


def _section(duration_ms: int) -> dict:
    return {
        "section_order": 0,
        "audio_start_ms": 0,
        "audio_end_ms": duration_ms,
        "media_url": "cache/abc/one.jpg",
        "media_type": "image",
        "effect": "slow_zoom",
        "color_grade": "neutral",
        "visual_intent": "",
        "visual_type": "b-roll",
        "transition_to_next": "cut",
    }


class BuildMusicPropsTest(unittest.TestCase):
    def test_none_returns_none(self) -> None:
        self.assertIsNone(_build_music_props(None))

    def test_empty_dict_returns_none(self) -> None:
        self.assertIsNone(_build_music_props({}))

    def test_no_path_returns_none(self) -> None:
        self.assertIsNone(_build_music_props({"volume": 0.5}))

    def test_full_dict_builds_props_block(self) -> None:
        result = _build_music_props(FIXTURE_MUSIC)
        self.assertEqual(result, {"src": FIXTURE_MUSIC["path"], "volume": 0.4})

    def test_missing_volume_defaults_to_full(self) -> None:
        result = _build_music_props({"path": "cache/x/music.mp3"})
        self.assertEqual(result["volume"], 1.0)


class BuildAmbiencePropsTest(unittest.TestCase):
    def test_none_returns_none(self) -> None:
        self.assertIsNone(_build_ambience_props(None))

    def test_no_path_returns_none(self) -> None:
        self.assertIsNone(_build_ambience_props({"volume": 0.5}))

    def test_full_dict_always_sets_loop_true(self) -> None:
        result = _build_ambience_props(FIXTURE_AMBIENCE)
        self.assertEqual(
            result,
            {"src": FIXTURE_AMBIENCE["path"], "volume": 0.3, "loop": True},
        )

    def test_loop_is_always_true_even_if_caller_dict_says_otherwise(self) -> None:
        """loop is never a caller choice — see the function's own docstring."""
        result = _build_ambience_props({"path": "cache/x/amb.mp3", "volume": 0.5, "loop": False})
        self.assertTrue(result["loop"])


class BuildSfxCuesPropsTest(unittest.TestCase):
    def test_none_returns_none(self) -> None:
        self.assertIsNone(_build_sfx_cues_props(None))

    def test_empty_list_returns_none_not_empty_list(self) -> None:
        """Same 'key omitted, never null/empty' convention as music/ambience/watermark."""
        self.assertIsNone(_build_sfx_cues_props([]))

    def test_full_list_builds_props_list(self) -> None:
        result = _build_sfx_cues_props(FIXTURE_SFX_CUES)
        self.assertEqual(
            result,
            [{
                "src": "cache/audio_design/content-x/sfx/door.mp3", "start_ms": 1000,
                "duration_ms": 800, "volume": 0.9,
                # Live-canary fix (prisoners/forgery counterfeiting review):
                # defaults to "impact" — the pre-existing flat duck strength
                # — when the caller-supplied cue dict carries no duck_class.
                "duck_class": "impact",
            }],
        )

    def test_multiple_cues_preserve_order(self) -> None:
        cues = [
            {"path": "cache/x/a.mp3", "start_ms": 0, "duration_ms": 500, "volume": 1.0},
            {"path": "cache/x/b.mp3", "start_ms": 2000, "duration_ms": 300, "volume": 0.5},
        ]
        result = _build_sfx_cues_props(cues)
        self.assertEqual([c["src"] for c in result], ["cache/x/a.mp3", "cache/x/b.mp3"])

    def test_missing_volume_defaults_to_full(self) -> None:
        result = _build_sfx_cues_props([{"path": "cache/x/a.mp3", "start_ms": 0, "duration_ms": 500}])
        self.assertEqual(result[0]["volume"], 1.0)


class AssertAudioCuesWithinBoundsTest(unittest.TestCase):
    def test_no_cues_is_a_no_op(self) -> None:
        _assert_audio_cues_within_bounds(duration_ms=9000, sfx_cues=None, context="t")
        _assert_audio_cues_within_bounds(duration_ms=9000, sfx_cues=[], context="t")

    def test_zero_duration_is_a_no_op(self) -> None:
        _assert_audio_cues_within_bounds(
            duration_ms=0, sfx_cues=[{"start_ms": 0, "duration_ms": 500}], context="t",
        )

    def test_cue_within_bounds_passes(self) -> None:
        _assert_audio_cues_within_bounds(
            duration_ms=9000,
            sfx_cues=[{"start_ms": 1000, "duration_ms": 800}],
            context="t",
        )

    def test_negative_start_raises(self) -> None:
        with self.assertRaises(ValueError):
            _assert_audio_cues_within_bounds(
                duration_ms=9000,
                sfx_cues=[{"start_ms": -100, "duration_ms": 500}],
                context="t",
            )

    def test_cue_extending_far_past_duration_raises(self) -> None:
        with self.assertRaises(ValueError):
            _assert_audio_cues_within_bounds(
                duration_ms=9000,
                sfx_cues=[{"start_ms": 8900, "duration_ms": 5000}],
                context="t",
            )

    def test_cue_ending_within_tolerance_of_duration_passes(self) -> None:
        # 9000 * 1.02 = 9180 — a cue ending at 9100 is within the 2% tolerance.
        _assert_audio_cues_within_bounds(
            duration_ms=9000,
            sfx_cues=[{"start_ms": 8000, "duration_ms": 1100}],
            context="t",
        )


class PropsBuildersEmitAudioDesignKeysTest(unittest.TestCase):
    """Real props builders, real JSON written to a temp media_path — mirrors
    tests/test_channel_watermark.py's TestPropsBuildersEmitWatermark."""

    def test_main_props_include_all_three_keys_when_supplied(self) -> None:
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                path = build_main_props(
                    content_id="cid", language="en",
                    audio_file_path=f"{tmp}/audio.mp3", duration_ms=9000,
                    sections=[_section(9000)],
                    standard_subtitles=[], karaoke_subtitles=[],
                    music=FIXTURE_MUSIC, ambience=FIXTURE_AMBIENCE, sfx_cues=FIXTURE_SFX_CUES,
                )
                props = json.loads(Path(path).read_text())
        self.assertEqual(props["music"], {"src": FIXTURE_MUSIC["path"], "volume": 0.4})
        self.assertEqual(props["ambience"], {"src": FIXTURE_AMBIENCE["path"], "volume": 0.3, "loop": True})
        self.assertEqual(len(props["sfx_cues"]), 1)
        self.assertEqual(props["sfx_cues"][0]["src"], FIXTURE_SFX_CUES[0]["path"])

    def test_main_props_omit_all_three_keys_when_not_supplied(self) -> None:
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                path = build_main_props(
                    content_id="cid", language="en",
                    audio_file_path=f"{tmp}/audio.mp3", duration_ms=9000,
                    sections=[_section(9000)],
                    standard_subtitles=[], karaoke_subtitles=[],
                )
                props = json.loads(Path(path).read_text())
        self.assertNotIn("music", props)
        self.assertNotIn("ambience", props)
        self.assertNotIn("sfx_cues", props)

    def test_short_props_include_all_three_keys_when_supplied(self) -> None:
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                path = build_short_props(
                    content_id="cid", language="en",
                    audio_file_path=f"{tmp}/audio.mp3",
                    short={"short_index": 0, "start_ms": 0, "end_ms": 9000,
                           "sections": [_section(9000)], "part_label": "",
                           "total_parts": 1},
                    karaoke_subtitles=[],
                    music=FIXTURE_MUSIC, ambience=FIXTURE_AMBIENCE, sfx_cues=FIXTURE_SFX_CUES,
                )
                props = json.loads(Path(path).read_text())
        self.assertEqual(props["music"]["src"], FIXTURE_MUSIC["path"])
        self.assertEqual(props["ambience"]["src"], FIXTURE_AMBIENCE["path"])
        self.assertEqual(len(props["sfx_cues"]), 1)

    def test_short_props_omit_all_three_keys_when_not_supplied(self) -> None:
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                path = build_short_props(
                    content_id="cid", language="en",
                    audio_file_path=f"{tmp}/audio.mp3",
                    short={"short_index": 0, "start_ms": 0, "end_ms": 9000,
                           "sections": [_section(9000)], "part_label": "",
                           "total_parts": 1},
                    karaoke_subtitles=[],
                )
                props = json.loads(Path(path).read_text())
        self.assertNotIn("music", props)
        self.assertNotIn("ambience", props)
        self.assertNotIn("sfx_cues", props)

    def test_main_props_raise_when_sfx_cue_extends_past_duration(self) -> None:
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                with self.assertRaises(ValueError):
                    build_main_props(
                        content_id="cid", language="en",
                        audio_file_path=f"{tmp}/audio.mp3", duration_ms=9000,
                        sections=[_section(9000)],
                        standard_subtitles=[], karaoke_subtitles=[],
                        sfx_cues=[{"path": "cache/x/a.mp3", "start_ms": 8000, "duration_ms": 5000, "volume": 1.0}],
                    )


class ProcessLanguageForwardsAudioDesignCuesTest(unittest.TestCase):
    """Wiring proof, same pattern as test_channel_watermark.py's
    TestProcessLanguageForwardsChannelWatermark — build_main_props()/
    build_short_props() run for REAL; only the Remotion/ffmpeg render call
    and the subtitle builders are stubbed."""

    def _run_process_language(self, *, is_short_episode: bool, tmp: str) -> dict:
        content_id = uuid.uuid4()
        cid_str = str(content_id)
        db = MagicMock()
        db.query.return_value.filter.return_value.first.return_value = None  # not yet rendered

        script = SimpleNamespace(voice_script="Some narration.")
        audio = SimpleNamespace(
            duration_ms=9000,
            whisper_transcript=[{"word": "hi", "start": 0.0, "end": 0.5}],
            file_path=f"{tmp}/audio/en.mp3",
        )
        channel = SimpleNamespace(id=uuid.uuid4(), logo_watermark_path=None)

        if is_short_episode:
            props_path = Path(tmp) / "remotion_props" / f"{cid_str}_en_short_0.json"
        else:
            props_path = Path(tmp) / "remotion_props" / f"{cid_str}_en_main.json"

        standard_caption = [{"text": "hi", "start_ms": 0, "end_ms": 9000}]

        with (
            patch.object(video_module.settings, "media_path", tmp),
            patch.object(video_module, "build_standard_subtitles", return_value=standard_caption),
            patch.object(video_module, "build_karaoke_subtitles", return_value=[]),
            patch.object(video_module, "_run_renders", return_value=None),
            patch.object(video_module, "_run_short_render", return_value={"file_path": "x.mp4"}),
        ):
            ok = video_module._process_language(
                content_id=content_id, language="en", script=script,
                audio=audio, beats=[_section(9000)], channel=channel,
                karaoke_color="#fff", db=db, is_short_episode=is_short_episode,
                short_order=0 if is_short_episode else None,
                short_total_parts=1 if is_short_episode else None,
                music=FIXTURE_MUSIC, ambience=FIXTURE_AMBIENCE, sfx_cues=FIXTURE_SFX_CUES,
            )

        self.assertTrue(ok)
        self.assertTrue(props_path.is_file())
        return json.loads(props_path.read_text())

    def test_main_render_persists_hand_fed_fixture(self) -> None:
        with TemporaryDirectory() as tmp:
            props = self._run_process_language(is_short_episode=False, tmp=tmp)
        self.assertEqual(props["music"]["src"], FIXTURE_MUSIC["path"])
        self.assertEqual(props["ambience"]["src"], FIXTURE_AMBIENCE["path"])
        self.assertTrue(props["ambience"]["loop"])
        self.assertEqual(props["sfx_cues"][0]["src"], FIXTURE_SFX_CUES[0]["path"])
        self.assertEqual(props["sfx_cues"][0]["start_ms"], 1000)
        self.assertEqual(props["sfx_cues"][0]["duration_ms"], 800)

    def test_short_render_persists_hand_fed_fixture(self) -> None:
        with TemporaryDirectory() as tmp:
            props = self._run_process_language(is_short_episode=True, tmp=tmp)
        self.assertEqual(props["music"]["src"], FIXTURE_MUSIC["path"])
        self.assertEqual(props["ambience"]["src"], FIXTURE_AMBIENCE["path"])
        self.assertEqual(props["sfx_cues"][0]["src"], FIXTURE_SFX_CUES[0]["path"])

    def test_no_cues_supplied_still_renders_with_keys_omitted(self) -> None:
        """The zero-behavior-change proof: every existing production call
        site (which passes no music/ambience/sfx_cues at all) still renders
        successfully with those three keys simply absent."""
        content_id = uuid.uuid4()
        cid_str = str(content_id)
        with TemporaryDirectory() as tmp:
            db = MagicMock()
            db.query.return_value.filter.return_value.first.return_value = None
            script = SimpleNamespace(voice_script="Some narration.")
            audio = SimpleNamespace(
                duration_ms=9000,
                whisper_transcript=[{"word": "hi", "start": 0.0, "end": 0.5}],
                file_path=f"{tmp}/audio/en.mp3",
            )
            channel = SimpleNamespace(id=uuid.uuid4(), logo_watermark_path=None)
            props_path = Path(tmp) / "remotion_props" / f"{cid_str}_en_main.json"
            standard_caption = [{"text": "hi", "start_ms": 0, "end_ms": 9000}]

            with (
                patch.object(video_module.settings, "media_path", tmp),
                patch.object(video_module, "build_standard_subtitles", return_value=standard_caption),
                patch.object(video_module, "build_karaoke_subtitles", return_value=[]),
                patch.object(video_module, "_run_renders", return_value=None),
            ):
                ok = video_module._process_language(
                    content_id=content_id, language="en", script=script,
                    audio=audio, beats=[_section(9000)], channel=channel,
                    karaoke_color="#fff", db=db,
                )
            self.assertTrue(ok)
            props = json.loads(props_path.read_text())
        self.assertNotIn("music", props)
        self.assertNotIn("ambience", props)
        self.assertNotIn("sfx_cues", props)


if __name__ == "__main__":
    unittest.main()
