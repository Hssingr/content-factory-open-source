"""Runtime proof for the channel logo watermark render wiring
(CLAUDE.md §8.9) — Task 5 of the logo/watermark session.

Chain under test:
  Channel.logo_watermark_path
    -> app.agents.agent5_render.services.video._process_language()
    -> remotion_builder.build_main_props() / build_short_props()
    -> real persisted props JSON's "watermark" key

Only the paid/heavy boundaries are stubbed (the Remotion/ffmpeg render call
itself, and the subtitle builders — already proven wired correctly by
test_caption_proper_nouns_wiring.py). `build_main_props()`/
`build_short_props()` themselves run for real and write a real JSON file to
a temp media_path, matching the existing convention in
test_subtitles_only_rendering.py and test_caption_proper_nouns_wiring.py.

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
    _build_watermark_props,
    build_main_props,
    build_short_props,
)


class TestBuildWatermarkProps(unittest.TestCase):
    def test_none_path_returns_none(self):
        self.assertIsNone(_build_watermark_props(None))
        self.assertIsNone(_build_watermark_props(""))

    def test_path_builds_full_block_from_settings_default(self):
        result = _build_watermark_props("channels/abc/logo/watermark.png")
        self.assertEqual(
            result,
            {
                "src": "channels/abc/logo/watermark.png",
                "opacity": settings.channel_watermark_opacity,
                "width_pct": settings.channel_watermark_width_pct,
                "corner": "bottom_right",
            },
        )

    def test_explicit_opacity_overrides_settings_default(self):
        result = _build_watermark_props("channels/abc/logo/watermark.png", 0.2)
        self.assertEqual(result["opacity"], 0.2)
        self.assertNotEqual(0.2, settings.channel_watermark_opacity)


class TestPropsBuildersEmitWatermark(unittest.TestCase):
    """Mirrors test_subtitles_only_rendering.py's TestPropsEmitNoTextFields —
    real props builders, real JSON written to a temp media_path."""

    def _section(self, duration_ms: int) -> dict:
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

    def test_main_props_include_watermark_when_channel_has_logo(self):
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                path = build_main_props(
                    content_id="cid", language="en",
                    audio_file_path=f"{tmp}/audio.mp3", duration_ms=9000,
                    sections=[self._section(9000)],
                    standard_subtitles=[], karaoke_subtitles=[],
                    watermark_path="channels/cid/logo/watermark.png",
                )
                props = json.loads(Path(path).read_text())
        self.assertEqual(
            props["watermark"],
            {
                "src": "channels/cid/logo/watermark.png",
                "opacity": settings.channel_watermark_opacity,
                "width_pct": settings.channel_watermark_width_pct,
                "corner": "bottom_right",
            },
        )

    def test_main_props_use_explicit_channel_opacity(self):
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                path = build_main_props(
                    content_id="cid", language="en",
                    audio_file_path=f"{tmp}/audio.mp3", duration_ms=9000,
                    sections=[self._section(9000)],
                    standard_subtitles=[], karaoke_subtitles=[],
                    watermark_path="channels/cid/logo/watermark.png",
                    watermark_opacity=0.15,
                )
                props = json.loads(Path(path).read_text())
        self.assertEqual(props["watermark"]["opacity"], 0.15)

    def test_main_props_omit_watermark_when_channel_has_none(self):
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                path = build_main_props(
                    content_id="cid", language="en",
                    audio_file_path=f"{tmp}/audio.mp3", duration_ms=9000,
                    sections=[self._section(9000)],
                    standard_subtitles=[], karaoke_subtitles=[],
                )
                props = json.loads(Path(path).read_text())
        self.assertNotIn("watermark", props)

    def test_short_props_include_watermark_when_channel_has_logo(self):
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                path = build_short_props(
                    content_id="cid", language="en",
                    audio_file_path=f"{tmp}/audio.mp3",
                    short={"short_index": 0, "start_ms": 0, "end_ms": 9000,
                           "sections": [self._section(9000)], "part_label": "",
                           "total_parts": 1},
                    karaoke_subtitles=[],
                    watermark_path="channels/cid/logo/watermark.png",
                )
                props = json.loads(Path(path).read_text())
        self.assertEqual(props["watermark"]["src"], "channels/cid/logo/watermark.png")
        self.assertEqual(props["watermark"]["corner"], "bottom_right")

    def test_short_props_use_explicit_channel_opacity(self):
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                path = build_short_props(
                    content_id="cid", language="en",
                    audio_file_path=f"{tmp}/audio.mp3",
                    short={"short_index": 0, "start_ms": 0, "end_ms": 9000,
                           "sections": [self._section(9000)], "part_label": "",
                           "total_parts": 1},
                    karaoke_subtitles=[],
                    watermark_path="channels/cid/logo/watermark.png",
                    watermark_opacity=0.9,
                )
                props = json.loads(Path(path).read_text())
        self.assertEqual(props["watermark"]["opacity"], 0.9)

    def test_short_props_omit_watermark_when_channel_has_none(self):
        with TemporaryDirectory() as tmp:
            with patch.object(settings, "media_path", tmp):
                path = build_short_props(
                    content_id="cid", language="en",
                    audio_file_path=f"{tmp}/audio.mp3",
                    short={"short_index": 0, "start_ms": 0, "end_ms": 9000,
                           "sections": [self._section(9000)], "part_label": "",
                           "total_parts": 1},
                    karaoke_subtitles=[],
                )
                props = json.loads(Path(path).read_text())
        self.assertNotIn("watermark", props)


class TestProcessLanguageForwardsChannelWatermark(unittest.TestCase):
    """Wiring proof, same MagicMock-db + patch.object pattern as
    test_caption_proper_nouns_wiring.py's ProcessLanguagePassesScript...
    test — but here `build_main_props`/`build_short_props` run for REAL
    (only the Remotion/ffmpeg render call and the subtitle builders are
    stubbed), so this proves the real persisted JSON file, not a mocked
    call's kwargs."""

    def _beat(self, duration_ms: int) -> dict:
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

    def _run_process_language(
        self, *, is_short_episode: bool, watermark_path, tmp: str, channel_opacity=None,
    ):
        content_id = uuid.uuid4()
        cid_str = str(content_id)
        db = MagicMock()
        db.query.return_value.filter.return_value.first.return_value = None  # not yet rendered

        script = SimpleNamespace(voice_script="Some narration.")
        # Non-empty transcript: real Shorts require captions
        # (empty_whisper_transcript_short blocker, CLAUDE.md §11A.4) — kept
        # non-empty for the main-video case too so both paths share one
        # fixture and one set of mocked subtitle builders below.
        audio = SimpleNamespace(
            duration_ms=9000,
            whisper_transcript=[{"word": "hi", "start": 0.0, "end": 0.5}],
            file_path=f"{tmp}/audio/en.mp3",
        )
        channel_kwargs = {"id": uuid.uuid4(), "logo_watermark_path": watermark_path}
        if channel_opacity is not None:
            channel_kwargs["watermark_opacity"] = channel_opacity
        channel = SimpleNamespace(**channel_kwargs)

        # build_main_props()/build_short_props() run for real (not mocked) —
        # only the subtitle builders and the Remotion/ffmpeg render call are
        # stubbed. The real props JSON file lands at this predictable path
        # (remotion_builder.py's own naming convention).
        if is_short_episode:
            props_path = Path(tmp) / "remotion_props" / f"{cid_str}_en_short_0.json"
        else:
            props_path = Path(tmp) / "remotion_props" / f"{cid_str}_en_main.json"

        # Non-empty caption spanning the whole duration — avoids the
        # no_captions blocker (a real transcript exists, so an empty
        # caption build would otherwise look like a caption-building
        # failure) and gives build_main_props()'s/build_short_props()'s own
        # _assert_timeline_alignment() a caption end that matches duration_ms.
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
                audio=audio, beats=[self._beat(9000)], channel=channel,
                karaoke_color="#fff", db=db, is_short_episode=is_short_episode,
                short_order=0 if is_short_episode else None,
                short_total_parts=1 if is_short_episode else None,
            )

        self.assertTrue(ok)
        self.assertTrue(props_path.is_file())
        return json.loads(props_path.read_text())

    def test_main_render_persists_channel_watermark(self):
        with TemporaryDirectory() as tmp:
            props = self._run_process_language(
                is_short_episode=False,
                watermark_path="channels/xyz/logo/watermark.png",
                tmp=tmp,
            )
        self.assertEqual(props["watermark"]["src"], "channels/xyz/logo/watermark.png")
        self.assertEqual(props["watermark"]["opacity"], settings.channel_watermark_opacity)

    def test_main_render_uses_channels_own_opacity_not_the_global_default(self):
        with TemporaryDirectory() as tmp:
            props = self._run_process_language(
                is_short_episode=False,
                watermark_path="channels/xyz/logo/watermark.png",
                tmp=tmp,
                channel_opacity=0.1,
            )
        self.assertEqual(props["watermark"]["opacity"], 0.1)
        self.assertNotEqual(0.1, settings.channel_watermark_opacity)

    def test_short_render_uses_channels_own_opacity_not_the_global_default(self):
        with TemporaryDirectory() as tmp:
            props = self._run_process_language(
                is_short_episode=True,
                watermark_path="channels/xyz/logo/watermark.png",
                tmp=tmp,
                channel_opacity=0.95,
            )
        self.assertEqual(props["watermark"]["opacity"], 0.95)

    def test_main_render_omits_watermark_for_channel_without_logo(self):
        with TemporaryDirectory() as tmp:
            props = self._run_process_language(
                is_short_episode=False, watermark_path=None, tmp=tmp,
            )
        self.assertNotIn("watermark", props)

    def test_short_render_persists_channel_watermark(self):
        with TemporaryDirectory() as tmp:
            props = self._run_process_language(
                is_short_episode=True,
                watermark_path="channels/xyz/logo/watermark.png",
                tmp=tmp,
            )
        self.assertEqual(props["watermark"]["src"], "channels/xyz/logo/watermark.png")

    def test_short_render_omits_watermark_for_channel_without_logo(self):
        with TemporaryDirectory() as tmp:
            props = self._run_process_language(
                is_short_episode=True, watermark_path=None, tmp=tmp,
            )
        self.assertNotIn("watermark", props)


if __name__ == "__main__":
    unittest.main()
