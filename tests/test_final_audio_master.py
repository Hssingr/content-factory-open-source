"""Runtime proof for the final master loudness/true-peak pass (live-canary
fix, content 3ff882b4-6852-4e7e-a854-c638402b8273): every per-asset loudness
pass in this pipeline (narration, music, ambience, SFX) normalizes ONE asset
alone, before Remotion mixes it with the others. Directly measuring a real
rendered Short's audio (ffmpeg loudnorm analysis) showed true peak at
-0.64 dBTP — past the -1.0 dBTP ceiling every individual asset was
normalized to, because several already-near-ceiling layers can sum past any
one layer's own ceiling. `_apply_final_audio_master()` re-masters the
ACTUAL rendered, mixed file.

Uses REAL ffmpeg (a hard dependency of this codebase already, per
CLAUDE.md §10.3/§27.3) both to synthesize a deliberately over-loud test MP4
(video + audio, matching a real render's container shape) and to
independently re-measure the result via a second loudnorm analysis pass —
not a mock of the effect. No external/paid API is touched anywhere in this
file.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.modules.setdefault("fal_client", SimpleNamespace(SyncClient=None, FalClientError=Exception))

from app.agents.agent5_render.services.renderer import (
    _FINAL_MASTER_TARGET_TP,
    _apply_final_audio_master,
)


def _synthetic_render(path: Path, *, volume_db: float, duration: float = 3.0) -> None:
    """A real, small MP4 with a video stream and a deliberately loud audio
    stream — same container shape as a real Remotion render, cheap to
    generate."""
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"testsrc=duration={duration}:size=320x240:rate=10",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
            "-af", f"volume={volume_db}dB",
            # mpeg4, not libx264/h264: this environment's ffmpeg build has
            # H.264 encoding/decoding disabled entirely (license-minimal
            # build). Irrelevant to what's under test — production
            # _apply_final_audio_master() always stream-copies the video
            # track (-c:v copy) regardless of its codec; this fixture only
            # needs *some* real video stream alongside the audio.
            "-c:v", "mpeg4", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(path),
        ],
        check=True, capture_output=True,
    )


def _measure_true_peak_dbtp(path: Path) -> float:
    """Real, independent ffmpeg loudnorm measurement — not the code under test."""
    proc = subprocess.run(
        ["ffmpeg", "-i", str(path), "-af", "loudnorm=print_format=json", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    stderr = proc.stderr
    match = re.search(r"\{[^{}]*\"input_tp\"[^{}]*\}", stderr)
    assert match, f"loudnorm JSON block not found in ffmpeg stderr:\n{stderr[-2000:]}"
    return float(json.loads(match.group(0))["input_tp"])


def _has_stream(path: Path, stream_type: str) -> bool:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", stream_type,
         "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    return bool(proc.stdout.strip())


class FinalAudioMasterRuntimeProof(unittest.TestCase):
    def test_over_ceiling_render_is_brought_under_the_true_peak_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "en_main.mp4"
            # +20dB pushes true peak well past -1.0 dBTP — reproduces the
            # measured real-render condition (-0.64 dBTP) deterministically.
            _synthetic_render(output_path, volume_db=20.0)
            before_tp = _measure_true_peak_dbtp(output_path)
            self.assertGreater(before_tp, _FINAL_MASTER_TARGET_TP)

            _apply_final_audio_master(output_path, content_id="c1", language="en")

            after_tp = _measure_true_peak_dbtp(output_path)
            self.assertLessEqual(after_tp, _FINAL_MASTER_TARGET_TP + 0.3)

    def test_video_stream_is_never_re_encoded_stream_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "en_main.mp4"
            _synthetic_render(output_path, volume_db=20.0)
            before_size = output_path.stat().st_size

            _apply_final_audio_master(output_path, content_id="c1", language="en")

            self.assertTrue(_has_stream(output_path, "v"))
            self.assertTrue(_has_stream(output_path, "a"))
            # Stream-copied video should keep the file in the same ballpark
            # size, not blow up from a real re-encode of the video track.
            after_size = output_path.stat().st_size
            self.assertLess(after_size, before_size * 3)

    def test_already_compliant_render_is_left_functional(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "en_main.mp4"
            _synthetic_render(output_path, volume_db=-20.0)
            _apply_final_audio_master(output_path, content_id="c1", language="en")
            after_tp = _measure_true_peak_dbtp(output_path)
            self.assertLessEqual(after_tp, _FINAL_MASTER_TARGET_TP + 0.3)
            self.assertTrue(_has_stream(output_path, "v"))
            self.assertTrue(_has_stream(output_path, "a"))

    def test_ffmpeg_failure_leaves_original_file_untouched_never_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Not a real MP4 at all — ffmpeg will fail to even read it.
            output_path = Path(tmp) / "en_main.mp4"
            output_path.write_bytes(b"not actually a video file")
            original_bytes = output_path.read_bytes()

            # Must not raise — mastering failure is non-fatal to the render.
            _apply_final_audio_master(output_path, content_id="c1", language="en")

            self.assertEqual(output_path.read_bytes(), original_bytes)
            # No leftover temp artifact.
            leftovers = list(Path(tmp).glob(".*mastering.mp4"))
            self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
