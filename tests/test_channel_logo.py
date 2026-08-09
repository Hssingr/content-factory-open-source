"""Runtime proof for the channel logo + derived watermark feature
(CLAUDE.md §8.9) — Tasks 2 and 3 of the logo/watermark session.

Only the paid fal.ai boundary (``app.services.flux_client.generate_beat_image``)
is stubbed. Watermark derivation is pure PIL — no stubbing needed at all.
Every other function (prompt building, candidate validation/normalization,
accept promotion, upload validation, clearing, serving) runs for real
against a real temp filesystem. No live external API calls anywhere
(CLAUDE.md §19.1).
"""

from __future__ import annotations

import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from app.agents.agent1_setup.services import channel_logo
from app.models import Channel


class _FakeDb:
    """Only ``commit()`` is called by channel_logo's writers — mirrors the
    minimal fake-DB convention used throughout this repo's other agent
    tests (e.g. tests/test_agent6_thumbnail_base_image.py)."""

    def commit(self) -> None:
        pass


def _channel(**overrides) -> Channel:
    defaults = dict(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        name="Ancient Battles Daily",
        description="Deep dives into famous historical military campaigns.",
        niche="ancient military history",
        tone="dramatic",
        active=False,
    )
    defaults.update(overrides)
    return Channel(**defaults)


def _save_rgba(path: Path, size=(64, 64)) -> None:
    """A logo with a real alpha silhouette: a red block covering the
    center half of the image (fully opaque) on a fully transparent
    background — scales with `size` so this stays valid for small sizes."""
    width, height = size
    x0, x1 = width // 4, (3 * width) // 4
    y0, y1 = height // 4, (3 * height) // 4
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    for y in range(y0, y1):
        for x in range(x0, x1):
            img.putpixel((x, y), (200, 30, 30, 255))
    img.save(path, format="PNG")


def _save_opaque_dark_on_light(path: Path, size=(64, 64)) -> None:
    """A logo with no alpha channel: a light background with a dark mark —
    the common real-world case _NO_ALPHA_LUMINANCE_THRESHOLD assumes."""
    img = Image.new("RGB", size, (250, 250, 250))
    for y in range(16, 48):
        for x in range(16, 48):
            img.putpixel((x, y), (10, 10, 10))
    img.save(path, format="PNG")


def _png_bytes(size=(64, 64), color=(255, 0, 0, 255)) -> bytes:
    import io
    buf = io.BytesIO()
    Image.new("RGBA", size, color).save(buf, format="PNG")
    return buf.getvalue()


class TestDeriveWatermark(unittest.TestCase):
    def test_alpha_input_keeps_silhouette_recolors_white(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.png"
            dest = Path(tmp) / "watermark.png"
            _save_rgba(source)

            channel_logo.derive_watermark(source, dest)

            with Image.open(dest) as out:
                self.assertEqual(out.mode, "RGBA")
                # Inside the opaque red block: white, fully opaque.
                r, g, b, a = out.getpixel((32, 32))
                self.assertEqual((r, g, b), (255, 255, 255))
                self.assertEqual(a, 255)
                # Outside the block: still transparent (silhouette preserved).
                _, _, _, a_bg = out.getpixel((2, 2))
                self.assertEqual(a_bg, 0)

    def test_no_alpha_input_thresholds_correctly(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.png"
            dest = Path(tmp) / "watermark.png"
            _save_opaque_dark_on_light(source)

            channel_logo.derive_watermark(source, dest)

            with Image.open(dest) as out:
                self.assertEqual(out.mode, "RGBA")
                # Dark mark region -> opaque white.
                r, g, b, a = out.getpixel((32, 32))
                self.assertEqual((r, g, b), (255, 255, 255))
                self.assertEqual(a, 255)
                # Light background region -> transparent.
                _, _, _, a_bg = out.getpixel((2, 2))
                self.assertEqual(a_bg, 0)

    def test_output_is_rgba_white_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.png"
            dest = Path(tmp) / "watermark.png"
            _save_rgba(source)

            channel_logo.derive_watermark(source, dest)

            with Image.open(dest) as out:
                self.assertEqual(out.mode, "RGBA")
                for pixel in out.getdata():
                    r, g, b, a = pixel
                    if a > 0:
                        self.assertEqual((r, g, b), (255, 255, 255))

    def test_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.png"
            dest1 = Path(tmp) / "watermark1.png"
            dest2 = Path(tmp) / "watermark2.png"
            _save_rgba(source)

            channel_logo.derive_watermark(source, dest1)
            channel_logo.derive_watermark(source, dest2)

            with Image.open(dest1) as out1, Image.open(dest2) as out2:
                self.assertEqual(list(out1.getdata()), list(out2.getdata()))

    def test_normalizes_to_max_dimension_without_upscaling(self):
        with tempfile.TemporaryDirectory() as tmp:
            big_source = Path(tmp) / "big.png"
            small_source = Path(tmp) / "small.png"
            _save_rgba(big_source, size=(1200, 800))
            _save_rgba(small_source, size=(40, 40))

            big_dest = Path(tmp) / "big_watermark.png"
            small_dest = Path(tmp) / "small_watermark.png"
            channel_logo.derive_watermark(big_source, big_dest)
            channel_logo.derive_watermark(small_source, small_dest)

            with Image.open(big_dest) as out:
                self.assertLessEqual(max(out.size), channel_logo._WATERMARK_MAX_DIMENSION)
                # Aspect preserved (1200x800 -> 3:2).
                self.assertAlmostEqual(out.size[0] / out.size[1], 1200 / 800, places=2)
            with Image.open(small_dest) as out:
                # Never upscaled — a 40x40 source stays 40x40.
                self.assertEqual(out.size, (40, 40))


class TestGenerateLogoCandidate(unittest.TestCase):
    def test_success_writes_candidate_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            with patch.object(channel_logo.settings, "media_path", tmp):
                raw_dir = Path(tmp) / "cache" / f"channel_logo_{channel.id}"
                raw_dir.mkdir(parents=True)
                raw_path = raw_dir / "candidate_raw.jpg"
                Image.new("RGB", (512, 512), (10, 20, 30)).save(raw_path, format="JPEG")

                with patch.object(
                    channel_logo.flux_client, "generate_beat_image",
                    return_value=str(raw_path.relative_to(tmp)),
                ) as mocked:
                    ok = channel_logo.generate_logo_candidate(channel)

                self.assertTrue(ok)
                mocked.assert_called_once()
                _, kwargs = mocked.call_args
                self.assertEqual(kwargs["model_key"], "schnell")
                self.assertEqual(kwargs["width"], channel_logo._LOGO_GENERATION_SIZE)
                self.assertEqual(kwargs["height"], channel_logo._LOGO_GENERATION_SIZE)

                candidate = channel_logo._candidate_path(channel.id)
                self.assertTrue(candidate.is_file())
                with Image.open(candidate) as img:
                    self.assertEqual(img.mode, "RGBA")

    def test_fal_failure_returns_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            with patch.object(channel_logo.settings, "media_path", tmp):
                with patch.object(channel_logo.flux_client, "generate_beat_image", return_value=None):
                    ok = channel_logo.generate_logo_candidate(channel)
                self.assertFalse(ok)
                self.assertFalse(channel_logo._candidate_path(channel.id).is_file())

    def test_regenerate_overwrites_candidate_without_touching_accepted_logo(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                raw_dir = Path(tmp) / "cache" / f"channel_logo_{channel.id}"
                raw_dir.mkdir(parents=True)

                def _write_raw(color) -> str:
                    raw_path = raw_dir / f"raw_{color}.jpg"
                    Image.new("RGB", (64, 64), color).save(raw_path, format="JPEG")
                    return str(raw_path.relative_to(tmp))

                with patch.object(
                    channel_logo.flux_client, "generate_beat_image",
                    return_value=_write_raw((10, 10, 10)),
                ):
                    self.assertTrue(channel_logo.generate_logo_candidate(channel))
                channel_logo.accept_candidate(channel, db)
                accepted_logo_path = channel.logo_path
                accepted_watermark_path = channel.logo_watermark_path
                original_bytes = channel_logo._original_path(channel.id).read_bytes()

                # Regenerate — must overwrite ONLY the candidate file.
                with patch.object(
                    channel_logo.flux_client, "generate_beat_image",
                    return_value=_write_raw((250, 250, 250)),
                ):
                    self.assertTrue(channel_logo.generate_logo_candidate(channel))

                self.assertEqual(channel.logo_path, accepted_logo_path)
                self.assertEqual(channel.logo_watermark_path, accepted_watermark_path)
                self.assertEqual(channel_logo._original_path(channel.id).read_bytes(), original_bytes)


class TestAcceptCandidate(unittest.TestCase):
    def test_raises_when_no_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                with self.assertRaises(FileNotFoundError):
                    channel_logo.accept_candidate(channel, db)

    def test_promotes_candidate_and_derives_watermark(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                candidate_path = channel_logo._candidate_path(channel.id)
                candidate_path.parent.mkdir(parents=True)
                _save_rgba(candidate_path)

                result = channel_logo.accept_candidate(channel, db)

                self.assertIs(result, channel)
                self.assertEqual(channel.logo_source, "generated")
                self.assertEqual(channel.logo_path, f"channels/{channel.id}/logo/original.png")
                self.assertEqual(
                    channel.logo_watermark_path, f"channels/{channel.id}/logo/watermark.png",
                )
                self.assertTrue(channel_logo._original_path(channel.id).is_file())
                self.assertTrue(channel_logo._watermark_path(channel.id).is_file())


class TestSaveUploadedLogo(unittest.TestCase):
    def test_valid_upload_sets_fields_and_derives_watermark(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                result = channel_logo.save_uploaded_logo(channel, _png_bytes(), db)

                self.assertIs(result, channel)
                self.assertEqual(channel.logo_source, "uploaded")
                self.assertTrue(channel_logo._original_path(channel.id).is_file())
                self.assertTrue(channel_logo._watermark_path(channel.id).is_file())

    def test_corrupt_bytes_raise_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                with self.assertRaises(ValueError):
                    channel_logo.save_uploaded_logo(channel, b"not an image", db)

    def test_oversized_file_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            oversized = b"\x00" * (channel_logo._MAX_LOGO_UPLOAD_BYTES + 1)
            with patch.object(channel_logo.settings, "media_path", tmp):
                with self.assertRaises(ValueError):
                    channel_logo.save_uploaded_logo(channel, oversized, db)

    def test_empty_file_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                with self.assertRaises(ValueError):
                    channel_logo.save_uploaded_logo(channel, b"", db)


class TestClearLogo(unittest.TestCase):
    def test_removes_files_and_nulls_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                channel_logo.save_uploaded_logo(channel, _png_bytes(), db)
                self.assertIsNotNone(channel.logo_path)

                result = channel_logo.clear_logo(channel, db)

                self.assertIs(result, channel)
                self.assertIsNone(channel.logo_path)
                self.assertIsNone(channel.logo_source)
                self.assertIsNone(channel.logo_watermark_path)
                self.assertFalse(channel_logo._original_path(channel.id).exists())
                self.assertFalse(channel_logo._watermark_path(channel.id).exists())

    def test_clear_when_nothing_set_is_a_safe_no_op(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                result = channel_logo.clear_logo(channel, db)
                self.assertIsNone(result.logo_path)


class TestReadLogoFile(unittest.TestCase):
    def test_returns_none_for_missing_and_unknown_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel_id = uuid.uuid4()
            with patch.object(channel_logo.settings, "media_path", tmp):
                self.assertIsNone(channel_logo.read_logo_file(channel_id, "original"))
                self.assertIsNone(channel_logo.read_logo_file(channel_id, "not_a_real_variant"))

    def test_returns_path_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                channel_logo.save_uploaded_logo(channel, _png_bytes(), db)
                found = channel_logo.read_logo_file(channel.id, "original")
                self.assertIsNotNone(found)
                self.assertTrue(found.is_file())


class TestSaveUploadedWatermark(unittest.TestCase):
    """The 'he can change it by uploading a new one' path — a direct
    watermark replacement, distinct from (and never re-deriving) the logo."""

    def test_requires_logo_to_already_be_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                with self.assertRaises(ValueError):
                    channel_logo.save_uploaded_watermark(channel, _png_bytes(), db)

    def test_replaces_watermark_without_touching_logo(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                channel_logo.save_uploaded_logo(channel, _png_bytes(color=(255, 0, 0, 255)), db)
                original_bytes = channel_logo._original_path(channel.id).read_bytes()
                derived_watermark_bytes = channel_logo._watermark_path(channel.id).read_bytes()

                custom_bytes = _png_bytes(size=(30, 30), color=(0, 255, 0, 255))
                result = channel_logo.save_uploaded_watermark(channel, custom_bytes, db)

                self.assertIs(result, channel)
                # Logo untouched.
                self.assertEqual(channel_logo._original_path(channel.id).read_bytes(), original_bytes)
                self.assertEqual(channel.logo_path, f"channels/{channel.id}/logo/original.png")
                # Watermark file genuinely replaced (not the derived one).
                new_watermark_bytes = channel_logo._watermark_path(channel.id).read_bytes()
                self.assertNotEqual(new_watermark_bytes, derived_watermark_bytes)
                with Image.open(channel_logo._watermark_path(channel.id)) as out:
                    self.assertEqual(out.mode, "RGBA")
                    self.assertEqual(out.size, (30, 30))

    def test_corrupt_bytes_raise_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                channel_logo.save_uploaded_logo(channel, _png_bytes(), db)
                with self.assertRaises(ValueError):
                    channel_logo.save_uploaded_watermark(channel, b"not an image", db)


class TestRevertWatermarkToDerived(unittest.TestCase):
    def test_raises_without_an_accepted_logo(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                with self.assertRaises(FileNotFoundError):
                    channel_logo.revert_watermark_to_derived(channel, db)

    def test_re_derives_from_current_logo(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                channel_logo.save_uploaded_logo(channel, _png_bytes(), db)
                derived_watermark_bytes = channel_logo._watermark_path(channel.id).read_bytes()

                channel_logo.save_uploaded_watermark(
                    channel, _png_bytes(size=(20, 20), color=(0, 0, 255, 255)), db,
                )
                self.assertNotEqual(
                    channel_logo._watermark_path(channel.id).read_bytes(), derived_watermark_bytes,
                )

                result = channel_logo.revert_watermark_to_derived(channel, db)

                self.assertIs(result, channel)
                self.assertEqual(
                    channel_logo._watermark_path(channel.id).read_bytes(), derived_watermark_bytes,
                )


class TestSetWatermarkOpacity(unittest.TestCase):
    def test_sets_a_valid_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                result = channel_logo.set_watermark_opacity(channel, 0.3, db)
                self.assertIs(result, channel)
                self.assertEqual(channel.watermark_opacity, 0.3)

    def test_boundary_values_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                channel_logo.set_watermark_opacity(channel, 0.0, db)
                self.assertEqual(channel.watermark_opacity, 0.0)
                channel_logo.set_watermark_opacity(channel, 1.0, db)
                self.assertEqual(channel.watermark_opacity, 1.0)

    def test_out_of_range_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = _channel()
            db = _FakeDb()
            with patch.object(channel_logo.settings, "media_path", tmp):
                with self.assertRaises(ValueError):
                    channel_logo.set_watermark_opacity(channel, -0.1, db)
                with self.assertRaises(ValueError):
                    channel_logo.set_watermark_opacity(channel, 1.1, db)


if __name__ == "__main__":
    unittest.main()
