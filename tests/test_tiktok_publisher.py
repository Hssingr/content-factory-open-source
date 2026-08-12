"""Runtime proof for app.agents.agent7_publish.services.tiktok_publisher —
the Agent 7 TikTok orchestrator: eligibility checks, credential/render/
metadata loading, PublishSchedule persistence, and idempotent retry
behavior.

No live TikTok calls (CLAUDE.md §19.1): only
``tiktok_publisher.tiktok_client.publish_video`` is ever mocked — every
other line (eligibility branching, caption building, credential decrypt,
PublishSchedule creation/update) executes for real against an in-memory
fake DB (the same ``_FakeDb``/``_FakeQuery`` convention already established
in tests/test_agent6_scheduler_and_approval.py, narrowed to the
``.filter_by(**kwargs).first()`` shape this orchestrator actually uses).
"""

from __future__ import annotations

import json
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from app.agents.agent7_publish.services import tiktok_publisher
from app.models import Channel, ChannelPlatform, Content, PublishSchedule, VideoMetadata, VideoRender
from app.services import crypto


# ── Minimal in-memory fake DB (.filter_by(**kwargs).first() only — the only
#    query shape this orchestrator uses) ─────────────────────────────────────

class _FakeQuery:
    def __init__(self, rows: list) -> None:
        self.rows = list(rows)

    def filter_by(self, **kwargs) -> "_FakeQuery":
        rows = [r for r in self.rows if all(getattr(r, k, None) == v for k, v in kwargs.items())]
        return _FakeQuery(rows)

    def first(self):
        return self.rows[0] if self.rows else None

    def all(self) -> list:
        return list(self.rows)


class _FakeDb:
    def __init__(self) -> None:
        self.tables: dict = {}

    def get(self, model, key):
        for row in self.tables.get(model, []):
            if getattr(row, "id", None) == key:
                return row
        return None

    def query(self, model) -> _FakeQuery:
        return _FakeQuery(self.tables.get(model, []))

    def add(self, row) -> None:
        self.tables.setdefault(type(row), []).append(row)

    def commit(self) -> None:
        pass

    def close(self) -> None:
        pass


def _channel(channel_id) -> Channel:
    return Channel(id=channel_id, user_id=uuid.uuid4(), name="Ch", niche="n", tone="t")


def _content(content_id, channel_id, *, status: str, is_short_episode: bool = True) -> Content:
    return Content(
        id=content_id, channel_id=channel_id, status=status, is_short_episode=is_short_episode,
        source_language="en", title="T", source_url="https://x",
    )


def _platform_row(channel_id, language: str, credentials: dict, *, verified: bool = True) -> ChannelPlatform:
    return ChannelPlatform(
        id=uuid.uuid4(), channel_id=channel_id, language=language, platform="tiktok",
        platform_channel_id=credentials.get("open_id", ""),
        credentials_encrypted=crypto.encrypt(json.dumps(credentials)),
        verified=verified, active=verified,
    )


def _render(content_id, language: str, short_order: int = 0) -> VideoRender:
    return VideoRender(
        id=uuid.uuid4(), content_id=content_id, language=language, format="short",
        short_order=short_order, duration_seconds=75.0,
    )


def _metadata(content_id, language: str, *, title="T", description="D", hashtags=None) -> VideoMetadata:
    return VideoMetadata(
        id=uuid.uuid4(), content_id=content_id, language=language, platform="tiktok",
        title=title, description=description, hashtags=hashtags or [],
    )


class _Harness(unittest.TestCase):
    """Common fixture setup shared by every real-flow test below."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self._settings_patch = patch.object(tiktok_publisher.settings, "media_path", self.tmp.name)
        self._settings_patch.start()
        self.addCleanup(self._settings_patch.stop)

        self.channel_id = uuid.uuid4()
        self.content_id = uuid.uuid4()
        self.language = "en"
        self.db = _FakeDb()
        self.db.add(_channel(self.channel_id))
        self.db.add(_content(self.content_id, self.channel_id, status="METADATA_APPROVED"))
        self.db.add(_platform_row(self.channel_id, self.language, {"access_token": "AT", "open_id": "OID"}))
        self.db.add(_render(self.content_id, self.language))
        self.db.add(_metadata(self.content_id, self.language, description="A great short.", hashtags=["#a", "#b"]))
        self._write_render_file()

    def _write_render_file(self):
        video_dir = Path(self.tmp.name) / "video" / str(self.content_id)
        video_dir.mkdir(parents=True, exist_ok=True)
        (video_dir / f"{self.language}_short_0.mp4").write_bytes(b"fake-mp4-bytes")

    def _run(self):
        return tiktok_publisher.run_tiktok_publish_for_content(self.content_id, self.language, self.db)


# ── Eligibility / skip branches — none of these should ever reach TikTok ────

class EligibilityTest(_Harness):
    def test_content_not_found(self):
        with patch.object(tiktok_publisher.tiktok_client, "publish_video") as mock_publish:
            result = tiktok_publisher.run_tiktok_publish_for_content(uuid.uuid4(), "en", self.db)
        self.assertEqual(result, {"status": "skipped", "reason": "content_not_found"})
        mock_publish.assert_not_called()

    def test_parent_content_is_skipped_never_touches_tiktok(self):
        self.db.tables[Content] = [
            _content(self.content_id, self.channel_id, status="METADATA_APPROVED", is_short_episode=False)
        ]
        with patch.object(tiktok_publisher.tiktok_client, "publish_video") as mock_publish:
            result = self._run()
        self.assertEqual(result, {"status": "skipped", "reason": "parent_has_no_short_form_render"})
        mock_publish.assert_not_called()

    def test_wrong_content_status_is_skipped(self):
        self.db.tables[Content] = [_content(self.content_id, self.channel_id, status="RENDERED")]
        with patch.object(tiktok_publisher.tiktok_client, "publish_video") as mock_publish:
            result = self._run()
        self.assertEqual(result, {"status": "skipped", "reason": "content_status_is_RENDERED"})
        mock_publish.assert_not_called()

    def test_no_channel_platform_row_is_skipped(self):
        self.db.tables[ChannelPlatform] = []
        with patch.object(tiktok_publisher.tiktok_client, "publish_video") as mock_publish:
            result = self._run()
        self.assertEqual(result, {"status": "skipped", "reason": "tiktok_not_connected_or_verified"})
        mock_publish.assert_not_called()

    def test_unverified_channel_platform_row_is_skipped(self):
        self.db.tables[ChannelPlatform] = [
            _platform_row(self.channel_id, self.language, {"access_token": "AT", "open_id": "OID"}, verified=False)
        ]
        with patch.object(tiktok_publisher.tiktok_client, "publish_video") as mock_publish:
            result = self._run()
        self.assertEqual(result, {"status": "skipped", "reason": "tiktok_not_connected_or_verified"})
        mock_publish.assert_not_called()

    def test_no_short_render_row_is_skipped(self):
        self.db.tables[VideoRender] = []
        with patch.object(tiktok_publisher.tiktok_client, "publish_video") as mock_publish:
            result = self._run()
        self.assertEqual(result, {"status": "skipped", "reason": "no_short_render"})
        mock_publish.assert_not_called()

    def test_missing_render_file_on_disk_fails_not_skips(self):
        (Path(self.tmp.name) / "video" / str(self.content_id) / f"{self.language}_short_0.mp4").unlink()
        with patch.object(tiktok_publisher.tiktok_client, "publish_video") as mock_publish:
            result = self._run()
        self.assertEqual(result["status"], "failed")
        self.assertIn("render_file_missing", result["reason"])
        mock_publish.assert_not_called()

    def test_no_tiktok_metadata_row_is_skipped(self):
        self.db.tables[VideoMetadata] = []
        with patch.object(tiktok_publisher.tiktok_client, "publish_video") as mock_publish:
            result = self._run()
        self.assertEqual(result, {"status": "skipped", "reason": "no_tiktok_metadata"})
        mock_publish.assert_not_called()

    def test_corrupt_credentials_fails_without_calling_tiktok(self):
        row = self.db.tables[ChannelPlatform][0]
        row.credentials_encrypted = "not-a-real-fernet-token"
        with patch.object(tiktok_publisher.tiktok_client, "publish_video") as mock_publish:
            result = self._run()
        self.assertEqual(result, {"status": "failed", "reason": "credential_decrypt_failed"})
        mock_publish.assert_not_called()


# ── Idempotency ───────────────────────────────────────────────────────────

class IdempotencyTest(_Harness):
    def test_already_published_short_circuits(self):
        self.db.add(PublishSchedule(
            id=uuid.uuid4(), content_id=self.content_id, platform="tiktok", language=self.language,
            scheduled_at=tiktok_publisher.datetime.now(tiktok_publisher.timezone.utc),
            status="PUBLISHED", platform_video_id="OLD_POST_ID",
        ))
        with patch.object(tiktok_publisher.tiktok_client, "publish_video") as mock_publish:
            result = self._run()
        self.assertEqual(result, {"status": "already_published", "platform_video_id": "OLD_POST_ID"})
        mock_publish.assert_not_called()

    def test_prior_failure_is_retried_with_incremented_retry_count(self):
        existing = PublishSchedule(
            id=uuid.uuid4(), content_id=self.content_id, platform="tiktok", language=self.language,
            scheduled_at=tiktok_publisher.datetime.now(tiktok_publisher.timezone.utc),
            status="FAILED", failure_reason="previous attempt failed", retry_count=1,
        )
        self.db.add(existing)
        with patch.object(
            tiktok_publisher.tiktok_client, "publish_video",
            return_value={"status": "PUBLISH_COMPLETE", "post_id": "POST1", "publish_id": "PID", "fail_reason": None},
        ) as mock_publish:
            result = self._run()
        self.assertEqual(result, {"status": "published", "platform_video_id": "POST1"})
        mock_publish.assert_called_once()
        self.assertEqual(existing.retry_count, 2)
        self.assertEqual(existing.status, "PUBLISHED")
        self.assertIsNone(existing.failure_reason)

    def test_only_one_publish_schedule_row_created_across_a_retry(self):
        self.db.add(PublishSchedule(
            id=uuid.uuid4(), content_id=self.content_id, platform="tiktok", language=self.language,
            scheduled_at=tiktok_publisher.datetime.now(tiktok_publisher.timezone.utc),
            status="FAILED", retry_count=0,
        ))
        with patch.object(
            tiktok_publisher.tiktok_client, "publish_video",
            return_value={"status": "PUBLISH_COMPLETE", "post_id": "POST1", "publish_id": "PID", "fail_reason": None},
        ):
            self._run()
        self.assertEqual(len(self.db.tables[PublishSchedule]), 1)


# ── Real publish outcomes ────────────────────────────────────────────────

class PublishOutcomeTest(_Harness):
    def test_success_persists_published_schedule_row(self):
        with patch.object(
            tiktok_publisher.tiktok_client, "publish_video",
            return_value={"status": "PUBLISH_COMPLETE", "post_id": "POST1", "publish_id": "PID", "fail_reason": None},
        ) as mock_publish:
            result = self._run()

        self.assertEqual(result, {"status": "published", "platform_video_id": "POST1"})
        rows = self.db.tables[PublishSchedule]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row.status, "PUBLISHED")
        self.assertEqual(row.platform_video_id, "POST1")
        self.assertIsNotNone(row.published_at)
        self.assertIn("A great short.", row.platform_title)

        # The real credential the mocked publish_video received really is
        # what was stored (encrypted) for this channel/language — proves
        # the decrypt round trip, not just that *some* dict was passed.
        mock_publish.assert_called_once()
        _, kwargs = mock_publish.call_args
        self.assertEqual(kwargs["file_path"], str(Path(self.tmp.name) / "video" / str(self.content_id) / "en_short_0.mp4"))
        # privacy_level defaults to SELF_ONLY and is always passed
        # explicitly to tiktok_client.publish_video() — never left to that
        # function's own internal default (CLAUDE.md §11C's live-canary
        # fix: relying on an implicit default previously meant nothing here
        # proved which value was actually requested).
        self.assertEqual(kwargs["privacy_level"], "SELF_ONLY")
        passed_credentials = mock_publish.call_args.args[0]
        self.assertEqual(passed_credentials, {"access_token": "AT", "open_id": "OID"})

    def test_explicit_privacy_level_override_is_forwarded(self):
        # The operator's own escape hatch (test_pipeline's
        # --tiktok-privacy-level flag) for once the app is hosted and
        # passes TikTok's audit — proves it reaches tiktok_client unchanged,
        # not silently coerced back to SELF_ONLY.
        with patch.object(
            tiktok_publisher.tiktok_client, "publish_video",
            return_value={"status": "PUBLISH_COMPLETE", "post_id": "POST1", "publish_id": "PID", "fail_reason": None},
        ) as mock_publish:
            result = tiktok_publisher.run_tiktok_publish_for_content(
                self.content_id, self.language, self.db, privacy_level="PUBLIC_TO_EVERYONE",
            )
        self.assertEqual(result["status"], "published")
        _, kwargs = mock_publish.call_args
        self.assertEqual(kwargs["privacy_level"], "PUBLIC_TO_EVERYONE")

    def test_falls_back_to_post_id_missing_uses_publish_id(self):
        with patch.object(
            tiktok_publisher.tiktok_client, "publish_video",
            return_value={"status": "PUBLISH_COMPLETE", "post_id": None, "publish_id": "PID", "fail_reason": None},
        ):
            result = self._run()
        self.assertEqual(result["platform_video_id"], "PID")

    def test_tiktok_side_failed_status_persists_failed_schedule_row(self):
        with patch.object(
            tiktok_publisher.tiktok_client, "publish_video",
            return_value={"status": "FAILED", "post_id": None, "publish_id": "PID", "fail_reason": "reviewing_failed"},
        ):
            result = self._run()
        self.assertEqual(result["status"], "failed")
        self.assertIn("reviewing_failed", result["reason"])
        row = self.db.tables[PublishSchedule][0]
        self.assertEqual(row.status, "FAILED")

    def test_publish_error_exception_persists_failed_schedule_row(self):
        with patch.object(
            tiktok_publisher.tiktok_client, "publish_video",
            side_effect=tiktok_publisher.tiktok_client.TikTokPublishError("upload chunk rejected"),
        ):
            result = self._run()
        self.assertEqual(result, {"status": "failed", "reason": "upload chunk rejected"})
        row = self.db.tables[PublishSchedule][0]
        self.assertEqual(row.status, "FAILED")
        self.assertEqual(row.failure_reason, "upload chunk rejected")


# ── Caption building (pure) ─────────────────────────────────────────────────

class BuildCaptionTest(unittest.TestCase):
    def test_prefers_description_over_title(self):
        meta = _metadata(uuid.uuid4(), "en", title="Title", description="Description text", hashtags=["#x"])
        caption = tiktok_publisher._build_caption(meta)
        self.assertIn("Description text", caption)
        self.assertIn("#x", caption)
        self.assertNotIn("Title", caption)

    def test_falls_back_to_title_when_description_empty(self):
        meta = _metadata(uuid.uuid4(), "en", title="Only Title", description="", hashtags=[])
        caption = tiktok_publisher._build_caption(meta)
        self.assertEqual(caption, "Only Title")

    def test_truncates_at_word_boundary_when_too_long(self):
        long_desc = "word " * 1000  # far over 2200 chars
        meta = _metadata(uuid.uuid4(), "en", description=long_desc, hashtags=[])
        caption = tiktok_publisher._build_caption(meta)
        self.assertLessEqual(len(caption), tiktok_publisher._CAPTION_MAX_CHARS)
        self.assertFalse(caption.endswith("wor"))  # never cuts mid-word


# ── run_tiktok_publish_for_all_languages() — the per-content entrypoint ─────

class RunForAllLanguagesTest(_Harness):
    def test_no_short_render_at_all_delegates_a_single_skip_reason(self):
        self.db.tables[VideoRender] = []
        with patch.object(tiktok_publisher.tiktok_client, "publish_video") as mock_publish:
            results = tiktok_publisher.run_tiktok_publish_for_all_languages(self.content_id, self.db)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["language"], None)
        self.assertEqual(results[0]["status"], "skipped")
        self.assertEqual(results[0]["reason"], "no_short_render")
        mock_publish.assert_not_called()

    def test_parent_content_delegates_a_single_skip_reason(self):
        self.db.tables[Content] = [
            _content(self.content_id, self.channel_id, status="METADATA_APPROVED", is_short_episode=False)
        ]
        with patch.object(tiktok_publisher.tiktok_client, "publish_video") as mock_publish:
            results = tiktok_publisher.run_tiktok_publish_for_all_languages(self.content_id, self.db)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["language"], None)
        self.assertEqual(results[0]["reason"], "parent_has_no_short_form_render")
        mock_publish.assert_not_called()

    def test_publishes_once_per_language_with_a_short_render(self):
        # A second language's render + metadata, alongside the harness's
        # existing "en" fixtures — proves the wrapper discovers BOTH
        # languages from VideoRender, not just the one setUp() wrote.
        self.db.add(_render(self.content_id, "fr", short_order=0))
        self.db.add(_metadata(self.content_id, "fr", description="Un court."))
        video_dir = Path(self.tmp.name) / "video" / str(self.content_id)
        (video_dir / "fr_short_0.mp4").write_bytes(b"fake-mp4-bytes-fr")
        self.db.add(_platform_row(self.channel_id, "fr", {"access_token": "AT_FR", "open_id": "OID_FR"}))

        with patch.object(
            tiktok_publisher.tiktok_client, "publish_video",
            return_value={"status": "PUBLISH_COMPLETE", "post_id": "POST", "publish_id": "PID", "fail_reason": None},
        ) as mock_publish:
            results = tiktok_publisher.run_tiktok_publish_for_all_languages(self.content_id, self.db)

        self.assertEqual(mock_publish.call_count, 2)
        self.assertEqual({r["language"] for r in results}, {"en", "fr"})
        self.assertTrue(all(r["status"] == "published" for r in results))

    def test_privacy_level_is_forwarded_to_every_language(self):
        self.db.add(_render(self.content_id, "fr", short_order=0))
        self.db.add(_metadata(self.content_id, "fr", description="Un court."))
        video_dir = Path(self.tmp.name) / "video" / str(self.content_id)
        (video_dir / "fr_short_0.mp4").write_bytes(b"fake-mp4-bytes-fr")
        self.db.add(_platform_row(self.channel_id, "fr", {"access_token": "AT_FR", "open_id": "OID_FR"}))

        with patch.object(
            tiktok_publisher.tiktok_client, "publish_video",
            return_value={"status": "PUBLISH_COMPLETE", "post_id": "POST", "publish_id": "PID", "fail_reason": None},
        ) as mock_publish:
            tiktok_publisher.run_tiktok_publish_for_all_languages(
                self.content_id, self.db, privacy_level="MUTUAL_FOLLOW_FRIENDS",
            )

        self.assertEqual(mock_publish.call_count, 2)
        for _, kwargs in mock_publish.call_args_list:
            self.assertEqual(kwargs["privacy_level"], "MUTUAL_FOLLOW_FRIENDS")

    def test_one_language_failing_does_not_block_the_other(self):
        self.db.add(_render(self.content_id, "fr", short_order=0))
        self.db.add(_metadata(self.content_id, "fr", description="Un court."))
        video_dir = Path(self.tmp.name) / "video" / str(self.content_id)
        (video_dir / "fr_short_0.mp4").write_bytes(b"fake-mp4-bytes-fr")
        self.db.add(_platform_row(self.channel_id, "fr", {"access_token": "AT_FR", "open_id": "OID_FR"}))

        def _side_effect(credentials, **kwargs):
            if credentials["open_id"] == "OID_FR":
                raise tiktok_publisher.tiktok_client.TikTokPublishError("fr upload failed")
            return {"status": "PUBLISH_COMPLETE", "post_id": "POST_EN", "publish_id": "PID", "fail_reason": None}

        with patch.object(tiktok_publisher.tiktok_client, "publish_video", side_effect=_side_effect):
            results = tiktok_publisher.run_tiktok_publish_for_all_languages(self.content_id, self.db)

        by_lang = {r["language"]: r for r in results}
        self.assertEqual(by_lang["en"]["status"], "published")
        self.assertEqual(by_lang["fr"]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
