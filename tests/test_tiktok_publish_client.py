"""Runtime proof for app.services.tiktok_client's Content Posting API
(Direct Post) functions — creator_info query, chunk planning, chunked
FILE_UPLOAD, status polling, and the publish_video() orchestrator.

No live TikTok calls (CLAUDE.md §19.1): only ``tiktok_client.httpx.post``/
``.put`` are ever mocked for the low-level functions; publish_video()'s own
tests mock the four functions it calls directly (query_creator_info /
init_video_upload / upload_video_file / fetch_publish_status) so its
orchestration logic (privacy_level resolution, the poll loop, terminal-
status handling, timeout handling) is proven independently of any one
low-level function's own HTTP details, which are already covered by their
own dedicated tests in this file.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx as real_httpx

from app.services import tiktok_client


class _FakeResponse:
    def __init__(self, status_code: int, json_body: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._json_body = json_body if json_body is not None else {}
        self.text = text or str(self._json_body)

    def json(self) -> dict:
        return self._json_body


# ── _compute_chunk_plan ──────────────────────────────────────────────────────

class TestComputeChunkPlan(unittest.TestCase):
    def test_under_5mb_is_a_single_chunk_sized_to_the_video(self):
        self.assertEqual(tiktok_client._compute_chunk_plan(3_000_000), (3_000_000, 1))

    def test_between_5mb_and_target_is_still_a_single_chunk_sized_to_the_video(self):
        # 6 MB clamps to total_chunk_count=1 (6MB // 10MB == 0) — chunk_size
        # must be reported as the real video size, never the 10MB target,
        # or the init request would misdescribe the single PUT that follows.
        self.assertEqual(tiktok_client._compute_chunk_plan(6_000_000), (6_000_000, 1))

    def test_just_under_two_targets_is_still_single_chunk(self):
        self.assertEqual(tiktok_client._compute_chunk_plan(15_000_000), (15_000_000, 1))

    def test_multi_chunk_uses_target_size(self):
        chunk_size, total = tiktok_client._compute_chunk_plan(25_000_000)
        self.assertEqual(chunk_size, tiktok_client._TARGET_CHUNK_SIZE_BYTES)
        self.assertEqual(total, 2)

    def test_large_video_stays_under_chunk_count_ceiling(self):
        chunk_size, total = tiktok_client._compute_chunk_plan(100_000_000)
        self.assertEqual(chunk_size, tiktok_client._TARGET_CHUNK_SIZE_BYTES)
        self.assertLess(total, 1000)
        self.assertGreater(total, 1)

    def test_non_positive_size_raises(self):
        with self.assertRaises(ValueError):
            tiktok_client._compute_chunk_plan(0)
        with self.assertRaises(ValueError):
            tiktok_client._compute_chunk_plan(-5)


# ── query_creator_info / init_video_upload / fetch_publish_status ───────────

class TestQueryCreatorInfo(unittest.TestCase):
    def test_success_returns_data(self):
        body = {
            "data": {"privacy_level_options": ["SELF_ONLY"], "creator_username": "x"},
            "error": {"code": "ok", "message": "", "log_id": "l"},
        }
        with patch.object(tiktok_client.httpx, "post", return_value=_FakeResponse(200, body)) as mock_post:
            data = tiktok_client.query_creator_info("AT")
        self.assertEqual(data["privacy_level_options"], ["SELF_ONLY"])
        args, kwargs = mock_post.call_args
        self.assertEqual(args[0], tiktok_client._CREATOR_INFO_URL)
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer AT")

    def test_business_error_in_200_raises(self):
        body = {"data": {}, "error": {"code": "access_token_invalid", "message": "bad token", "log_id": "l"}}
        with patch.object(tiktok_client.httpx, "post", return_value=_FakeResponse(200, body)):
            with self.assertRaises(tiktok_client.TikTokPublishError):
                tiktok_client.query_creator_info("AT")

    def test_transport_error_raises(self):
        with patch.object(tiktok_client.httpx, "post", side_effect=real_httpx.ConnectError("boom")):
            with self.assertRaises(tiktok_client.TikTokPublishError):
                tiktok_client.query_creator_info("AT")


class TestInitVideoUpload(unittest.TestCase):
    def test_success_returns_publish_id_and_upload_url(self):
        body = {
            "data": {"publish_id": "PID", "upload_url": "https://upload.example/x"},
            "error": {"code": "ok", "message": "", "log_id": "l"},
        }
        with patch.object(tiktok_client.httpx, "post", return_value=_FakeResponse(200, body)) as mock_post:
            data = tiktok_client.init_video_upload(
                "AT", video_size=1000, chunk_size=1000, total_chunk_count=1,
                privacy_level="SELF_ONLY", title="caption text",
            )
        self.assertEqual(data["publish_id"], "PID")
        self.assertEqual(data["upload_url"], "https://upload.example/x")

        _, kwargs = mock_post.call_args
        sent_body = kwargs["json"]
        self.assertEqual(sent_body["post_info"]["title"], "caption text")
        self.assertEqual(sent_body["post_info"]["privacy_level"], "SELF_ONLY")
        self.assertIs(sent_body["post_info"]["is_aigc"], True)
        self.assertEqual(sent_body["source_info"], {
            "source": "FILE_UPLOAD", "video_size": 1000, "chunk_size": 1000, "total_chunk_count": 1,
        })

    def test_missing_publish_id_raises(self):
        body = {"data": {"upload_url": "https://upload.example/x"}, "error": {"code": "ok"}}
        with patch.object(tiktok_client.httpx, "post", return_value=_FakeResponse(200, body)):
            with self.assertRaises(tiktok_client.TikTokPublishError):
                tiktok_client.init_video_upload(
                    "AT", video_size=1000, chunk_size=1000, total_chunk_count=1, privacy_level="SELF_ONLY",
                )


class TestFetchPublishStatus(unittest.TestCase):
    def test_sends_publish_id_and_returns_data(self):
        body = {
            "data": {"status": "PUBLISH_COMPLETE", "publicaly_available_post_id": [123]},
            "error": {"code": "ok"},
        }
        with patch.object(tiktok_client.httpx, "post", return_value=_FakeResponse(200, body)) as mock_post:
            data = tiktok_client.fetch_publish_status("AT", "PID")
        self.assertEqual(data["status"], "PUBLISH_COMPLETE")
        _, kwargs = mock_post.call_args
        self.assertEqual(kwargs["json"], {"publish_id": "PID"})


# ── upload_video_file ────────────────────────────────────────────────────────

class TestUploadVideoFile(unittest.TestCase):
    def test_single_chunk_uploads_whole_file_with_correct_range(self):
        content = b"x" * 1000
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(content)
            with patch.object(tiktok_client.httpx, "put", return_value=_FakeResponse(201)) as mock_put:
                tiktok_client.upload_video_file(
                    "https://upload.example/x", str(path),
                    video_size=1000, chunk_size=1000, total_chunk_count=1,
                )
            self.assertEqual(mock_put.call_count, 1)
            args, kwargs = mock_put.call_args
            self.assertEqual(args[0], "https://upload.example/x")
            self.assertEqual(kwargs["content"], content)
            self.assertEqual(kwargs["headers"]["Content-Range"], "bytes 0-999/1000")
            self.assertEqual(kwargs["headers"]["Content-Length"], "1000")

    def test_multi_chunk_uploads_sequentially_with_correct_ranges_and_bytes(self):
        # 25 real bytes split into chunk_size=10, total_chunk_count=2 —
        # final chunk absorbs the remainder (5 bytes), matching the real
        # _compute_chunk_plan contract for an actual multi-chunk video.
        content = bytes(range(25))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(content)
            with patch.object(tiktok_client.httpx, "put", return_value=_FakeResponse(206)) as mock_put:
                tiktok_client.upload_video_file(
                    "https://upload.example/x", str(path),
                    video_size=25, chunk_size=10, total_chunk_count=2,
                )
            self.assertEqual(mock_put.call_count, 2)

            first_call, second_call = mock_put.call_args_list
            self.assertEqual(first_call.kwargs["content"], content[0:10])
            self.assertEqual(first_call.kwargs["headers"]["Content-Range"], "bytes 0-9/25")
            # Final chunk absorbs the remainder (15 bytes, not 10) — proves
            # the "final chunk ends at video_size-1" rule, not a naive
            # fixed-size final slice.
            self.assertEqual(second_call.kwargs["content"], content[10:25])
            self.assertEqual(second_call.kwargs["headers"]["Content-Range"], "bytes 10-24/25")

    def test_201_and_206_and_200_are_all_accepted(self):
        content = b"y" * 10
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(content)
            for status in (200, 201, 206):
                with patch.object(tiktok_client.httpx, "put", return_value=_FakeResponse(status)):
                    tiktok_client.upload_video_file(
                        "https://upload.example/x", str(path), video_size=10, chunk_size=10, total_chunk_count=1,
                    )  # must not raise

    def test_rejected_chunk_raises_and_stops_the_loop(self):
        content = bytes(range(25))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(content)
            with patch.object(
                tiktok_client.httpx, "put",
                side_effect=[_FakeResponse(206), _FakeResponse(400, text="bad chunk")],
            ) as mock_put:
                with self.assertRaises(tiktok_client.TikTokPublishError):
                    tiktok_client.upload_video_file(
                        "https://upload.example/x", str(path), video_size=25, chunk_size=10, total_chunk_count=3,
                    )
            # Stopped after the 2nd (rejected) chunk — never attempted a 3rd.
            self.assertEqual(mock_put.call_count, 2)

    def test_transport_error_on_a_chunk_raises(self):
        content = b"z" * 10
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(content)
            with patch.object(tiktok_client.httpx, "put", side_effect=real_httpx.ConnectError("boom")):
                with self.assertRaises(tiktok_client.TikTokPublishError):
                    tiktok_client.upload_video_file(
                        "https://upload.example/x", str(path), video_size=10, chunk_size=10, total_chunk_count=1,
                    )


# ── publish_video() orchestration ────────────────────────────────────────────

class TestPublishVideo(unittest.TestCase):
    def setUp(self):
        self.credentials = {"access_token": "AT", "open_id": "OID"}

    def _fake_time(self, start=0.0):
        state = {"t": start}
        def time_fn():
            return state["t"]
        def sleep_fn(seconds):
            state["t"] += seconds
        return time_fn, sleep_fn

    def test_missing_access_token_raises_before_any_call(self):
        with patch.object(tiktok_client, "query_creator_info") as mock_qci:
            with self.assertRaises(tiktok_client.TikTokPublishError):
                tiktok_client.publish_video({}, file_path="/nonexistent.mp4", caption="hi")
        mock_qci.assert_not_called()

    def test_no_explicit_privacy_level_prefers_self_only_when_offered(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(b"0" * 1000)
            time_fn, sleep_fn = self._fake_time()
            with patch.object(tiktok_client, "query_creator_info", return_value={"privacy_level_options": ["SELF_ONLY"]}), \
                 patch.object(tiktok_client, "init_video_upload", return_value={"publish_id": "PID", "upload_url": "https://u"}) as mock_init, \
                 patch.object(tiktok_client, "upload_video_file") as mock_upload, \
                 patch.object(tiktok_client, "fetch_publish_status", return_value={"status": "PUBLISH_COMPLETE", "publicaly_available_post_id": ["POST1"]}):
                result = tiktok_client.publish_video(
                    self.credentials, file_path=str(path), caption="hi",
                    sleep_fn=sleep_fn, time_fn=time_fn,
                )
        self.assertEqual(result, {"publish_id": "PID", "status": "PUBLISH_COMPLETE", "fail_reason": None, "post_id": "POST1"})
        self.assertEqual(mock_init.call_args.kwargs["privacy_level"], "SELF_ONLY")
        mock_upload.assert_called_once()

    def test_no_explicit_privacy_level_prefers_self_only_even_when_listed_last(self):
        # Real production bug (live-canary fix): a private creator account's
        # privacy_level_options came back as ["FOLLOWER_OF_CREATOR",
        # "MUTUAL_FOLLOW_FRIENDS", "SELF_ONLY"] — SELF_ONLY last, not first.
        # The old allowed_privacy[0] fallback picked FOLLOWER_OF_CREATOR,
        # which TikTok rejected outright for an unaudited app with
        # unaudited_client_can_only_post_to_private_accounts. This is the
        # exact reproduction of that response shape.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(b"0" * 1000)
            time_fn, sleep_fn = self._fake_time()
            with patch.object(
                tiktok_client, "query_creator_info",
                return_value={"privacy_level_options": ["FOLLOWER_OF_CREATOR", "MUTUAL_FOLLOW_FRIENDS", "SELF_ONLY"]},
            ), \
                 patch.object(tiktok_client, "init_video_upload", return_value={"publish_id": "PID", "upload_url": "https://u"}) as mock_init, \
                 patch.object(tiktok_client, "upload_video_file"), \
                 patch.object(tiktok_client, "fetch_publish_status", return_value={"status": "PUBLISH_COMPLETE", "publicaly_available_post_id": ["POST1"]}):
                tiktok_client.publish_video(
                    self.credentials, file_path=str(path), caption="hi",
                    sleep_fn=sleep_fn, time_fn=time_fn,
                )
        self.assertEqual(mock_init.call_args.kwargs["privacy_level"], "SELF_ONLY")

    def test_no_self_only_available_falls_back_to_first_option(self):
        # A theoretical/defensive case only — SELF_ONLY should always be a
        # real option in practice — proves the final fallback branch still
        # picks *something* rather than crashing when it genuinely isn't offered.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(b"0" * 1000)
            time_fn, sleep_fn = self._fake_time()
            with patch.object(
                tiktok_client, "query_creator_info",
                return_value={"privacy_level_options": ["MUTUAL_FOLLOW_FRIENDS", "PUBLIC_TO_EVERYONE"]},
            ), \
                 patch.object(tiktok_client, "init_video_upload", return_value={"publish_id": "PID", "upload_url": "https://u"}) as mock_init, \
                 patch.object(tiktok_client, "upload_video_file"), \
                 patch.object(tiktok_client, "fetch_publish_status", return_value={"status": "PUBLISH_COMPLETE", "publicaly_available_post_id": ["POST1"]}):
                tiktok_client.publish_video(
                    self.credentials, file_path=str(path), caption="hi",
                    sleep_fn=sleep_fn, time_fn=time_fn,
                )
        self.assertEqual(mock_init.call_args.kwargs["privacy_level"], "MUTUAL_FOLLOW_FRIENDS")

    def test_explicit_privacy_level_not_allowed_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(b"0" * 1000)
            with patch.object(tiktok_client, "query_creator_info", return_value={"privacy_level_options": ["SELF_ONLY"]}):
                with self.assertRaises(tiktok_client.TikTokPublishError):
                    tiktok_client.publish_video(
                        self.credentials, file_path=str(path), caption="hi", privacy_level="PUBLIC_TO_EVERYONE",
                    )

    def test_no_allowed_privacy_options_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(b"0" * 1000)
            with patch.object(tiktok_client, "query_creator_info", return_value={"privacy_level_options": []}):
                with self.assertRaises(tiktok_client.TikTokPublishError):
                    tiktok_client.publish_video(self.credentials, file_path=str(path), caption="hi")

    def test_failed_terminal_status_returned_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(b"0" * 1000)
            time_fn, sleep_fn = self._fake_time()
            with patch.object(tiktok_client, "query_creator_info", return_value={"privacy_level_options": ["SELF_ONLY"]}), \
                 patch.object(tiktok_client, "init_video_upload", return_value={"publish_id": "PID", "upload_url": "https://u"}), \
                 patch.object(tiktok_client, "upload_video_file"), \
                 patch.object(tiktok_client, "fetch_publish_status", return_value={"status": "FAILED", "fail_reason": "reviewing_failed"}):
                result = tiktok_client.publish_video(
                    self.credentials, file_path=str(path), caption="hi", sleep_fn=sleep_fn, time_fn=time_fn,
                )
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["fail_reason"], "reviewing_failed")
        self.assertIsNone(result["post_id"])

    def test_polls_until_terminal_status_with_sleeps_between(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(b"0" * 1000)
            time_fn, sleep_fn = self._fake_time()
            statuses = iter([
                {"status": "PROCESSING_UPLOAD"},
                {"status": "PROCESSING_UPLOAD"},
                {"status": "PUBLISH_COMPLETE", "publicaly_available_post_id": ["POST1"]},
            ])
            with patch.object(tiktok_client, "query_creator_info", return_value={"privacy_level_options": ["SELF_ONLY"]}), \
                 patch.object(tiktok_client, "init_video_upload", return_value={"publish_id": "PID", "upload_url": "https://u"}), \
                 patch.object(tiktok_client, "upload_video_file"), \
                 patch.object(tiktok_client, "fetch_publish_status", side_effect=lambda *a, **k: next(statuses)) as mock_status:
                result = tiktok_client.publish_video(
                    self.credentials, file_path=str(path), caption="hi",
                    poll_interval_sec=10.0, sleep_fn=sleep_fn, time_fn=time_fn,
                )
        self.assertEqual(result["status"], "PUBLISH_COMPLETE")
        self.assertEqual(mock_status.call_count, 3)

    def test_poll_timeout_returns_timeout_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            path.write_bytes(b"0" * 1000)
            time_fn, sleep_fn = self._fake_time()
            with patch.object(tiktok_client, "query_creator_info", return_value={"privacy_level_options": ["SELF_ONLY"]}), \
                 patch.object(tiktok_client, "init_video_upload", return_value={"publish_id": "PID", "upload_url": "https://u"}), \
                 patch.object(tiktok_client, "upload_video_file"), \
                 patch.object(tiktok_client, "fetch_publish_status", return_value={"status": "PROCESSING_UPLOAD"}):
                result = tiktok_client.publish_video(
                    self.credentials, file_path=str(path), caption="hi",
                    poll_interval_sec=10.0, poll_timeout_sec=25.0, sleep_fn=sleep_fn, time_fn=time_fn,
                )
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertIsNone(result["post_id"])


if __name__ == "__main__":
    unittest.main()
