"""Runtime proof for `_call_fal()`'s bounded transport retry (live-canary fix).

Root cause this closes: a transient fal.ai failure (timeout, connection
reset, transient 5xx) used to fall straight through to
`generate_beat_image()`'s 3-tier prompt cascade — which silently swapped in
a hardcoded, story-blind `ENV_SAFE_PROMPTS` entry ("empty office desk",
"empty swimming pool", ...) instead of just retrying the SAME good prompt a
moment later. That produced beat images with no relation to the actual
narration whenever fal.ai had a transient blip, not a real prompt problem.

No live external API calls anywhere in this file (CLAUDE.md §19.1) — only
`fal_client.SyncClient` and `httpx.get` (the paid/network boundaries) are
stubbed; the real `_call_fal()`/`generate_beat_image()` functions run
unmodified, and `time.sleep` is patched so the retry backoff never actually
delays the test.

This suite does not depend on the real `fal_client` SDK package being
installed: `tests/conftest.py` stubs `sys.modules["fal_client"]` with a bare
`SimpleNamespace` (no `FalClientHTTPError` attribute) so the whole test
suite never needs the real SDK. A local `_FakeFalClientHTTPError` stand-in
(same shape the real `fal_client.FalClientHTTPError` dataclass has — a
`status_code` attribute) is patched onto `flux_client.fal_client` for the
permanent-error tests, mirroring `_is_permanent_fal_error()`'s own defensive
`getattr(fal_client, "FalClientHTTPError", None)` lookup.
"""

from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services import flux_client


class _FakeFalClientHTTPError(Exception):
    """Stand-in for the real `fal_client.FalClientHTTPError` — same shape
    (`status_code` attribute) `_is_permanent_fal_error()` reads."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class _FakeHttpxResponse:
    content = b"fake-jpeg-bytes"

    def raise_for_status(self) -> None:
        pass


class _TransientThenSucceedClient:
    """Raises a generic (non-HTTP, non-content-policy) exception on the
    first ``fail_times`` submit() calls, then succeeds — simulates a
    transient network blip that clears up on its own."""

    fail_times = 0
    calls = 0

    def __init__(self, key: str | None = None) -> None:
        self.key = key

    def submit(self, endpoint: str, arguments: dict, headers: dict):
        type(self).calls += 1
        if type(self).calls <= type(self).fail_times:
            raise ConnectionResetError("stubbed transient network blip")
        return types.SimpleNamespace(
            request_id="stub-request",
            get=lambda: {"images": [{"url": "https://fake-cdn.example/image.jpg"}]},
        )


class _AlwaysPermanentErrorClient:
    """Raises a `_FakeFalClientHTTPError` with an account/request-level
    status code on every call."""

    calls = 0

    def __init__(self, key: str | None = None) -> None:
        self.key = key

    def submit(self, endpoint: str, arguments: dict, headers: dict):
        type(self).calls += 1
        raise _FakeFalClientHTTPError("invalid api key", 401)


class _AlwaysContentPolicyClient:
    """Raises an exception whose message matches `_is_content_policy_violation()`."""

    calls = 0

    def __init__(self, key: str | None = None) -> None:
        self.key = key

    def submit(self, endpoint: str, arguments: dict, headers: dict):
        type(self).calls += 1
        raise RuntimeError("content_policy_violation: rejected")


class TransientFailureIsRetriedOnSamePromptTest(unittest.TestCase):
    """A transient failure must be retried on the IDENTICAL prompt with
    backoff — never treated as a reason to downgrade to a different,
    generic prompt tier."""

    def setUp(self) -> None:
        _TransientThenSucceedClient.calls = 0
        _TransientThenSucceedClient.fail_times = 0

    def test_call_fal_succeeds_after_one_transient_failure(self) -> None:
        _TransientThenSucceedClient.fail_times = 1  # fails once, then succeeds
        original_key = flux_client.settings.fal_key
        flux_client.settings.fal_key = "stub-key"
        try:
            with (
                patch.object(flux_client.fal_client, "SyncClient", _TransientThenSucceedClient),
                patch.object(flux_client.httpx, "get", return_value=_FakeHttpxResponse()),
                patch.object(flux_client.time, "sleep") as sleep_mock,
                self.assertLogs("app.services.flux_client", level="WARNING") as logs,
            ):
                with tempfile.TemporaryDirectory() as tmpdir:
                    media_path = Path(tmpdir)
                    cache_dir = media_path / "cache" / "content-1"
                    cache_dir.mkdir(parents=True)
                    result = flux_client._call_fal(
                        "a very specific narration-grounded flux prompt",
                        cache_dir,
                        media_path,
                        model_key="schnell",
                    )
        finally:
            flux_client.settings.fal_key = original_key

        self.assertIsNotNone(result)
        self.assertEqual(_TransientThenSucceedClient.calls, 2)
        self.assertEqual(sleep_mock.call_count, 1)
        self.assertIn("FAL_IMAGE_TRANSPORT_RETRY", "\n".join(logs.output))

    def test_generate_beat_image_never_downgrades_to_safe_prompt_when_transient_retry_recovers(self) -> None:
        """End-to-end through the public cascade entrypoint: a transient
        blip that clears within the retry budget must never reach tier 2/3
        (the shortened prompt or the generic ENV_SAFE_PROMPTS fallback)."""
        _TransientThenSucceedClient.fail_times = 2  # fails twice, succeeds on 3rd (last) attempt
        original_key = flux_client.settings.fal_key
        original_media_path = flux_client.settings.media_path
        flux_client.settings.fal_key = "stub-key"
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                media_path = Path(tmpdir)
                cache_dir = media_path / "cache" / "content-1"
                cache_dir.mkdir(parents=True)
                flux_client.settings.media_path = str(media_path)
                with (
                    patch.object(flux_client.fal_client, "SyncClient", _TransientThenSucceedClient),
                    patch.object(flux_client.httpx, "get", return_value=_FakeHttpxResponse()),
                    patch.object(flux_client.time, "sleep"),
                ):
                    result = flux_client.generate_beat_image(
                        "a very specific narration-grounded flux prompt",
                        0,
                        "content-1",
                        environment="indoor_office",
                    )
        finally:
            flux_client.settings.fal_key = original_key
            flux_client.settings.media_path = original_media_path

        self.assertIsNotNone(result)
        # Exactly one prompt tier was ever submitted to fal.ai (2 failures +
        # 1 success, all for the SAME "full" tier) — the generic safe prompt
        # was never sent.
        self.assertEqual(_TransientThenSucceedClient.calls, 3)


class PermanentProviderErrorIsNotRetriedTest(unittest.TestCase):
    def setUp(self) -> None:
        _AlwaysPermanentErrorClient.calls = 0

    def test_call_fal_returns_none_immediately_without_retry(self) -> None:
        original_key = flux_client.settings.fal_key
        flux_client.settings.fal_key = "stub-key"
        try:
            with (
                patch.object(flux_client.fal_client, "SyncClient", _AlwaysPermanentErrorClient),
                patch.object(
                    flux_client.fal_client, "FalClientHTTPError",
                    _FakeFalClientHTTPError, create=True,
                ),
                patch.object(flux_client.time, "sleep") as sleep_mock,
                self.assertLogs("app.services.flux_client", level="ERROR") as logs,
            ):
                with tempfile.TemporaryDirectory() as tmpdir:
                    media_path = Path(tmpdir)
                    cache_dir = media_path / "cache" / "content-1"
                    cache_dir.mkdir(parents=True)
                    result = flux_client._call_fal(
                        "some prompt", cache_dir, media_path, model_key="schnell",
                    )
        finally:
            flux_client.settings.fal_key = original_key

        self.assertIsNone(result)
        self.assertEqual(_AlwaysPermanentErrorClient.calls, 1)
        sleep_mock.assert_not_called()
        self.assertIn("permanent provider error, not retrying", "\n".join(logs.output))


class ContentPolicyViolationStillRaisesImmediatelyTest(unittest.TestCase):
    """Regression guard: the pre-existing content-policy behavior (raise
    ImageContentPolicyViolation, no retry) must be unaffected by adding the
    transport-retry loop around it."""

    def setUp(self) -> None:
        _AlwaysContentPolicyClient.calls = 0

    def test_content_policy_violation_raises_without_retry(self) -> None:
        original_key = flux_client.settings.fal_key
        flux_client.settings.fal_key = "stub-key"
        try:
            with (
                patch.object(flux_client.fal_client, "SyncClient", _AlwaysContentPolicyClient),
                patch.object(flux_client.time, "sleep") as sleep_mock,
            ):
                with tempfile.TemporaryDirectory() as tmpdir:
                    media_path = Path(tmpdir)
                    cache_dir = media_path / "cache" / "content-1"
                    cache_dir.mkdir(parents=True)
                    with self.assertRaises(flux_client.ImageContentPolicyViolation):
                        flux_client._call_fal(
                            "some prompt", cache_dir, media_path, model_key="schnell",
                        )
        finally:
            flux_client.settings.fal_key = original_key

        self.assertEqual(_AlwaysContentPolicyClient.calls, 1)
        sleep_mock.assert_not_called()


class PermanentErrorClassifierTest(unittest.TestCase):
    def test_permanent_status_codes(self) -> None:
        with patch.object(
            flux_client.fal_client, "FalClientHTTPError",
            _FakeFalClientHTTPError, create=True,
        ):
            for code in (401, 403, 422):
                exc = _FakeFalClientHTTPError("x", code)
                self.assertTrue(flux_client._is_permanent_fal_error(exc), code)

    def test_transient_status_codes_are_not_permanent(self) -> None:
        with patch.object(
            flux_client.fal_client, "FalClientHTTPError",
            _FakeFalClientHTTPError, create=True,
        ):
            for code in (429, 500, 502, 503, 504):
                exc = _FakeFalClientHTTPError("x", code)
                self.assertFalse(flux_client._is_permanent_fal_error(exc), code)

    def test_generic_exception_is_not_permanent(self) -> None:
        self.assertFalse(flux_client._is_permanent_fal_error(ConnectionResetError("blip")))

    def test_missing_http_error_type_degrades_to_not_permanent(self) -> None:
        """When the installed fal_client SDK (or a test stub) doesn't expose
        FalClientHTTPError at all, the classifier must degrade to "not
        permanent" (transient, retried) rather than raising AttributeError."""
        with patch.object(flux_client, "fal_client", types.SimpleNamespace()):
            self.assertFalse(flux_client._is_permanent_fal_error(RuntimeError("x")))


if __name__ == "__main__":
    unittest.main()
