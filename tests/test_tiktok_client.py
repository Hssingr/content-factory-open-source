"""Runtime proof for app.services.tiktok_client — the TikTok OAuth
authorize-URL builder, token exchange/refresh, user-info verification call,
and the pure token-response-to-stored-credentials transform.

No live API calls (CLAUDE.md §19.1): only ``tiktok_client.httpx.post``/
``.get`` are ever mocked — every other line (URL construction, request
shape, error-shape handling, expiry-timestamp math) executes for real.
"""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import httpx as real_httpx

from app.services import tiktok_client


class _FakeResponse:
    def __init__(self, status_code: int, json_body: dict, text: str = ""):
        self.status_code = status_code
        self._json_body = json_body
        self.text = text or str(json_body)

    def json(self) -> dict:
        return self._json_body


def _settings_patch(**overrides):
    defaults = {"tiktok_client_key": "CK", "tiktok_client_secret": "CS", "public_base_url": "https://example.com"}
    defaults.update(overrides)
    return patch.multiple(tiktok_client.settings, **defaults)


class TestBuildAuthorizeUrl(unittest.TestCase):
    def test_includes_required_params(self):
        with _settings_patch():
            url = tiktok_client.build_authorize_url("STATE123")
        self.assertTrue(url.startswith("https://www.tiktok.com/v2/auth/authorize/?"))
        self.assertIn("client_key=CK", url)
        self.assertIn("response_type=code", url)
        self.assertIn("state=STATE123", url)
        self.assertIn("scope=user.info.basic", url)
        self.assertIn(
            "redirect_uri=https%3A%2F%2Fexample.com%2Fapi%2Fagent1%2Foauth%2Ftiktok%2Fcallback", url,
        )

    def test_raises_without_client_key(self):
        with patch.object(tiktok_client.settings, "tiktok_client_key", ""):
            with self.assertRaises(RuntimeError):
                tiktok_client.build_authorize_url("STATE123")


class TestExchangeCodeForToken(unittest.TestCase):
    def test_success_returns_raw_body(self):
        fake_body = {
            "access_token": "AT", "expires_in": 86400, "open_id": "OID",
            "refresh_expires_in": 31536000, "refresh_token": "RT",
            "scope": "user.info.basic,video.publish", "token_type": "Bearer",
        }
        with _settings_patch(), patch.object(
            tiktok_client.httpx, "post", return_value=_FakeResponse(200, fake_body)
        ) as mock_post:
            result = tiktok_client.exchange_code_for_token("CODE")

        self.assertEqual(result, fake_body)
        _, kwargs = mock_post.call_args
        # Form-encoded, not JSON — TikTok's token endpoint rejects a JSON body.
        self.assertEqual(kwargs["headers"]["Content-Type"], "application/x-www-form-urlencoded")
        self.assertEqual(kwargs["data"]["grant_type"], "authorization_code")
        self.assertEqual(kwargs["data"]["code"], "CODE")
        self.assertEqual(kwargs["data"]["redirect_uri"], "https://example.com/api/agent1/oauth/tiktok/callback")

    def test_flat_error_shape_raises(self):
        # The token endpoint's error shape is flat, unlike every other v2
        # endpoint's {"data": ..., "error": {"code": ...}} wrapper.
        fake_body = {"error": "invalid_grant", "error_description": "code expired", "log_id": "abc"}
        with _settings_patch(), patch.object(tiktok_client.httpx, "post", return_value=_FakeResponse(400, fake_body)):
            with self.assertRaises(tiktok_client.TikTokAuthError) as ctx:
                tiktok_client.exchange_code_for_token("CODE")
        self.assertIn("code expired", str(ctx.exception))

    def test_transport_error_raises(self):
        with _settings_patch(), patch.object(tiktok_client.httpx, "post", side_effect=real_httpx.ConnectError("boom")):
            with self.assertRaises(tiktok_client.TikTokAuthError):
                tiktok_client.exchange_code_for_token("CODE")

    def test_missing_client_credentials_raises_before_any_network_call(self):
        with patch.object(tiktok_client.settings, "tiktok_client_key", ""), \
             patch.object(tiktok_client.settings, "tiktok_client_secret", ""), \
             patch.object(tiktok_client.httpx, "post") as mock_post:
            with self.assertRaises(tiktok_client.TikTokAuthError):
                tiktok_client.exchange_code_for_token("CODE")
        mock_post.assert_not_called()


class TestRefreshAccessToken(unittest.TestCase):
    def test_uses_refresh_token_grant_and_rotates_token(self):
        fake_body = {
            "access_token": "AT2", "expires_in": 86400, "open_id": "OID",
            "refresh_token": "RT2", "refresh_expires_in": 31536000, "scope": "s",
        }
        with _settings_patch(), patch.object(
            tiktok_client.httpx, "post", return_value=_FakeResponse(200, fake_body)
        ) as mock_post:
            result = tiktok_client.refresh_access_token("OLD_RT")

        self.assertEqual(result["access_token"], "AT2")
        self.assertEqual(result["refresh_token"], "RT2")
        _, kwargs = mock_post.call_args
        self.assertEqual(kwargs["data"]["grant_type"], "refresh_token")
        self.assertEqual(kwargs["data"]["refresh_token"], "OLD_RT")
        self.assertNotIn("code", kwargs["data"])


class TestBuildCredentialsFromTokenResponse(unittest.TestCase):
    def test_shape_and_expiry_math(self):
        token_response = {
            "access_token": "AT", "expires_in": 86400, "open_id": "OID",
            "refresh_expires_in": 31536000, "refresh_token": "RT",
            "scope": "user.info.basic,video.publish",
        }
        before = datetime.now(timezone.utc)
        creds = tiktok_client.build_credentials_from_token_response(token_response)
        after = datetime.now(timezone.utc)

        self.assertEqual(creds["open_id"], "OID")
        self.assertEqual(creds["access_token"], "AT")
        self.assertEqual(creds["refresh_token"], "RT")
        self.assertEqual(creds["scope"], "user.info.basic,video.publish")

        access_expiry = datetime.fromisoformat(creds["access_token_expires_at"])
        refresh_expiry = datetime.fromisoformat(creds["refresh_token_expires_at"])
        self.assertTrue(before + _seconds(86400 - 2) <= access_expiry <= after + _seconds(86400 + 2))
        self.assertGreater(refresh_expiry, access_expiry)

    def test_zero_expiry_becomes_none_not_epoch(self):
        creds = tiktok_client.build_credentials_from_token_response({"access_token": "AT", "open_id": "OID"})
        self.assertIsNone(creds["access_token_expires_at"])
        self.assertIsNone(creds["refresh_token_expires_at"])


def _seconds(n):
    from datetime import timedelta
    return timedelta(seconds=n)


class TestFetchUserInfo(unittest.TestCase):
    def test_success_returns_user_dict(self):
        body = {
            "data": {"user": {"open_id": "OID", "display_name": "Name"}},
            "error": {"code": "ok", "message": "", "log_id": "x"},
        }
        with patch.object(tiktok_client.httpx, "get", return_value=_FakeResponse(200, body)) as mock_get:
            user = tiktok_client.fetch_user_info("AT")
        self.assertEqual(user, {"open_id": "OID", "display_name": "Name"})
        _, kwargs = mock_get.call_args
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer AT")

    def test_business_error_embedded_in_200_returns_none(self):
        # TikTok's v2 API can return HTTP 200 with a business-logic error in
        # the body — a bare status check would wrongly treat this as success.
        body = {"data": {}, "error": {"code": "access_token_invalid", "message": "bad token", "log_id": "x"}}
        with patch.object(tiktok_client.httpx, "get", return_value=_FakeResponse(200, body)):
            self.assertIsNone(tiktok_client.fetch_user_info("AT"))

    def test_http_error_status_returns_none(self):
        body = {"error": {"code": "access_token_invalid", "message": "expired", "log_id": "x"}}
        with patch.object(tiktok_client.httpx, "get", return_value=_FakeResponse(401, body)):
            self.assertIsNone(tiktok_client.fetch_user_info("AT"))

    def test_transport_error_returns_none(self):
        with patch.object(tiktok_client.httpx, "get", side_effect=real_httpx.ConnectError("boom")):
            self.assertIsNone(tiktok_client.fetch_user_info("AT"))


class TestVerifyCredentials(unittest.TestCase):
    def test_matching_open_id_verifies(self):
        with patch.object(tiktok_client, "fetch_user_info", return_value={"open_id": "OID", "display_name": "n"}):
            self.assertTrue(tiktok_client.verify_credentials({"access_token": "AT", "open_id": "OID"}))

    def test_mismatched_open_id_fails(self):
        with patch.object(tiktok_client, "fetch_user_info", return_value={"open_id": "OTHER"}):
            self.assertFalse(tiktok_client.verify_credentials({"access_token": "AT", "open_id": "OID"}))

    def test_missing_fields_fail_before_any_network_call(self):
        with patch.object(tiktok_client, "fetch_user_info") as mock_fetch:
            self.assertFalse(tiktok_client.verify_credentials({}))
        mock_fetch.assert_not_called()

    def test_user_info_fetch_failure_propagates_as_false(self):
        with patch.object(tiktok_client, "fetch_user_info", return_value=None):
            self.assertFalse(tiktok_client.verify_credentials({"access_token": "AT", "open_id": "OID"}))


if __name__ == "__main__":
    unittest.main()
