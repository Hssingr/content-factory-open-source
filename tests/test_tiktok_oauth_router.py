"""Runtime proof for the TikTok "Connect" OAuth router
(app/agents/agent1_setup/routers/oauth.py) — the real HTTP wiring between
the connect redirect, the callback's state/code/error handling, and
persistence.

No live TikTok calls (CLAUDE.md §19.1): only
``app.agents.agent1_setup.routers.oauth.tiktok_client``'s network-touching
functions are mocked. Persistence is verified by mocking
``channels_service.save_credential`` and asserting its exact call
arguments — the pre-existing "layer directly below the one under test"
convention already established in
tests/test_agent6_scheduler_and_approval.py — rather than reimplementing
SQLAlchemy query semantics in a fake; that function itself is unmodified,
already-relied-upon code (every other platform's manual-paste credential
flow already goes through it).

Everything else — state building/parsing, authorize-URL construction, the
error/no-code/bad-state/exchange-failure/verify-failure branches, and the
exact shape of what would be persisted on success (including a real
crypto.decrypt() round trip of the "encrypted" string) — executes for real.
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from fastapi.testclient import TestClient

from app.main import app
from app.services import crypto, oauth_state, tiktok_client

client = TestClient(app, follow_redirects=False)

_ROUTE_PREFIX = "app.agents.agent1_setup.routers.oauth"


def _patched_settings():
    return patch.multiple(
        tiktok_client.settings,
        tiktok_client_key="CK", tiktok_client_secret="CS",
        public_base_url="https://backend.example.com",
        frontend_base_url="https://frontend.example.com",
    )


class TestTikTokConnect(unittest.TestCase):
    def test_redirects_to_tiktok_with_valid_state(self):
        channel_id = "11111111-1111-1111-1111-111111111111"
        with _patched_settings():
            response = client.get(f"/api/agent1/channels/{channel_id}/tiktok/connect?language=en")

        self.assertIn(response.status_code, (302, 307))
        location = response.headers["location"]
        self.assertTrue(location.startswith("https://www.tiktok.com/v2/auth/authorize/?"))

        params = parse_qs(urlparse(location).query)
        self.assertEqual(params["client_key"], ["CK"])
        self.assertEqual(params["response_type"], ["code"])
        self.assertEqual(
            params["redirect_uri"], ["https://backend.example.com/api/agent1/oauth/tiktok/callback"]
        )
        payload = oauth_state.parse_state(params["state"][0])
        self.assertEqual(payload, {"channel_id": channel_id, "language": "en", "platform": "tiktok"})

    def test_missing_client_key_returns_friendly_popup_not_a_500(self):
        # Real production bug: an operator clicked "Connect TikTok" before
        # ever setting TIKTOK_CLIENT_KEY/SECRET in .env and got an unhandled
        # 500 with a raw traceback in the popup window instead of a message
        # telling them what to do.
        channel_id = "11111111-1111-1111-1111-111111111111"
        with patch.object(tiktok_client.settings, "tiktok_client_key", ""), \
             patch.object(tiktok_client.settings, "tiktok_client_secret", ""):
            response = client.get(f"/api/agent1/channels/{channel_id}/tiktok/connect?language=en")

        self.assertEqual(response.status_code, 200)
        self.assertIn('"status": "error"', response.text)
        self.assertIn("TIKTOK_CLIENT_KEY", response.text)


class TestTikTokCallback(unittest.TestCase):
    def setUp(self):
        self._settings_patch = _patched_settings()
        self._settings_patch.start()
        self.addCleanup(self._settings_patch.stop)
        self.channel_id = "22222222-2222-2222-2222-222222222222"
        self.state = oauth_state.build_state(self.channel_id, "en", "tiktok")

    def _get(self, **params):
        return client.get("/api/agent1/oauth/tiktok/callback", params=params)

    def _assert_error_popup(self, response, save_mock):
        self.assertEqual(response.status_code, 200)
        self.assertIn('"status": "error"', response.text)
        save_mock.assert_not_called()

    def test_denied_consent_never_touches_persistence(self):
        with patch(f"{_ROUTE_PREFIX}.channels_service.save_credential") as save_mock:
            response = self._get(error="access_denied", error_description="user declined", state=self.state)
        self._assert_error_popup(response, save_mock)
        self.assertIn("user declined", response.text)

    def test_missing_state_is_rejected(self):
        with patch(f"{_ROUTE_PREFIX}.channels_service.save_credential") as save_mock:
            response = self._get(code="AUTHCODE")
        self._assert_error_popup(response, save_mock)

    def test_tampered_state_is_rejected(self):
        with patch(f"{_ROUTE_PREFIX}.channels_service.save_credential") as save_mock:
            response = self._get(code="AUTHCODE", state=self.state + "tampered")
        self._assert_error_popup(response, save_mock)

    def test_missing_code_is_rejected(self):
        with patch(f"{_ROUTE_PREFIX}.channels_service.save_credential") as save_mock:
            response = self._get(state=self.state)
        self._assert_error_popup(response, save_mock)

    def test_token_exchange_failure_never_persists(self):
        with patch(f"{_ROUTE_PREFIX}.channels_service.save_credential") as save_mock, \
             patch(f"{_ROUTE_PREFIX}.tiktok_client.exchange_code_for_token",
                   side_effect=tiktok_client.TikTokAuthError("bad code")):
            response = self._get(code="AUTHCODE", state=self.state)
        self._assert_error_popup(response, save_mock)

    def test_post_exchange_verification_failure_never_persists(self):
        token_response = {
            "access_token": "AT", "open_id": "OID", "expires_in": 86400,
            "refresh_token": "RT", "refresh_expires_in": 31536000, "scope": "s",
        }
        with patch(f"{_ROUTE_PREFIX}.channels_service.save_credential") as save_mock, \
             patch(f"{_ROUTE_PREFIX}.tiktok_client.exchange_code_for_token", return_value=token_response), \
             patch(f"{_ROUTE_PREFIX}.tiktok_client.fetch_user_info", return_value=None):
            response = self._get(code="AUTHCODE", state=self.state)
        self._assert_error_popup(response, save_mock)

    def test_post_exchange_open_id_mismatch_never_persists(self):
        # A real, if unlikely, integrity signal: the token endpoint's
        # open_id and user/info's own open_id must agree.
        token_response = {
            "access_token": "AT", "open_id": "OID", "expires_in": 86400,
            "refresh_token": "RT", "refresh_expires_in": 31536000, "scope": "s",
        }
        with patch(f"{_ROUTE_PREFIX}.channels_service.save_credential") as save_mock, \
             patch(f"{_ROUTE_PREFIX}.tiktok_client.exchange_code_for_token", return_value=token_response), \
             patch(f"{_ROUTE_PREFIX}.tiktok_client.fetch_user_info", return_value={"open_id": "SOMETHING_ELSE"}):
            response = self._get(code="AUTHCODE", state=self.state)
        self._assert_error_popup(response, save_mock)

    def test_channel_not_found_reports_error(self):
        token_response = {
            "access_token": "AT", "open_id": "OID", "expires_in": 86400,
            "refresh_token": "RT", "refresh_expires_in": 31536000, "scope": "s",
        }
        with patch(f"{_ROUTE_PREFIX}.channels_service.save_credential", return_value=None) as save_mock, \
             patch(f"{_ROUTE_PREFIX}.tiktok_client.exchange_code_for_token", return_value=token_response), \
             patch(f"{_ROUTE_PREFIX}.tiktok_client.fetch_user_info", return_value={"open_id": "OID", "display_name": "handle"}):
            response = self._get(code="AUTHCODE", state=self.state)
        self.assertEqual(response.status_code, 200)
        self.assertIn('"status": "error"', response.text)
        save_mock.assert_called_once()

    def test_happy_path_persists_expected_credentials_and_reports_success(self):
        token_response = {
            "access_token": "AT", "open_id": "OID", "expires_in": 86400,
            "refresh_token": "RT", "refresh_expires_in": 31536000,
            "scope": "user.info.basic,video.publish",
        }
        with patch(f"{_ROUTE_PREFIX}.channels_service.save_credential", return_value=object()) as save_mock, \
             patch(f"{_ROUTE_PREFIX}.tiktok_client.exchange_code_for_token", return_value=token_response), \
             patch(f"{_ROUTE_PREFIX}.tiktok_client.fetch_user_info", return_value={"open_id": "OID", "display_name": "my_handle"}):
            response = self._get(code="AUTHCODE", state=self.state)

        self.assertEqual(response.status_code, 200)
        self.assertIn('"status": "success"', response.text)
        self.assertIn('"platform": "tiktok"', response.text)
        # The popup payload carries the connected account's identity so the
        # frontend can show it immediately, without a follow-up fetch.
        self.assertIn('"platform_channel_id": "my_handle"', response.text)

        save_mock.assert_called_once()
        args, kwargs = save_mock.call_args
        # save_credential(db, channel_id, data, encrypted, verified=True)
        _, channel_id_arg, data_arg, encrypted_arg = args[:4]
        self.assertEqual(str(channel_id_arg), self.channel_id)
        self.assertEqual(data_arg.platform, "tiktok")
        self.assertEqual(data_arg.language, "en")
        # platform_channel_id is the human-readable @handle, not the opaque
        # open_id — the real gap this closes (an operator previously had no
        # way to see which TikTok account a verified row was connected to).
        self.assertEqual(data_arg.platform_channel_id, "my_handle")
        self.assertTrue(kwargs.get("verified") or (len(args) > 4 and args[4] is True))

        # The stored blob really is Fernet-encrypted (a raw JSON dict would
        # fail to decrypt at all) and decrypts back to exactly what
        # build_credentials_from_token_response would produce from this
        # token_response, plus the captured display_name.
        with self.assertRaises(ValueError):
            json.loads(encrypted_arg)  # not plaintext JSON
        decrypted = json.loads(crypto.decrypt(encrypted_arg))
        self.assertEqual(decrypted["access_token"], "AT")
        self.assertEqual(decrypted["open_id"], "OID")
        self.assertEqual(decrypted["refresh_token"], "RT")
        self.assertEqual(decrypted["display_name"], "my_handle")
        self.assertIsNotNone(decrypted["access_token_expires_at"])

    def test_happy_path_falls_back_to_open_id_when_display_name_empty(self):
        token_response = {
            "access_token": "AT", "open_id": "OID", "expires_in": 86400,
            "refresh_token": "RT", "refresh_expires_in": 31536000, "scope": "s",
        }
        with patch(f"{_ROUTE_PREFIX}.channels_service.save_credential", return_value=object()) as save_mock, \
             patch(f"{_ROUTE_PREFIX}.tiktok_client.exchange_code_for_token", return_value=token_response), \
             patch(f"{_ROUTE_PREFIX}.tiktok_client.fetch_user_info", return_value={"open_id": "OID", "display_name": ""}):
            response = self._get(code="AUTHCODE", state=self.state)

        self.assertEqual(response.status_code, 200)
        args, _ = save_mock.call_args
        self.assertEqual(args[2].platform_channel_id, "OID")


if __name__ == "__main__":
    unittest.main()
