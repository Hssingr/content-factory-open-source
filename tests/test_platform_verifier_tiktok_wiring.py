"""Proves app.services.platform_verifier._verify_tiktok is really wired to
app.services.tiktok_client.verify_credentials — not a stub returning True
unconditionally (the state every verifier was in before this change).
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from app.services import platform_verifier


class TestTikTokVerifierWiring(unittest.TestCase):
    def test_delegates_to_tiktok_client_and_returns_true(self):
        creds = {"access_token": "AT", "open_id": "OID"}
        with patch(
            "app.services.platform_verifier.tiktok_client.verify_credentials", return_value=True
        ) as mock_verify:
            result = platform_verifier.verify("tiktok", creds)
        self.assertTrue(result)
        mock_verify.assert_called_once_with(creds)

    def test_delegates_and_returns_false_on_failed_verification(self):
        with patch("app.services.platform_verifier.tiktok_client.verify_credentials", return_value=False):
            self.assertFalse(platform_verifier.verify("tiktok", {"access_token": "AT", "open_id": "OID"}))

    def test_platform_key_is_case_insensitive(self):
        with patch("app.services.platform_verifier.tiktok_client.verify_credentials", return_value=True) as mock_verify:
            self.assertTrue(platform_verifier.verify("TikTok", {}))
        mock_verify.assert_called_once()

    def test_unknown_platform_raises(self):
        with self.assertRaises(ValueError):
            platform_verifier.verify("snapchat", {})

    def test_other_platforms_remain_stubbed_true_for_now(self):
        # Documents current state so this test starts failing (correctly)
        # the moment a future roadmap phase wires up a real verifier for
        # one of these — a deliberate tripwire, not an endorsement.
        self.assertTrue(platform_verifier.verify("youtube", {}))
        self.assertTrue(platform_verifier.verify("facebook", {}))
        self.assertTrue(platform_verifier.verify("instagram", {}))


if __name__ == "__main__":
    unittest.main()
