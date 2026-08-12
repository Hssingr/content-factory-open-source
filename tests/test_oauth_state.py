"""Runtime proof for app.services.oauth_state — the signed, short-lived
state token every OAuth "Connect <platform>" flow uses to carry which
(channel_id, language, platform) a provider's redirect belongs to.

No mocking at all: this exercises the real Fernet round trip (via
app.services.crypto, which already has a real FERNET_KEY in this repo's
.env) including one real short-elapsed-time expiry check — CLAUDE.md §19.4
treats "a value that must survive a round trip through more than one
function" as needing a real runtime proof, not just a shape assertion.
"""

from __future__ import annotations

import time
import unittest
import uuid

from app.services import oauth_state


class TestBuildAndParseState(unittest.TestCase):
    def test_round_trip(self):
        channel_id = uuid.uuid4()
        state = oauth_state.build_state(channel_id, "en", "tiktok")
        payload = oauth_state.parse_state(state)
        self.assertEqual(payload, {"channel_id": str(channel_id), "language": "en", "platform": "tiktok"})

    def test_two_channels_produce_different_tokens(self):
        state_a = oauth_state.build_state(uuid.uuid4(), "en", "tiktok")
        state_b = oauth_state.build_state(uuid.uuid4(), "en", "tiktok")
        self.assertNotEqual(state_a, state_b)

    def test_parse_rejects_garbage(self):
        self.assertIsNone(oauth_state.parse_state("not-a-real-fernet-token"))

    def test_parse_rejects_empty_string(self):
        self.assertIsNone(oauth_state.parse_state(""))

    def test_parse_rejects_a_token_encrypted_for_something_else(self):
        # A real Fernet token, just not one built by build_state — proves
        # the shape/required-key validation, not only decrypt failure.
        from app.services import crypto
        stray_token = crypto.encrypt("just a plain string, not JSON")
        self.assertIsNone(oauth_state.parse_state(stray_token))

    def test_parse_rejects_expired_token(self):
        state = oauth_state.build_state(uuid.uuid4(), "en", "tiktok")
        # Fernet's embedded timestamp has whole-second granularity and its
        # ttl check is `elapsed > ttl` — sleeping only slightly past 1s can
        # still round down to an elapsed delta of exactly 1, which does not
        # exceed ttl=1. A 2.2s sleep guarantees a >1s elapsed delta.
        time.sleep(2.2)
        self.assertIsNone(oauth_state.parse_state(state, ttl=1))

    def test_still_valid_state_within_ttl(self):
        state = oauth_state.build_state(uuid.uuid4(), "en", "tiktok")
        self.assertIsNotNone(oauth_state.parse_state(state, ttl=600))


if __name__ == "__main__":
    unittest.main()
