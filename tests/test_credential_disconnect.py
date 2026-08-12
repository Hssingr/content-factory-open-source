"""Runtime proof for the "Disconnect" credential flow — the real gap a
production run surfaced: a verified platform row showed only a "✓ Verified"
badge with no way to tell which account it was connected to, and no way to
switch accounts short of editing the database by hand.

Covers app.agents.agent1_setup.services.channels.clear_credential() directly
(a real in-memory fake DB — same _FakeQuery/.filter() convention already
established in tests/test_agent6_scheduler_and_approval.py, since
clear_credential() calls the same selectinload-heavy _load() every other
save/verify service function in this file already uses) and the
POST .../credentials/disconnect router endpoint via FastAPI's TestClient
with that fake DB dependency-injected.

No live external calls anywhere in this file (CLAUDE.md §19.1).
"""

from __future__ import annotations

import unittest
import uuid

from fastapi.testclient import TestClient

from app.agents.agent1_setup.services import channels as channels_service
from app.database import get_db
from app.main import app
from app.models import Channel, ChannelPlatform
from app.schemas.channel import VerifyCredential


# ── Minimal fake DB supporting real SQLAlchemy .filter() expressions
#    (equality only — the only shape every function in channels.py uses),
#    plus .filter_by(), .options() (a no-op), .get(), .add(), .commit().

class _FakeQuery:
    def __init__(self, rows: list) -> None:
        self.rows = list(rows)

    def options(self, *args) -> "_FakeQuery":
        return self  # selectinload() hints are irrelevant for plain in-memory objects

    def filter(self, *conditions) -> "_FakeQuery":
        rows = self.rows
        for cond in conditions:
            key = cond.left.key
            value = cond.right.value
            rows = [r for r in rows if getattr(r, key, None) == value]
        return _FakeQuery(rows)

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
    # active/watermark_opacity set explicitly — ChannelResponse requires both
    # as non-optional, and a transient (non-session-bound) ORM object leaves
    # any column not passed to the constructor as plain None, not its real
    # DB-side default. The relationship collections (platforms/languages/
    # voices/sources/publish_timings) are all required lists on
    # ChannelResponse too — a transient object's relationship attribute
    # lazy-inits to empty (no real _load()-style selectinload runs against
    # this fake), so every one is set explicitly rather than left to that
    # default, mirroring exactly what a real _load() call would return.
    channel = Channel(
        id=channel_id, user_id=uuid.uuid4(), name="Ch", niche="n", tone="t",
        active=False, watermark_opacity=0.55,
    )
    channel.platforms = []
    channel.languages = []
    channel.voices = []
    channel.sources = []
    channel.publish_timings = []
    return channel


def _connected_tiktok_row(channel_id, language="en") -> ChannelPlatform:
    return ChannelPlatform(
        id=uuid.uuid4(), channel_id=channel_id, language=language, platform="tiktok",
        platform_channel_id="my_handle", credentials_encrypted="ENCRYPTED_BLOB",
        verified=True, active=True,
    )


class TestClearCredentialService(unittest.TestCase):
    def setUp(self):
        self.channel_id = uuid.uuid4()
        self.db = _FakeDb()
        self.db.add(_channel(self.channel_id))

    def test_clears_a_connected_row(self):
        row = _connected_tiktok_row(self.channel_id)
        self.db.add(row)

        result = channels_service.clear_credential(
            self.db, self.channel_id, VerifyCredential(language="en", platform="tiktok"),
        )

        self.assertIsNotNone(result)
        self.assertIsNone(row.credentials_encrypted)
        self.assertIsNone(row.platform_channel_id)
        self.assertFalse(row.verified)
        self.assertFalse(row.active)

    def test_is_a_noop_when_nothing_was_ever_connected(self):
        # No ChannelPlatform row exists at all for (en, tiktok) — must not
        # raise, must still return the channel (not None).
        result = channels_service.clear_credential(
            self.db, self.channel_id, VerifyCredential(language="en", platform="tiktok"),
        )
        self.assertIsNotNone(result)

    def test_returns_none_for_unknown_channel(self):
        result = channels_service.clear_credential(
            self.db, uuid.uuid4(), VerifyCredential(language="en", platform="tiktok"),
        )
        self.assertIsNone(result)

    def test_only_clears_the_matching_language_row(self):
        en_row = _connected_tiktok_row(self.channel_id, language="en")
        fr_row = _connected_tiktok_row(self.channel_id, language="fr")
        self.db.add(en_row)
        self.db.add(fr_row)

        channels_service.clear_credential(
            self.db, self.channel_id, VerifyCredential(language="en", platform="tiktok"),
        )

        self.assertIsNone(en_row.credentials_encrypted)
        self.assertEqual(fr_row.credentials_encrypted, "ENCRYPTED_BLOB")
        self.assertTrue(fr_row.verified)


class TestDisconnectRouter(unittest.TestCase):
    def setUp(self):
        self.channel_id = uuid.uuid4()
        self.db = _FakeDb()
        self.channel = _channel(self.channel_id)
        self.row = _connected_tiktok_row(self.channel_id)
        self.channel.platforms = [self.row]  # this fake DB does not auto-wire relationships
        self.db.add(self.channel)
        self.db.add(self.row)
        app.dependency_overrides[get_db] = lambda: self.db
        self.addCleanup(app.dependency_overrides.pop, get_db, None)
        self.client = TestClient(app)

    def test_disconnect_clears_the_row_and_returns_200(self):
        response = self.client.post(
            f"/api/agent1/channels/{self.channel_id}/credentials/disconnect",
            json={"language": "en", "platform": "tiktok"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(self.row.credentials_encrypted)
        self.assertFalse(self.row.verified)

        body = response.json()
        platform_row = next(p for p in body["platforms"] if p["platform"] == "tiktok" and p["language"] == "en")
        self.assertFalse(platform_row["verified"])
        self.assertIsNone(platform_row["platform_channel_id"])

    def test_disconnect_unknown_channel_is_404(self):
        response = self.client.post(
            f"/api/agent1/channels/{uuid.uuid4()}/credentials/disconnect",
            json={"language": "en", "platform": "tiktok"},
        )
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
