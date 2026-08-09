"""Runtime proof for Agent 1's ElevenLabs voice-catalog browsing
(app/agents/agent1_setup/services/elevenlabs_voices.py) — paginated,
filtered voice search used by the setup UI's VoicePicker so an operator can
find a real Voice ID instead of pasting one blindly (CLAUDE.md §8/§8.4).
ElevenLabs is this pipeline's sole TTS provider (CLAUDE.md §2/§10.3 — Phase
0 of code_report/elevenlabs_audio_design_roadmap.md removed Cartesia
support entirely, including cartesia_voices.py and its test coverage).

No live API calls (CLAUDE.md §19.1): the ElevenLabs SDK boundary is stubbed
by patching `elevenlabs_voices.elevenlabs_client.get_client` to return a
fake client object exposing the same `.voices.get_shared(...)` call shape
the real SDK uses (verified directly against the installed
`elevenlabs==2.51.0` package's `elevenlabs/voices/client.py`).
"""

from __future__ import annotations

import types
import unittest
from unittest.mock import patch

from app.agents.agent1_setup.services import elevenlabs_voices


class _FakeVoice:
    def __init__(self, **kwargs) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


class _FakeSharedVoicesResponse:
    def __init__(self, voices, has_more) -> None:
        self.voices = voices
        self.has_more = has_more


class _FakeVoicesClient:
    def __init__(self, response: _FakeSharedVoicesResponse, capture: dict) -> None:
        self._response = response
        self._capture = capture

    def get_shared(self, **kwargs):
        self._capture.update(kwargs)
        return self._response


class ElevenLabsVoiceBrowsingTest(unittest.TestCase):
    def test_missing_api_key_fails_open_without_a_network_call(self) -> None:
        def raise_missing_key():
            raise RuntimeError("ELEVENLABS_API_KEY is not set")

        with patch.object(elevenlabs_voices.elevenlabs_client, "get_client", raise_missing_key):
            result = elevenlabs_voices.list_shared_voices(search="ann")

        self.assertEqual(result, {"voices": [], "has_more": False, "next_cursor": None})

    def test_successful_response_is_normalized_and_params_forwarded(self) -> None:
        fake_voice = _FakeVoice(
            voice_id="el-voice-1", name="Rachel", description=None,
            descriptive="calm", gender="female", language="en",
            accent="american", age="young", preview_url="https://cdn.example/rachel.mp3",
        )
        capture: dict = {}
        fake_client = types.SimpleNamespace(
            voices=_FakeVoicesClient(_FakeSharedVoicesResponse([fake_voice], has_more=True), capture)
        )

        with patch.object(elevenlabs_voices.elevenlabs_client, "get_client", lambda: fake_client):
            result = elevenlabs_voices.list_shared_voices(
                search="ann", gender="female", age="young", accent="american",
                language="en", use_case="narration", page_size=15, cursor="2",
            )

        self.assertEqual(capture["page_size"], 15)
        self.assertEqual(capture["page"], 2)
        self.assertEqual(capture["search"], "ann")
        self.assertEqual(capture["gender"], "female")
        self.assertEqual(capture["age"], "young")
        self.assertEqual(capture["accent"], "american")
        self.assertEqual(capture["language"], "en")
        self.assertEqual(capture["use_cases"], ["narration"])

        self.assertEqual(result["has_more"], True)
        self.assertEqual(result["next_cursor"], "3")
        voice = result["voices"][0]
        self.assertEqual(voice["voice_id"], "el-voice-1")
        self.assertEqual(voice["name"], "Rachel")
        # None description falls back to descriptive
        self.assertEqual(voice["description"], "calm")
        self.assertEqual(voice["gender"], "female")
        self.assertEqual(voice["accent"], "american")
        self.assertEqual(voice["age"], "young")
        self.assertEqual(voice["provider"], "elevenlabs")

    def test_no_more_pages_yields_null_next_cursor(self) -> None:
        fake_client = types.SimpleNamespace(
            voices=_FakeVoicesClient(_FakeSharedVoicesResponse([], has_more=False), {})
        )
        with patch.object(elevenlabs_voices.elevenlabs_client, "get_client", lambda: fake_client):
            result = elevenlabs_voices.list_shared_voices()

        self.assertEqual(result["has_more"], False)
        self.assertIsNone(result["next_cursor"])

    def test_malformed_cursor_falls_back_to_first_page(self) -> None:
        capture: dict = {}
        fake_client = types.SimpleNamespace(
            voices=_FakeVoicesClient(_FakeSharedVoicesResponse([], has_more=False), capture)
        )
        with patch.object(elevenlabs_voices.elevenlabs_client, "get_client", lambda: fake_client):
            elevenlabs_voices.list_shared_voices(cursor="not-a-number")

        self.assertEqual(capture["page"], 0)

    def test_request_failure_fails_open(self) -> None:
        class RaisingVoicesClient:
            def get_shared(self, **kwargs):
                raise RuntimeError("simulated API failure")

        fake_client = types.SimpleNamespace(voices=RaisingVoicesClient())
        with patch.object(elevenlabs_voices.elevenlabs_client, "get_client", lambda: fake_client):
            result = elevenlabs_voices.list_shared_voices()

        self.assertEqual(result, {"voices": [], "has_more": False, "next_cursor": None})


if __name__ == "__main__":
    unittest.main()
