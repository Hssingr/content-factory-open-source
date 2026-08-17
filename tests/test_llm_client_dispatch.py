"""Runtime proof that app/services/llm_client.py actually dispatches to the
correct provider adapter (roadmaps/llm_provider_switch_roadmap.md §8/§19.4).

A static/AST check that llm_client.py imports both anthropic_llm_client and
openai_llm_client is not proof it dispatches correctly — data flowing
through more than one function before being observed (here: settings ->
_resolve_provider() -> an if/elif branch -> one of two adapter modules) is
exactly the class of change CLAUDE.md §19.4 requires a real runtime proof
for, not just a shape check.

Each test poisons the adapter that must NOT be reached (raises
AssertionError if its function is called at all) and asserts the expected
adapter's function was called exactly once with the right arguments. The
poisoned/asserted boundary is each adapter's own top-level call_claude*/
call_gpt* function, not _get_client() — this test's job is proving the
DISPATCH decision only; each adapter's own internal retry/parsing/
truncation correctness already has full, separate coverage in
tests/test_claude_call_empty_block_retry.py, tests/test_claude_structured_truncation.py,
and tests/test_openai_llm_client.py. Testing at the layer directly below the
one under test (mirrors the convention already used for the TikTok OAuth
router tests, CLAUDE.md §8.10) avoids redundantly re-proving those adapters'
internals a second time here.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from app.services import anthropic_llm_client, llm_client, openai_llm_client

_SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}


def _poison(module, attr_name):
    """Raises AssertionError (not a generic mock error) if the wrong
    adapter's entrypoint is ever reached — makes a dispatch-routing bug
    fail with an unambiguous message rather than an unrelated TypeError."""
    def _raise(*args, **kwargs):
        raise AssertionError(f"{module.__name__}.{attr_name} must not be reached for this provider")
    return patch.object(module, attr_name, side_effect=_raise)


class CallLlmDispatchTest(unittest.TestCase):
    def test_anthropic_provider_routes_to_the_anthropic_adapter_only(self) -> None:
        from app.config import settings
        with patch.multiple(settings, llm_provider="anthropic"), \
             patch.object(anthropic_llm_client, "call_claude", return_value="claude answer") as mock_claude, \
             _poison(openai_llm_client, "call_gpt"):
            result = llm_client.call_llm("sys", "user", max_tokens=99, task="short_episode_script", model_override="x")

        self.assertEqual(result, "claude answer")
        mock_claude.assert_called_once_with("sys", "user", 99, task="short_episode_script", model_override="x", temperature=0.7)

    def test_openai_provider_routes_to_the_openai_adapter_only(self) -> None:
        from app.config import settings
        with patch.multiple(settings, llm_provider="openai"), \
             patch.object(openai_llm_client, "call_gpt", return_value="gpt answer") as mock_gpt, \
             _poison(anthropic_llm_client, "call_claude"):
            result = llm_client.call_llm("sys", "user", max_tokens=99, task="short_episode_script", model_override="x")

        self.assertEqual(result, "gpt answer")
        mock_gpt.assert_called_once_with("sys", "user", 99, task="short_episode_script", model_override="x", temperature=0.7)

    def test_unrecognized_provider_raises_without_calling_either_adapter(self) -> None:
        from app.config import settings
        with patch.multiple(settings, llm_provider="bogus"), \
             _poison(anthropic_llm_client, "call_claude"), \
             _poison(openai_llm_client, "call_gpt"):
            with self.assertRaises(ValueError) as ctx:
                llm_client.call_llm("sys", "user", task="short_episode_script")

        self.assertIn("call_llm", str(ctx.exception))
        self.assertIn("bogus", str(ctx.exception))


class CallLlmStructuredDispatchTest(unittest.TestCase):
    def test_anthropic_provider_routes_structured_call_to_the_anthropic_adapter_only(self) -> None:
        from app.config import settings
        fake_usage = {"input_tokens": 1, "output_tokens": 1, "cache_read_input_tokens": 0}
        with patch.multiple(settings, llm_provider="anthropic"), \
             patch.object(
                 anthropic_llm_client, "call_claude_structured_with_usage",
                 return_value=({"a": "claude"}, fake_usage),
             ) as mock_claude, \
             _poison(openai_llm_client, "call_gpt_structured_with_usage"):
            result = llm_client.call_llm_structured(
                task="channel_research", system_prompt="sys", user_message="user",
                schema_name="s", input_schema=_SCHEMA,
            )

        self.assertEqual(result, {"a": "claude"})
        mock_claude.assert_called_once()

    def test_openai_provider_routes_structured_call_to_the_openai_adapter_only(self) -> None:
        from app.config import settings
        fake_usage = {"input_tokens": 1, "output_tokens": 1, "cache_read_input_tokens": 0}
        with patch.multiple(settings, llm_provider="openai"), \
             patch.object(
                 openai_llm_client, "call_gpt_structured_with_usage",
                 return_value=({"a": "gpt"}, fake_usage),
             ) as mock_gpt, \
             _poison(anthropic_llm_client, "call_claude_structured_with_usage"):
            result = llm_client.call_llm_structured(
                task="channel_research", system_prompt="sys", user_message="user",
                schema_name="s", input_schema=_SCHEMA,
            )

        self.assertEqual(result, {"a": "gpt"})
        mock_gpt.assert_called_once()

    def test_unrecognized_provider_raises_without_calling_either_adapter(self) -> None:
        from app.config import settings
        with patch.multiple(settings, llm_provider="bogus"), \
             _poison(anthropic_llm_client, "call_claude_structured_with_usage"), \
             _poison(openai_llm_client, "call_gpt_structured_with_usage"):
            with self.assertRaises(ValueError) as ctx:
                llm_client.call_llm_structured(
                    task="channel_research", system_prompt="sys", user_message="user",
                    schema_name="s", input_schema=_SCHEMA,
                )

        self.assertIn("bogus", str(ctx.exception))


class CallLlmWithToolsAlwaysAnthropicTest(unittest.TestCase):
    """§5's Option A: story_research's only implementation is the Anthropic
    adapter, and call_llm_with_tools must reach it regardless of
    settings.llm_provider — proven for both provider settings, not assumed."""

    def _assert_always_reaches_anthropic(self, provider: str) -> None:
        from app.config import settings
        with patch.multiple(settings, llm_provider=provider), \
             patch.object(anthropic_llm_client, "call_claude_with_tools", return_value="search result") as mock_claude:
            result = llm_client.call_llm_with_tools(
                "sys", "user", tools=[{"type": "web_search_20250305", "name": "web_search"}],
                task="story_research",
            )

        self.assertEqual(result, "search result")
        mock_claude.assert_called_once()

    def test_reaches_anthropic_when_provider_is_anthropic(self) -> None:
        self._assert_always_reaches_anthropic("anthropic")

    def test_still_reaches_anthropic_when_provider_is_openai(self) -> None:
        self._assert_always_reaches_anthropic("openai")


if __name__ == "__main__":
    unittest.main()
