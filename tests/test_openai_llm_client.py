"""Runtime proofs for the OpenAI adapter (roadmaps/llm_provider_switch_roadmap.md
§7 Phase 2) — mirrors tests/test_claude_call_empty_block_retry.py and
tests/test_claude_structured_truncation.py's shape for the sibling Anthropic
adapter, proving the OpenAI adapter's own retry/truncation/error-handling
logic without any real API call.

Only the paid OpenAI API boundary (``openai_llm_client._get_client()``) is
stubbed — the real ``call_gpt``/``call_gpt_structured``/
``call_gpt_structured_with_usage`` chain runs unmodified.

SDK exception instances (``openai.RateLimitError`` etc.) are constructed via
``object.__new__()`` rather than their real constructors — those require an
``httpx.Request``/``httpx.Response`` object whose exact shape is not worth
depending on here; this codebase's own except clauses only ever check
``isinstance``/``type(exc).__name__``, never a body/response attribute, so a
bare, uninitialized instance is a faithful and much simpler stand-in.
"""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import openai

from app.services import openai_llm_client

_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
    "required": ["a", "b"],
}


def _make_exc(cls):
    """Bare instance of an SDK exception class for isinstance/except-clause
    matching, without needing its real constructor's argument shape (OpenAI's
    RateLimitError/APIStatusError family require an httpx.Response;
    APIConnectionError/APITimeoutError require an httpx.Request — none of
    which openai_llm_client.py's own except clauses ever inspect beyond
    isinstance()/type(exc).__name__). A dynamic subclass with a no-op
    __init__ goes through normal instantiation (unlike a raw
    object.__new__(cls), which would skip cls's own __new__ if it were ever
    overridden) while keeping isinstance()/except-clause matching intact via
    the MRO; __name__/__qualname__ are copied so log messages still read the
    real exception name."""
    bare_cls = type(cls.__name__, (cls,), {"__init__": lambda self: None})
    bare_cls.__qualname__ = cls.__qualname__
    return bare_cls()


def _usage(prompt_tokens=100, completion_tokens=100, cached_tokens=0):
    details = SimpleNamespace(cached_tokens=cached_tokens) if cached_tokens else None
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_details=details,
    )


def _choice(content=None, tool_calls=None, finish_reason="stop"):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(message=message, finish_reason=finish_reason)


def _tool_call(name, arguments_dict):
    function = SimpleNamespace(name=name, arguments=json.dumps(arguments_dict))
    return SimpleNamespace(function=function)


def _fake_settings_with_models():
    """Every test in this file needs settings.openai_primary_model/
    openai_secondary_model populated, since the shared
    model_routing.resolve_model(..., provider="openai") fails loud
    otherwise (correctly — see tests/test_block_0_routing.py's
    TestResolveModel.test_missing_openai_primary_model_setting_raises_loud
    and its secondary-model sibling)."""
    from app.config import settings
    return patch.multiple(
        settings,
        openai_specialist_model="gpt-5.5-pro",
        openai_flagship_model="gpt-5.6-sol",
        openai_workhorse_model="gpt-test-primary",
        openai_budget_model="gpt-test-secondary",
    )


class CallGptTextRetryTest(unittest.TestCase):
    def test_normal_response_returns_stripped_text_first_attempt(self) -> None:
        response = SimpleNamespace(
            choices=[_choice(content="  the real answer  ")],
            usage=_usage(),
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = response

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            result = openai_llm_client.call_gpt("system", "user", task="short_episode_script")

        self.assertEqual(result, "the real answer")
        self.assertEqual(fake_client.chat.completions.create.call_count, 1)

    def test_none_content_is_retried_and_second_attempt_succeeds(self) -> None:
        bad_response = SimpleNamespace(choices=[_choice(content=None)], usage=_usage())
        good_response = SimpleNamespace(choices=[_choice(content="real content")], usage=_usage())
        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = [bad_response, good_response]

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client), \
             patch.object(openai_llm_client._time, "sleep"):
            result = openai_llm_client.call_gpt("system", "user", task="short_episode_script")

        self.assertEqual(result, "real content")
        self.assertEqual(fake_client.chat.completions.create.call_count, 2)

    def test_empty_choices_list_is_retried_and_second_attempt_succeeds(self) -> None:
        bad_response = SimpleNamespace(choices=[], usage=_usage())
        good_response = SimpleNamespace(choices=[_choice(content="real content")], usage=_usage())
        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = [bad_response, good_response]

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client), \
             patch.object(openai_llm_client._time, "sleep"):
            result = openai_llm_client.call_gpt("system", "user", task="short_episode_script")

        self.assertEqual(result, "real content")
        self.assertEqual(fake_client.chat.completions.create.call_count, 2)

    def test_whitespace_only_content_exhausts_retries_with_clear_diagnostics(self) -> None:
        bad_response = SimpleNamespace(choices=[_choice(content="   ")], usage=_usage())
        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = [bad_response] * openai_llm_client._MAX_RETRIES

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client), \
             patch.object(openai_llm_client._time, "sleep"):
            with self.assertRaises(ValueError) as ctx:
                openai_llm_client.call_gpt("system", "user", task="short_episode_script")

        self.assertIn("no usable text content", str(ctx.exception))
        self.assertEqual(fake_client.chat.completions.create.call_count, openai_llm_client._MAX_RETRIES)


class CallGptStructuredTruncationTest(unittest.TestCase):
    def test_length_finish_reason_raises_instead_of_returning_partial_arguments(self) -> None:
        """The OpenAI mirror of the real Claude incident this whole test module
        family exists to guard against: a tool call is present and looks
        superficially fine, but generation was cut off before it finished."""
        response = SimpleNamespace(
            choices=[_choice(
                tool_calls=[_tool_call("channel_research_ideas", {"a": "only this survived"})],
                finish_reason="length",
            )],
            usage=_usage(completion_tokens=4096),
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = response

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            with self.assertRaises(ValueError) as ctx:
                openai_llm_client.call_gpt_structured(
                    task="channel_research",
                    system_prompt="system",
                    user_message="user",
                    schema_name="channel_research_ideas",
                    input_schema=_SCHEMA,
                    max_tokens=4096,
                )

        message = str(ctx.exception)
        self.assertIn("truncated", message)
        self.assertIn("channel_research", message)
        self.assertIn("channel_research_ideas", message)

    def test_completed_tool_call_is_unaffected(self) -> None:
        response = SimpleNamespace(
            choices=[_choice(
                tool_calls=[_tool_call("channel_research_ideas", {"a": "x", "b": "y"})],
                finish_reason="tool_calls",
            )],
            usage=_usage(completion_tokens=500),
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = response

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            result = openai_llm_client.call_gpt_structured(
                task="channel_research",
                system_prompt="system",
                user_message="user",
                schema_name="channel_research_ideas",
                input_schema=_SCHEMA,
            )

        self.assertEqual(result, {"a": "x", "b": "y"})

    def test_stop_finish_reason_is_also_unaffected(self) -> None:
        """Only the exact truncation finish_reason ("length") is treated as
        truncation — any other value alongside a real tool call still works."""
        response = SimpleNamespace(
            choices=[_choice(
                tool_calls=[_tool_call("channel_research_ideas", {"a": "x", "b": "y"})],
                finish_reason="stop",
            )],
            usage=_usage(completion_tokens=200),
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = response

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            result = openai_llm_client.call_gpt_structured(
                task="channel_research",
                system_prompt="system",
                user_message="user",
                schema_name="channel_research_ideas",
                input_schema=_SCHEMA,
            )

        self.assertEqual(result, {"a": "x", "b": "y"})

    def test_call_gpt_structured_with_usage_still_returns_usage_on_success(self) -> None:
        response = SimpleNamespace(
            choices=[_choice(
                tool_calls=[_tool_call("channel_research_ideas", {"a": "x", "b": "y"})],
                finish_reason="tool_calls",
            )],
            usage=_usage(prompt_tokens=321, completion_tokens=123),
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = response

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            result, usage = openai_llm_client.call_gpt_structured_with_usage(
                task="channel_research",
                system_prompt="system",
                user_message="user",
                schema_name="channel_research_ideas",
                input_schema=_SCHEMA,
            )

        self.assertEqual(result, {"a": "x", "b": "y"})
        self.assertEqual(usage["input_tokens"], 321)
        self.assertEqual(usage["output_tokens"], 123)
        self.assertEqual(usage["cache_read_input_tokens"], 0)

    def test_cached_tokens_are_surfaced_in_usage(self) -> None:
        response = SimpleNamespace(
            choices=[_choice(
                tool_calls=[_tool_call("channel_research_ideas", {"a": "x", "b": "y"})],
                finish_reason="tool_calls",
            )],
            usage=_usage(prompt_tokens=1000, completion_tokens=50, cached_tokens=800),
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = response

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            _result, usage = openai_llm_client.call_gpt_structured_with_usage(
                task="channel_research",
                system_prompt="system",
                user_message="user",
                schema_name="channel_research_ideas",
                input_schema=_SCHEMA,
            )

        self.assertEqual(usage["cache_read_input_tokens"], 800)


class CallGptStructuredMalformedArgumentsTest(unittest.TestCase):
    """New failure mode that has no Claude-side equivalent: OpenAI's tool-call
    arguments arrive as a raw JSON string (needs json.loads), unlike
    Anthropic's already-parsed block.input dict."""

    def test_non_json_arguments_string_raises_value_error(self) -> None:
        malformed_call = SimpleNamespace(
            function=SimpleNamespace(name="channel_research_ideas", arguments="{not valid json"),
        )
        response = SimpleNamespace(
            choices=[_choice(tool_calls=[malformed_call], finish_reason="tool_calls")],
            usage=_usage(),
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = response

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            with self.assertRaises(ValueError) as ctx:
                openai_llm_client.call_gpt_structured(
                    task="channel_research",
                    system_prompt="system",
                    user_message="user",
                    schema_name="channel_research_ideas",
                    input_schema=_SCHEMA,
                )

        self.assertIn("malformed", str(ctx.exception))

    def test_no_matching_tool_call_raises_value_error(self) -> None:
        response = SimpleNamespace(
            choices=[_choice(tool_calls=[], finish_reason="stop")],
            usage=_usage(),
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = response

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            with self.assertRaises(ValueError) as ctx:
                openai_llm_client.call_gpt_structured(
                    task="channel_research",
                    system_prompt="system",
                    user_message="user",
                    schema_name="channel_research_ideas",
                    input_schema=_SCHEMA,
                )

        self.assertIn("no tool call", str(ctx.exception))

    def test_literal_newline_inside_argument_string_value_is_tolerated(self) -> None:
        """Mirrors anthropic_llm_client's parse_claude_json control-char
        tolerance — applied preemptively here since it is a property of
        generated content (a long text field), not a Claude-specific quirk."""
        raw_args = '{"a": "Line one.\nLine two continues here.", "b": "y"}'
        with self.assertRaises(json.JSONDecodeError):
            json.loads(raw_args, strict=True)

        call = SimpleNamespace(function=SimpleNamespace(name="channel_research_ideas", arguments=raw_args))
        response = SimpleNamespace(
            choices=[_choice(tool_calls=[call], finish_reason="tool_calls")],
            usage=_usage(),
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = response

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            result = openai_llm_client.call_gpt_structured(
                task="channel_research",
                system_prompt="system",
                user_message="user",
                schema_name="channel_research_ideas",
                input_schema=_SCHEMA,
            )

        self.assertIn("Line one.", result["a"])
        self.assertIn("Line two continues here.", result["a"])


class ExceptionBackoffShapeTest(unittest.TestCase):
    """Proves the four OpenAI exception types trigger the same retry/raise
    shape as their Anthropic counterparts (roadmap §8's Phase 2 requirement)."""

    def test_rate_limit_error_retries_then_succeeds(self) -> None:
        good_response = SimpleNamespace(choices=[_choice(content="ok")], usage=_usage())
        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = [
            _make_exc(openai.RateLimitError), good_response,
        ]

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client), \
             patch.object(openai_llm_client._time, "sleep"):
            result = openai_llm_client.call_gpt("system", "user", task="short_episode_script")

        self.assertEqual(result, "ok")
        self.assertEqual(fake_client.chat.completions.create.call_count, 2)

    def test_api_timeout_error_retries_then_succeeds(self) -> None:
        good_response = SimpleNamespace(choices=[_choice(content="ok")], usage=_usage())
        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = [
            _make_exc(openai.APITimeoutError), good_response,
        ]

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client), \
             patch.object(openai_llm_client._time, "sleep"):
            result = openai_llm_client.call_gpt("system", "user", task="short_episode_script")

        self.assertEqual(result, "ok")
        self.assertEqual(fake_client.chat.completions.create.call_count, 2)

    def test_rate_limit_error_exhausts_retries_and_raises(self) -> None:
        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = _make_exc(openai.RateLimitError)

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client), \
             patch.object(openai_llm_client._time, "sleep"):
            with self.assertRaises(openai.RateLimitError):
                openai_llm_client.call_gpt("system", "user", task="short_episode_script")

        self.assertEqual(fake_client.chat.completions.create.call_count, openai_llm_client._MAX_RETRIES)

    def test_api_connection_error_raises_immediately_without_retry(self) -> None:
        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = _make_exc(openai.APIConnectionError)

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            with self.assertRaises(openai.APIConnectionError):
                openai_llm_client.call_gpt("system", "user", task="short_episode_script")

        self.assertEqual(fake_client.chat.completions.create.call_count, 1)

    def test_api_error_raises_immediately_without_retry(self) -> None:
        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = _make_exc(openai.APIError)

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            with self.assertRaises(openai.APIError):
                openai_llm_client.call_gpt("system", "user", task="short_episode_script")

        self.assertEqual(fake_client.chat.completions.create.call_count, 1)

    def test_structured_call_api_connection_error_raises_immediately(self) -> None:
        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = _make_exc(openai.APIConnectionError)

        with _fake_settings_with_models(), \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            with self.assertRaises(openai.APIConnectionError):
                openai_llm_client.call_gpt_structured(
                    task="channel_research",
                    system_prompt="system",
                    user_message="user",
                    schema_name="channel_research_ideas",
                    input_schema=_SCHEMA,
                )

        self.assertEqual(fake_client.chat.completions.create.call_count, 1)


class ModelResolutionWiringTest(unittest.TestCase):
    """openai_llm_client.py no longer owns model-resolution logic — it calls
    the shared, provider-aware model_routing.resolve_model(task,
    model_override, provider="openai") (roadmap §7 Phase 3). Full coverage
    of resolve_model()'s own behavior (provider resolution, the
    story_research pin, dev-tier, missing-setting guards) lives in
    tests/test_block_0_routing.py's TestResolveModel — this class only
    proves the two real call sites in this file actually reach it with
    provider="openai", which a static/AST check on the import line alone
    would not prove (CLAUDE.md §19.4)."""

    def test_call_gpt_core_resolves_model_via_the_shared_resolver_with_openai_provider(self) -> None:
        response = SimpleNamespace(choices=[_choice(content="ok")], usage=_usage())
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = response

        with patch.object(openai_llm_client, "resolve_model", return_value="gpt-resolved") as mock_resolve, \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            openai_llm_client.call_gpt("system", "user", max_tokens=50, task="short_episode_script", model_override="x")

        mock_resolve.assert_called_once_with("short_script", "x", provider="openai")
        self.assertEqual(fake_client.chat.completions.create.call_args.kwargs["model"], "gpt-resolved")

    def test_call_gpt_structured_resolves_model_via_the_shared_resolver_with_openai_provider(self) -> None:
        response = SimpleNamespace(
            choices=[_choice(tool_calls=[_tool_call("s", {"a": "x"})], finish_reason="tool_calls")],
            usage=_usage(),
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = response

        with patch.object(openai_llm_client, "resolve_model", return_value="gpt-resolved") as mock_resolve, \
             patch.object(openai_llm_client, "_get_client", return_value=fake_client):
            openai_llm_client.call_gpt_structured(
                task="channel_research", system_prompt="system", user_message="user",
                schema_name="s", input_schema=_SCHEMA, model_override="x",
            )

        mock_resolve.assert_called_once_with("channel_research", "x", provider="openai")
        self.assertEqual(fake_client.chat.completions.create.call_args.kwargs["model"], "gpt-resolved")


class VisionUserMessageUnsupportedTest(unittest.TestCase):
    def test_list_form_user_message_raises_clear_not_yet_supported_error(self) -> None:
        with _fake_settings_with_models():
            with self.assertRaises(ValueError) as ctx:
                openai_llm_client.call_gpt_structured(
                    task="channel_research",
                    system_prompt="system",
                    user_message=[{"type": "text", "text": "hi"}],
                    schema_name="channel_research_ideas",
                    input_schema=_SCHEMA,
                )
        self.assertIn("not yet supported", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
