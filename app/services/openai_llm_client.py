"""OpenAI (GPT) adapter — implements a subset of the call contract
``anthropic_llm_client.py`` implements for Claude, dispatched by
``llm_client.py`` when ``settings.llm_provider == "openai"``.

Scope (roadmaps/llm_provider_switch_roadmap.md §7 Phase 2): ``call_gpt`` and
``call_gpt_structured``/``call_gpt_structured_with_usage`` only.
``call_gpt_with_tools`` is deliberately NOT implemented here —
``llm_client.call_llm_with_tools`` always forwards to the Anthropic adapter
regardless of provider (§5: its one real caller, ``task="story_research"``,
depends on Anthropic's server-side ``web_search`` tool, which has no Chat
Completions equivalent).

Naming mirrors the sibling adapter's own convention: ``anthropic_llm_client.py``
keeps its historically-Claude-branded function names (``call_claude*``) as
its own internal identity, distinct from the provider-neutral ``call_llm*``
names that live only in the dispatch layer. This file does the same with
its own model family's name (``call_gpt*``), not ``call_llm*``.

Model resolution goes through ``model_routing.resolve_model(task,
model_override, provider="openai")`` — the same provider-aware resolver
``anthropic_llm_client.py`` uses with ``provider="anthropic"``
(roadmaps/llm_provider_switch_roadmap.md §7 Phase 3). This includes the
``CLAUDE_TIER=dev`` cheap-iteration override (now resolved against whichever
provider is requested) and the ``story_research`` provider pin (which this
adapter can never satisfy — see ``resolve_model()``'s own docstring; a task
pinned to a different provider raises rather than silently resolving an
Anthropic model ID for the OpenAI SDK client to choke on).
"""

import json
import logging
import time as _time

import openai

from app.services import openai_client
from app.services.llm_provider_registry import PROVIDER_CAPABILITIES
from app.services.model_routing import resolve_model

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_BACKOFF_BASE = 2

# Single source of truth for "which finish_reason means truncated" —
# app/services/llm_provider_registry.py (Phase 0), not re-guessed here.
_TRUNCATION_FINISH_REASON = PROVIDER_CAPABILITIES["openai"]["truncation_finish_reason"]


def _get_client() -> "openai.OpenAI":
    """Reuse the shared OpenAI client singleton (app/services/openai_client.py) —
    the same account key already backs Whisper transcription; there is no reason
    to construct a second ``OpenAI(...)`` instance for chat completions.

    Timeout is whatever ``openai_client.get_client()`` configures (currently the
    SDK's own default, not explicitly overridden) — revisit only if a long,
    token-heavy structured call (the storyboard-class prompts this pipeline's
    Anthropic adapter explicitly extended its own read timeout for) is measured
    to need more headroom than the default provides.
    """
    return openai_client.get_client()


def call_gpt(
    system_prompt: str,
    user_message: str,
    max_tokens: int = 1024,
    *,
    task: str,
    model_override: str | None = None,
    temperature: float | None = None,
) -> str:
    """Make a single-turn free-form OpenAI chat completion.

    Mirrors ``anthropic_llm_client.call_claude``'s contract and retry shape.

    Returns:
        Stripped text content of the model's response.

    Raises:
        ValueError: If the response has no usable text content, or ``task``
            is not in ``MODEL_ROUTING``.
        openai.RateLimitError: If all retry attempts are exhausted.
        openai.APIConnectionError: On network or config errors (not retried).
        openai.APIError: On any other non-retryable API error.
    """
    text, _usage = _call_gpt_core(system_prompt, user_message, max_tokens, task, model_override, temperature)
    return text


def _call_gpt_core(
    system_prompt: str,
    user_message: str,
    max_tokens: int,
    task: str,
    model_override: str | None = None,
    temperature: float | None = None,
) -> tuple[str, dict]:
    """Shared retry/logging core for ``call_gpt``. Mirrors ``_call_claude_core``."""
    model = resolve_model(task, model_override, provider="openai")

    prompt_chars = len(system_prompt) + len(user_message)
    logger.debug(
        "call_gpt start: task=%s model=%s max_tokens=%d prompt_chars=%d (~%d tokens est.)",
        task, model, max_tokens, prompt_chars, prompt_chars // 4,
    )

    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        _t0 = _time.monotonic()
        try:
            request = {
                "model": model,
                # OpenAI deprecated `max_tokens` in favor of `max_completion_tokens`
                # for the Chat Completions endpoint; using the current name here.
                # Verify against the operator's actual target model before the
                # first live run (CLAUDE.md §19.1 — this codebase cannot verify
                # live provider behavior itself).
                "max_completion_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            }
            if temperature is not None:
                request["temperature"] = temperature
            response = _get_client().chat.completions.create(**request)
            elapsed_ms = int((_time.monotonic() - _t0) * 1000)
            usage = _extract_usage(response.usage)
            logger.info(
                "call_gpt ok: task=%s requested_model=%s answered_model=%s attempt=%d elapsed_ms=%d "
                "input_tokens=%d output_tokens=%d cache_read=%d",
                    task, model, getattr(response, "model", "UNKNOWN"), attempt + 1, elapsed_ms,
                usage["input_tokens"], usage["output_tokens"],
                usage["cache_read_input_tokens"],
            )

            choice = response.choices[0] if response.choices else None
            content = choice.message.content if choice is not None and choice.message is not None else None
            if content and content.strip():
                return content.strip(), usage

            raise ValueError(
                f"OpenAI returned no usable text content "
                f"(finish_reason={getattr(choice, 'finish_reason', None)!r})"
            )

        except (openai.RateLimitError, openai.APITimeoutError) as exc:
            last_exc = exc
            if attempt < _MAX_RETRIES - 1:
                wait = _BACKOFF_BASE ** attempt
                logger.warning("Transient error (%s), retrying in %ds", type(exc).__name__, wait)
                _time.sleep(wait)
        except ValueError as exc:
            if "no usable text content" in str(exc):
                last_exc = exc
                if attempt < _MAX_RETRIES - 1:
                    wait = _BACKOFF_BASE ** attempt
                    logger.warning(
                        "call_gpt task=%s got an empty/malformed response (%s), "
                        "retrying in %ds (attempt %d/%d)",
                        task, exc, wait, attempt + 1, _MAX_RETRIES,
                    )
                    _time.sleep(wait)
                    continue
            raise
        except openai.APIConnectionError as exc:
            logger.error("Connection error (config issue, not retrying): %s", exc)
            raise
        except openai.APIError as exc:
            logger.error("OpenAI API error: %s", exc)
            raise

    raise last_exc  # type: ignore[misc]


def call_gpt_structured(
    *,
    task: str,
    system_prompt: str,
    user_message: "str | list[dict]",
    schema_name: str,
    input_schema: dict,
    max_tokens: int = 1024,
    model_override: str | None = None,
    temperature: float | None = None,
) -> dict:
    """Make a structured OpenAI call using forced function-calling.

    Mirrors ``anthropic_llm_client.call_claude_structured``'s contract.
    """
    result, _usage = call_gpt_structured_with_usage(
        task=task,
        system_prompt=system_prompt,
        user_message=user_message,
        schema_name=schema_name,
        input_schema=input_schema,
        max_tokens=max_tokens,
        model_override=model_override,
        temperature=temperature,
    )
    return result


def call_gpt_structured_with_usage(
    *,
    task: str,
    system_prompt: str,
    user_message: "str | list[dict]",
    schema_name: str,
    input_schema: dict,
    max_tokens: int = 1024,
    model_override: str | None = None,
    temperature: float | None = None,
) -> tuple[dict, dict]:
    """Structured OpenAI call that also returns token-usage diagnostics.

    Uses forced function-calling (``tool_choice`` naming the exact function)
    rather than ``response_format`` strict-JSON mode, so every existing
    ``input_schema`` in this codebase (several use ``maxItems``/``minItems``,
    which ``strict: true`` mode restricts) is reusable without a schema
    rewrite — see roadmaps/llm_provider_switch_roadmap.md §7 Phase 2.

    Args:
        user_message: Plain string only. A content-block list (vision, e.g.
            Anthropic's ``[{"type": "image", ...}]`` shape) is NOT supported
            by this adapter yet — no real caller uses it today (roadmap §10
            non-goals), and Anthropic's block shape would need translation
            to OpenAI's own ``image_url`` shape rather than passthrough.

    Returns:
        ``(result, usage)`` — ``result`` is the parsed JSON object from the
        model's forced function-call arguments; ``usage`` uses the same key
        shape as the Anthropic adapter's usage dict
        (``input_tokens``/``output_tokens``/``cache_read_input_tokens``) so
        callers never need to know which provider produced it.

    Raises:
        ValueError: If the response was truncated before/during the tool
            call, no matching tool call is present, the tool call arguments
            are not valid JSON, or ``task`` is not in ``MODEL_ROUTING``.
        openai.RateLimitError: If all retry attempts are exhausted.
        openai.APIConnectionError: On network or config errors (not retried).
        openai.APIError: On any other non-retryable API error.
    """
    if isinstance(user_message, list):
        raise ValueError(
            "call_gpt_structured: list-form (vision) user_message is not yet "
            "supported by the OpenAI adapter — see "
            "roadmaps/llm_provider_switch_roadmap.md §10."
        )

    model = resolve_model(task, model_override, provider="openai")

    tool = {
        "type": "function",
        "function": {
            "name": schema_name,
            "description": f"Structured output tool for task '{task}'",
            "parameters": input_schema,
        },
    }

    prompt_chars = len(system_prompt) + len(user_message)
    logger.debug(
        "call_gpt_structured start: task=%s model=%s schema=%s "
        "max_tokens=%d prompt_chars=%d (~%d tokens est.)",
        task, model, schema_name, max_tokens, prompt_chars, prompt_chars // 4,
    )

    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        _t0 = _time.monotonic()
        try:
            request = {
                "model": model,
                "max_completion_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                "tools": [tool],
                "tool_choice": {"type": "function", "function": {"name": schema_name}},
            }
            if temperature is not None:
                request["temperature"] = temperature
            response = _get_client().chat.completions.create(**request)
            elapsed_ms = int((_time.monotonic() - _t0) * 1000)
            usage = _extract_usage(response.usage)
            logger.info(
                "call_gpt_structured ok: task=%s requested_model=%s answered_model=%s schema=%s attempt=%d "
                "elapsed_ms=%d input_tokens=%d output_tokens=%d",
                    task, model, getattr(response, "model", "UNKNOWN"), schema_name, attempt + 1, elapsed_ms,
                usage["input_tokens"], usage["output_tokens"],
            )

            choice = response.choices[0]
            tool_calls = choice.message.tool_calls or []
            matching_call = next(
                (tc for tc in tool_calls if tc.function.name == schema_name), None
            )

            if matching_call is not None:
                if choice.finish_reason == _TRUNCATION_FINISH_REASON:
                    # Mirrors the Anthropic adapter's stop_reason=="max_tokens"
                    # guard: a forced function call can still come back with a
                    # present-but-incomplete arguments string when generation
                    # is cut off mid-object. Fail loud rather than return data
                    # the caller's schema almost certainly cannot satisfy
                    # (CLAUDE.md Golden Rules 3/7).
                    raise ValueError(
                        f"call_gpt_structured: response truncated "
                        f"(finish_reason={_TRUNCATION_FINISH_REASON!r}) "
                        f"for task={task!r} schema={schema_name!r} "
                        f"max_tokens={max_tokens} output_tokens={usage['output_tokens']} — "
                        f"the tool call arguments are likely missing required fields. "
                        f"Raise max_tokens for this call site."
                    )
                try:
                    # strict=False for the same reason parse_claude_json() uses
                    # it: long-form generated text (e.g. a voice_script field)
                    # can carry literal, unescaped control characters that a
                    # strict parse rejects even though the surrounding
                    # structure is otherwise valid. Not yet observed from a
                    # real OpenAI call — applied preemptively since it is a
                    # property of generated content, not a Claude-specific quirk.
                    parsed = json.loads(matching_call.function.arguments, strict=False)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"call_gpt_structured: malformed tool-call arguments JSON "
                        f"for task={task!r} schema={schema_name!r}: {exc}"
                    ) from exc
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"call_gpt_structured: tool-call arguments were not a JSON "
                        f"object (got {type(parsed).__name__}) for task={task!r} "
                        f"schema={schema_name!r}"
                    )
                return parsed, usage

            raise ValueError(
                f"call_gpt_structured: no tool call for {schema_name!r} in response. "
                f"finish_reason={choice.finish_reason!r}, "
                f"tool_calls={[tc.function.name for tc in tool_calls]}"
            )

        except (openai.RateLimitError, openai.APITimeoutError) as exc:
            last_exc = exc
            if attempt < _MAX_RETRIES - 1:
                wait = _BACKOFF_BASE ** attempt
                logger.warning("Transient error (%s), retrying in %ds", type(exc).__name__, wait)
                _time.sleep(wait)
        except openai.APIConnectionError as exc:
            logger.error("Connection error (not retrying): %s", exc)
            raise
        except openai.APIError as exc:
            logger.error("OpenAI API error: %s", exc)
            raise

    raise last_exc  # type: ignore[misc]


def _extract_usage(usage_obj) -> dict:
    """Normalize OpenAI's usage object into the same key shape the Anthropic
    adapter's usage dict already uses, so llm_client.py callers never need to
    know which provider produced a given (result, usage) pair.
    """
    prompt_tokens_details = getattr(usage_obj, "prompt_tokens_details", None)
    cached_tokens = getattr(prompt_tokens_details, "cached_tokens", 0) if prompt_tokens_details is not None else 0
    return {
        "input_tokens": usage_obj.prompt_tokens,
        "output_tokens": usage_obj.completion_tokens,
        "cache_read_input_tokens": cached_tokens or 0,
    }
