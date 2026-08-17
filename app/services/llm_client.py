"""Provider-dispatching LLM client — the stable public interface every agent imports.

Every agent call site should import from this module, never directly from
``anthropic_llm_client``/a future OpenAI adapter. Each function here reads
``settings.llm_provider`` fresh on every call (not cached at import time —
mirrors how ``model_routing.resolve_model()`` already re-reads
``settings.claude_tier`` per call, specifically so a provider switch takes
effect without a process restart) and forwards to the matching provider
adapter's equivalent function.

As of this phase (roadmaps/llm_provider_switch_roadmap.md §7 Phase 2),
``call_llm``/``call_llm_structured``/``call_llm_structured_with_usage`` are
wired for both ``"anthropic"`` (``anthropic_llm_client.py`` — the renamed,
internals-unchanged former ``claude_client.py``) and ``"openai"``
(``openai_llm_client.py``). ``call_llm_with_tools`` always dispatches to the
Anthropic adapter regardless of ``settings.llm_provider`` — see its own
docstring and §5 for why (its only real caller, ``task="story_research"``,
depends on Anthropic's server-side ``web_search`` tool, which has no Chat
Completions equivalent). This is not yet enforced via ``model_routing.py``'s
provider-pin table (that consolidation lands in Phase 3) — today it is
simply the only implementation ``call_llm_with_tools`` has.
"""

from app.services import anthropic_llm_client, openai_llm_client
from app.services.model_routing import TASK_TEMPERATURES


def _resolve_provider() -> str:
    from app.config import settings
    return settings.llm_provider


def _unimplemented(fn_name: str, provider: str) -> ValueError:
    return ValueError(
        f"{fn_name}: no {provider!r} implementation yet. "
        f"See roadmaps/llm_provider_switch_roadmap.md."
    )


def call_llm(
    system_prompt: str,
    user_message: str,
    max_tokens: int = 1024,
    *,
    task: str,
    model_override: str | None = None,
    temperature: float | None = None,
) -> str:
    """Make a single-turn free-form LLM call. Shared entry point for all agents.

    See ``anthropic_llm_client.call_claude`` for the full contract (model
    routing via ``task``, cache_control behavior, retry/error semantics) —
    identical here, just dispatched through the active provider.
    """
    temperature = TASK_TEMPERATURES.get(task) if temperature is None else temperature
    provider = _resolve_provider()
    if provider == "anthropic":
        return anthropic_llm_client.call_claude(
            system_prompt, user_message, max_tokens,
            task=task, model_override=model_override, temperature=temperature,
        )
    if provider == "openai":
        return openai_llm_client.call_gpt(
            system_prompt, user_message, max_tokens,
            task=task, model_override=model_override, temperature=temperature,
        )
    raise _unimplemented("call_llm", provider)


def call_llm_structured(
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
    """Make a structured LLM call using forced tool use / function calling.

    See ``anthropic_llm_client.call_claude_structured`` for the full
    contract — identical here, just dispatched through the active provider.
    """
    result, _usage = call_llm_structured_with_usage(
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


def call_llm_structured_with_usage(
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
    """Structured LLM call that also returns token-usage diagnostics.

    See ``anthropic_llm_client.call_claude_structured_with_usage`` for the
    full contract — identical here, just dispatched through the active
    provider.
    """
    temperature = TASK_TEMPERATURES.get(task) if temperature is None else temperature
    provider = _resolve_provider()
    if provider == "anthropic":
        return anthropic_llm_client.call_claude_structured_with_usage(
            task=task,
            system_prompt=system_prompt,
            user_message=user_message,
            schema_name=schema_name,
            input_schema=input_schema,
            max_tokens=max_tokens,
            model_override=model_override,
            temperature=temperature,
        )
    if provider == "openai":
        return openai_llm_client.call_gpt_structured_with_usage(
            task=task,
            system_prompt=system_prompt,
            user_message=user_message,
            schema_name=schema_name,
            input_schema=input_schema,
            max_tokens=max_tokens,
            model_override=model_override,
            temperature=temperature,
        )
    raise _unimplemented("call_llm_structured_with_usage", provider)


def call_llm_with_tools(
    system_prompt: str,
    user_message: str,
    tools: list[dict],
    max_tokens: int = 4096,
    max_rounds: int = 10,
    *,
    task: str,
    model_override: str | None = None,
    temperature: float | None = None,
) -> str:
    """Run an agentic LLM loop that may call tools multiple times.

    Always dispatches to the Anthropic adapter regardless of
    ``settings.llm_provider`` (roadmaps/llm_provider_switch_roadmap.md §5):
    its one real caller (``task="story_research"``) depends on Anthropic's
    server-side ``web_search`` tool, which has no Chat Completions
    equivalent. This is not yet enforced via ``model_routing.py``'s
    provider-pin table (that lands in Phase 3) — today it is simply the
    only implementation that exists.
    """
    temperature = TASK_TEMPERATURES.get(task) if temperature is None else temperature
    return anthropic_llm_client.call_claude_with_tools(
        system_prompt, user_message, tools, max_tokens, max_rounds,
        task=task, model_override=model_override, temperature=temperature,
    )
