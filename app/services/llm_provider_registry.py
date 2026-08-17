"""Dependency-free LLM provider capability registry.

Mirrors ``app/services/image_model_registry.py``'s own "pure table, no
network, no SDK import" framing (roadmaps/llm_provider_switch_roadmap.md
§4/§7 Phase 0): this module never imports ``anthropic`` or ``openai`` — it
only describes what each provider supports, so config validation and the
future provider-dispatching client layer (``app/services/llm_client.py``,
Phase 1) can make decisions without importing either SDK just to read a
table.

Exception classes are intentionally recorded as plain string names, not the
real SDK exception types — importing ``anthropic``/``openai`` here would
break the "no SDK import" contract this module exists to keep. Each
provider's own adapter module resolves these names against its own SDK's
exception classes (the same "declare it here, resolve it at the real
integration point" split ``image_model_registry.py`` already uses for
provider-specific payload construction).
"""

from typing import Literal

ProviderKey = Literal["anthropic", "openai"]


def _provider(**values) -> dict:
    return {
        "supports_structured_output": True,
        "supports_server_side_web_search": False,
        "supports_vision_blocks": True,
        "truncation_finish_reason": "",
        "retryable_exception_names": (),
        "permanent_exception_names": (),
        **values,
    }


PROVIDER_CAPABILITIES: dict[ProviderKey, dict] = {
    "anthropic": _provider(
        supports_server_side_web_search=True,
        truncation_finish_reason="max_tokens",
        retryable_exception_names=("RateLimitError", "APITimeoutError"),
        permanent_exception_names=("APIConnectionError", "APIError"),
    ),
    "openai": _provider(
        # Chat Completions has no equivalent to Anthropic's server-side
        # web_search tool — see roadmaps/llm_provider_switch_roadmap.md §5.
        # story_research stays pinned to "anthropic" regardless of
        # settings.llm_provider (wired in Phase 3; not yet enforced by
        # anything as of this Phase 0 groundwork).
        supports_server_side_web_search=False,
        truncation_finish_reason="length",
        retryable_exception_names=("RateLimitError", "APITimeoutError"),
        permanent_exception_names=("APIConnectionError", "APIError"),
    ),
}


def resolve_provider(value: str) -> ProviderKey:
    """Normalize and validate a raw provider string (e.g. settings.llm_provider).

    Args:
        value: Raw provider identifier, any case/whitespace.

    Returns:
        The normalized (stripped, lowercased) provider key.

    Raises:
        ValueError: If ``value`` is not a recognized provider key.
    """
    normalized = value.strip().lower()
    if normalized not in PROVIDER_CAPABILITIES:
        raise ValueError(
            f"Unknown LLM provider {value!r}. Known providers: {sorted(PROVIDER_CAPABILITIES)}"
        )
    return normalized  # type: ignore[return-value]
