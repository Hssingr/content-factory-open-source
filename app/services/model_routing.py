"""Model routing table — maps pipeline tasks to the appropriate model, for
whichever LLM provider a given call resolves against.

Resolution order (highest → lowest precedence):
  1. Explicit ``model_override`` argument on a call (rare, discouraged).
  2. Provider pin: some tasks are pinned to a fixed provider regardless of
     what ``provider`` was requested — today only ``story_research``,
     pinned to ``"anthropic"`` (roadmaps/llm_provider_switch_roadmap.md §5:
     its only implementation, Anthropic's server-side ``web_search`` tool,
     has no OpenAI Chat Completions equivalent). Requesting a pinned task
     against a different provider raises ``ValueError`` rather than
     silently resolving a model ID for the wrong SDK client — see
     ``resolve_model()``'s own docstring.
  3. ``MODEL_ROUTING[task]`` — the production slot table, resolved against
     the requested (or pinned) provider's configured model IDs.

Unknown tasks raise ``ValueError`` immediately (fail-loud, no default fallback).

Every adapter is responsible for stating its own identity explicitly via
``resolve_model()``'s ``provider`` keyword — ``anthropic_llm_client.py``
always passes ``provider="anthropic"``, ``openai_llm_client.py`` always
passes ``provider="openai"``. ``provider`` is never inferred from
``settings.llm_provider`` inside this module: an adapter's own identity is
unambiguous regardless of which provider is currently the active default
(the ``story_research`` pin depends on exactly this — Anthropic must still
resolve correctly even when ``settings.llm_provider="openai"``, since
``llm_client.call_llm_with_tools()`` always dispatches to the Anthropic
adapter for that task no matter what the active provider is).
"""

from app.services.llm_provider_registry import resolve_provider

SPECIALIST = "specialist"
FLAGSHIP = "flagship"
WORKHORSE = "workhorse"
BUDGET = "budget"

# roadmaps/llm_provider_switch_roadmap.md §5 Option A: a task in this table
# has only one real implementation, tied to a specific provider's
# capability — resolve_model() raises rather than silently resolving a
# model ID for a provider whose adapter can't actually run the task.
_PROVIDER_PINNED_TASKS: dict[str, str] = {
    "story_research": "anthropic",  # server-side web_search tool — no Chat Completions equivalent
}


def _configured_model(slot: str, provider: str) -> str:
    """Resolve a routing-table slot to the operator-configured model ID for
    the given (already-validated) provider.

    Raises:
        ValueError: If the resolved setting is unset — e.g. ``LLM_PROVIDER``
            was switched to ``"openai"`` without also setting
            provider-specific tier model environment variables.
            ``Settings.validate_llm_provider()`` (app/config.py) already
            catches this at settings-load time whenever
            ``settings.llm_provider == "openai"``; this is the runtime
            backstop for every other path that can reach this function
            (e.g. an explicit ``provider="openai"`` call while
            ``settings.llm_provider`` is still ``"anthropic"``).
    """
    from app.config import settings
    setting_name = f"{'claude' if provider == 'anthropic' else 'openai'}_{slot}_model"

    model = getattr(settings, setting_name)
    if not model:
        raise ValueError(f"settings.{setting_name} must be set to resolve a {provider} model")
    return model

# Keys are canonical task identifiers passed as ``task=`` to call_llm*.
# Secondary model: cheap/fast tasks — quality checks, scoring, short generations where
#        output variation is low-stakes or immediately Python-validated.
# Primary model: every task where generation quality or tool capability matters.
#         Includes story_research (web_search tool — secondary model does not support it by default).
#         Includes channel_suggestion (Agent 1 UX — bad suggestions degrade onboarding).
MODEL_ROUTING: dict[str, str] = {
    "story_premise": SPECIALIST,
    "story_synthesis": SPECIALIST,
    "story_premise_revision": SPECIALIST,
    "thumbnail_prompt": WORKHORSE,
    "storyboard": WORKHORSE,
    "section_generation": WORKHORSE,
    "solo_short_script": WORKHORSE,
    "short_episode_script": WORKHORSE,
    "platform_metadata": WORKHORSE,
    "field_suggestion": WORKHORSE,
    "channel_research": WORKHORSE,
    "channel_concept_validation": WORKHORSE,
    "native_adaptation": WORKHORSE,
    "story_blueprint": WORKHORSE,
    "shorts_planner": WORKHORSE,
    "story_research": WORKHORSE,
    "story_gate_scoring": WORKHORSE,
    "short_storyboard_remap": BUDGET,
    "content_reformat": BUDGET,
}

TASK_TEMPERATURES: dict[str, float] = {
    "story_premise": 1.0, "story_synthesis": 1.0, "story_premise_revision": 0.9,
    "thumbnail_prompt": 0.9, "storyboard": 0.8, "section_generation": 0.8,
    "solo_short_script": 0.8, "short_episode_script": 0.7,
    "platform_metadata": 0.7, "field_suggestion": 0.7,
    "channel_research": 0.7, "channel_concept_validation": 0.3,
    "native_adaptation": 0.6, "story_blueprint": 0.5, "shorts_planner": 0.4,
    "story_research": 0.3, "story_gate_scoring": 0.2,
    "short_storyboard_remap": 0.1, "content_reformat": 0.0,
}


def resolve_model(task: str, model_override: str | None = None, *, provider: str = "anthropic") -> str:
    """Return the model ID for a given pipeline task, for the given provider.

    Resolution order:
      1. ``model_override`` when set — bypasses the table entirely (discouraged).
      2. Provider pin — a task in ``_PROVIDER_PINNED_TASKS`` must be requested
         against its pinned provider; a mismatch raises rather than silently
         resolving a model ID that belongs to a different SDK client than the
         one that will actually receive it.
      3. ``MODEL_ROUTING[task]`` — production slot table.

    Args:
        task:           Canonical task key (must be present in MODEL_ROUTING).
        model_override: Explicit model ID; bypasses routing entirely when set.
                        Use sparingly — prefer the routing table.
        provider:       Which provider's configured model IDs to resolve
                        against (``"anthropic"`` or ``"openai"``). Always
                        passed explicitly by the calling adapter — its own
                        identity, never inferred from
                        ``settings.llm_provider`` (see this module's
                        docstring for why). Defaults to ``"anthropic"`` for
                        backward compatibility with every pre-Phase-3 caller.

    Returns:
        A model ID string for the resolved provider.

    Raises:
        ValueError: If ``task`` is not in MODEL_ROUTING and no override is
                    given; if ``provider`` is not a recognized provider key;
                    or if ``task`` is pinned to a different provider than
                    the one requested.
    """
    if model_override:
        return model_override
    if task not in MODEL_ROUTING:
        raise ValueError(
            f"Unknown Claude task '{task}'. "
            f"Add it to MODEL_ROUTING in app/services/model_routing.py. "
            f"Known tasks: {sorted(MODEL_ROUTING)}"
        )
    provider = resolve_provider(provider)
    pinned_provider = _PROVIDER_PINNED_TASKS.get(task)
    if pinned_provider is not None and pinned_provider != provider:
        raise ValueError(
            f"Task {task!r} is pinned to provider {pinned_provider!r} "
            f"(roadmaps/llm_provider_switch_roadmap.md §5 — its only "
            f"implementation depends on that provider's own capability), "
            f"but was requested against provider {provider!r}."
        )
    return _configured_model(MODEL_ROUTING[task], provider)
