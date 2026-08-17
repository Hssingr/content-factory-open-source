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
  3. Dev override: when ``CLAUDE_TIER=dev`` in the environment, all tasks
     route to the requested provider's configured secondary model EXCEPT
     ``story_research`` (web_search tool).
  4. ``MODEL_ROUTING[task]`` — the production slot table, resolved against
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

DEFAULT_PRIMARY_MODEL = "claude-sonnet-5"
DEFAULT_SECONDARY_MODEL = "claude-sonnet-4-6"
PRIMARY_MODEL = "primary"
SECONDARY_MODEL = "secondary"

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
            ``OPENAI_PRIMARY_MODEL``/``OPENAI_SECONDARY_MODEL``.
            ``Settings.validate_llm_provider()`` (app/config.py) already
            catches this at settings-load time whenever
            ``settings.llm_provider == "openai"``; this is the runtime
            backstop for every other path that can reach this function
            (e.g. an explicit ``provider="openai"`` call while
            ``settings.llm_provider`` is still ``"anthropic"``).
    """
    from app.config import settings
    if provider == "anthropic":
        primary_name, secondary_name = "primary_model", "secondary_model"
    else:
        primary_name, secondary_name = "openai_primary_model", "openai_secondary_model"

    if slot == PRIMARY_MODEL:
        setting_name = primary_name
    elif slot == SECONDARY_MODEL:
        setting_name = secondary_name
    else:
        # Defensive only — every current MODEL_ROUTING entry uses PRIMARY_MODEL
        # or SECONDARY_MODEL; a hypothetical literal-model-ID table entry
        # passes straight through with nothing to validate against settings.
        return slot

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
    # ── Core generation (primary) ──────────────────────────────────────────
    # Retired (post-roadmap deep audit): "script_generation" (zero call sites —
    # section generation uses "section_generation") and "auto_correction" (the
    # auto_correct_script prompt-repair layer was deleted with it).
    # Retired (fresh full-system audit §1.3): "revision" — the script-revision
    # chain was unreachable dead code (no script exists while a validation is
    # PENDING); Telegram CHANGE is now story-level feedback with no Claude call.
    "native_adaptation":       PRIMARY_MODEL,
    "storyboard":              PRIMARY_MODEL,
    "story_gate_scoring":      PRIMARY_MODEL,  # single-story gate structured call
    "story_research":          PRIMARY_MODEL,  # uses web_search tool — secondary model does not support it by default
    "channel_suggestion":      PRIMARY_MODEL,  # Agent 1 UX — poor suggestions harm onboarding quality
    "channel_concept_validation": PRIMARY_MODEL,  # Agent 1 research-ideas step 1 of 2 — split from
                                                   # channel_research (two-call reliability redesign) so
                                                   # the schema Claude must fully satisfy in one forced
                                                   # tool-use call never again exceeds the
                                                   # editable_config-only shape that survived both real
                                                   # production incidents unscathed; channel_research
                                                   # keeps the narrative/analysis half. Same PRIMARY_MODEL
                                                   # slot — split is about schema-size reliability, not
                                                   # cost/quality tier.
    "channel_research":        PRIMARY_MODEL,  # Agent 1 market-research estimate; nuanced strategy output
    "publish_timing_suggestion": PRIMARY_MODEL,  # Agent 1 UX — split from channel_suggestion (prompt
                                                  # engineering audit §2.7) so cost/latency telemetry for
                                                  # this structured scheduling call doesn't blur with
                                                  # suggest_field()'s free-text single-value calls; same
                                                  # slot, no behavior change
    "story_blueprint":         PRIMARY_MODEL,  # Narrative skeleton — foundation for all sections
    "section_generation":      PRIMARY_MODEL,  # Creative writing per section
    "short_script":            PRIMARY_MODEL,  # Standalone short planning: TikTok-optimised episode script
    "solo_short_script":       PRIMARY_MODEL,  # Solo Short (output_mode="shorts_only"): standalone short
                                                # episode written directly from source material, no parent,
                                                # no plan — split from short_script purely so its cost/
                                                # latency logs don't blur with the child-of-parent path,
                                                # same PRIMARY_MODEL slot (same convention as
                                                # publish_timing_suggestion's split from channel_suggestion)
    "story_synthesis":         PRIMARY_MODEL,  # AI-generated story discovery (script_source="ai_generated"):
                                                # premise pitch + post-approval expansion — original creative
                                                # fiction grounded only in channel niche/tone/description
    "thumbnail_prompt_generation": PRIMARY_MODEL,  # Agent 6 (roadmap: code_report/agent6_metadata_roadmap.md):
                                                # writes the Flux image prompt for a content's YouTube
                                                # thumbnail, grounded in story_blueprint + channel visual/image
                                                # style. Primary tier — a weak prompt directly costs
                                                # click-through, the same "quality matters" bar as
                                                # storyboard/story_blueprint.
    "platform_metadata_generation": PRIMARY_MODEL,  # Agent 6: writes titles/descriptions/hashtags (and,
                                                # for platform="youtube", thumbnail_text — Check 1 v2
                                                # decision) for one platform from the content's own script +
                                                # blueprint. Primary tier — directly affects audience
                                                # acquisition/SEO, the same bar channel_suggestion already
                                                # uses ("poor suggestions harm onboarding quality").
    # ── Fast / cheap (secondary) ─────────────────────────────────────────────
    "content_reformat":        SECONDARY_MODEL,   # reformatting prose discovery output to JSON
    "shorts_planner":          SECONDARY_MODEL,   # Standalone short planning: structural planning for Short episodes
    "short_storyboard_remap":  SECONDARY_MODEL,   # Child short visual remap: remap parent beats to Short narration timing
}


def resolve_model(task: str, model_override: str | None = None, *, provider: str = "anthropic") -> str:
    """Return the model ID for a given pipeline task, for the given provider.

    Resolution order:
      1. ``model_override`` when set — bypasses the table entirely (discouraged).
      2. Provider pin — a task in ``_PROVIDER_PINNED_TASKS`` must be requested
         against its pinned provider; a mismatch raises rather than silently
         resolving a model ID that belongs to a different SDK client than the
         one that will actually receive it.
      3. Dev override: ``CLAUDE_TIER=dev`` → the requested provider's
         configured secondary model for all tasks except ``story_research``
         (web_search tool requires the pinned provider's primary model
         regardless of tier).
      4. ``MODEL_ROUTING[task]`` — production slot table.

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
    # Dev tier: cheap iterations on the requested provider's configured
    # secondary model.
    # Exception that always uses the requested provider's primary model
    # regardless of tier:
    #   story_research — web_search tool is not available on the secondary model by default.
    # Import settings here (not at module level) so pydantic-settings has already
    # loaded .env before this call.
    from app.config import settings
    _DEV_PRIMARY_MODEL_EXCEPTIONS = {"story_research"}
    if settings.claude_tier.lower() == "dev" and task not in _DEV_PRIMARY_MODEL_EXCEPTIONS:
        return _configured_model(SECONDARY_MODEL, provider)
    return _configured_model(MODEL_ROUTING[task], provider)
