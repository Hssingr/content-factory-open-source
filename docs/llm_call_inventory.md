# LLM call inventory (read-only audit)

Audit scope: application Python under `app/`; tests and documentation references are not runtime call sites. The provider adapters do not pass a temperature argument, so temperature is `UNKNOWN (not supplied)`. Models are symbolic because `resolve_model()` resolves `PRIMARY_MODEL`/`SECONDARY_MODEL` from settings at runtime.

## Call sites (sorted by creativity demand, descending)

| ID | File:line / enclosing function | Stage | Purpose / artifact | Model; temperature; max tokens; system prompt; structured output | Contract | Downstream coupling | Frequency | Retry/fallback | Creativity | Failure cost |
|---|---|---|---|---|---|---|---|---:|---|---:|---|
| C01 | `app/agents/agent2_discovery/services/story_generator.py:446` `expand_story_premise` | discovery | Expand an approved premise into a complete story body. | `PRIMARY_MODEL` via task `story_synthesis`; UNKNOWN; 8192; `_STORY_EXPANSION_SYSTEM_PROMPT` same file; forced tool schema `story_expansion`. | strict JSON | `result["body"]`, source-material floor and later scripting; malformed/empty is caught. **BRITTLE** | once per approved AI-generated premise (per content) | adapter transport retry; no generation retry | 5 | silent thin/bad source or hard downstream rejection |
| C02 | `app/agents/agent2_discovery/system_prompt.py:1849` `generate_short_episode_script` | scripting | Write each child Short script from its part plan and long script. | `PRIMARY_MODEL`; UNKNOWN; 1024; local `system_prompt`; schema `short_episode_script_output`. | strict JSON | child script fields are indexed, validated, rendered, and TTS'd. **BRITTLE** | per Short part/content (scales with content volume) | adapter retry; no quality-rewrite loop | 5 | silent bad Short or hard validation/render failure |
| C03 | `app/agents/agent2_discovery/system_prompt.py:2120` `generate_solo_short_script` (defined at 2055) | scripting | Write a complete standalone Short script. | `PRIMARY_MODEL`; UNKNOWN; 1024; local `system_prompt`; schema `solo_short_script_output`. | strict JSON | `script_text`/word-count/TTS checks and render pipeline. **BRITTLE** | once per solo Short/content | adapter retry; no AI quality gate | 5 | silent bad video or hard validation failure |
| C04 | `app/agents/agent2_discovery/system_prompt.py:940` `generate_section` | scripting | Generate one narration section from the blueprint and source. | `PRIMARY_MODEL`; UNKNOWN; 3072; constructed native-script prompt; schema `section_output`. | strict JSON | direct `script_text`/field indexing, section validators and TTS. **BRITTLE** | per scene/section (scales with video length) | adapter retry; caller catches malformed response; no repair | 5 | hard crash/empty section or silent story drift |
| C05 | `app/agents/agent2_discovery/services/story_generator.py:215` `generate_story_premise` | discovery | Synthesize an original premise/title. | `PRIMARY_MODEL`; UNKNOWN; 4096 (`_PREMISE_MAX_TOKENS`); `_STORY_PREMISE_SYSTEM_PROMPT`; schema `story_premise`. | strict JSON | title/body become `Story`, source excerpt, and approval input. **BRITTLE** | once per discovery/approval attempt | adapter retry; returns empty list on exception | 5 | silent weak premise |
| C06 | `app/agents/agent2_discovery/services/story_generator.py:367` `revise_story_premise` | discovery | Revise a premise using operator feedback. | `PRIMARY_MODEL`; UNKNOWN; 4096; `_STORY_PREMISE_REVISION_SYSTEM_PROMPT`; schema `story_premise_revision`. | strict JSON | title/body returned to Telegram/operator flow. **BRITTLE** | per operator revision (scales with feedback turns) | adapter retry; returns `None` on exception | 5 | cosmetic/approval-loop degradation |
| C07 | `app/agents/agent4_visuals/system_prompt.py:1040` `generate_thumbnail_prompt` | visuals/metadata | Produce the Flux thumbnail image prompt. | `PRIMARY_MODEL`; UNKNOWN; 512; `_THUMBNAIL_PROMPT_SYSTEM_PROMPT`; schema `thumbnail_prompt`. | strict JSON | `flux_prompt` checked for no-text rule, then sent to Flux. **BRITTLE** | once per content thumbnail; retry loop in caller up to 2 attempts | adapter retry plus local 2-attempt prompt retry | 4 | cosmetic/CTR loss or fallback prompt |
| C08 | `app/agents/agent4_visuals/system_prompt.py:968` `generate_storyboard_batch` | visuals | Generate visual beats for a narration segment. | `PRIMARY_MODEL`; UNKNOWN; `STORYBOARD_BATCH_MAX_TOKENS`; `_STORYBOARD_SYSTEM_PROMPT`; schema `storyboard_batch`. | strict JSON | beats are normalized, timestamp-mapped, enum-coerced, validated, and used for image generation. **BRITTLE** | per segment/batch/beat (strong content-volume scaling) | adapter retry; truncation/top-up/fallback beat repair paths | 4 | silent bad video or hard render failure |
| C09 | `app/agents/agent4_visuals/subagents/storyboard.py:4586` `_run_remap` inside `remap_beats_for_short` | visuals | Remap parent visual beats to child-Short narration timing. | `SECONDARY_MODEL`; UNKNOWN; `_SHORT_REMAP_MAX_TOKENS`; `_SHORT_REMAP_SYSTEM_PROMPT`; schema `short_storyboard_remap`. | strict JSON | assignments feed beat IDs/media lookup and timestamp mapping. **BRITTLE** | once per child Short (scales with Shorts) | adapter retry; truncation and empty-assignment fallback/repair | 3 | silent bad visuals or hard mapping failure |
| C10 | `app/agents/agent2_discovery/system_prompt.py:1336` `generate_native_script` | scripting | Adapt the source script into a target-language/native narration format. | `PRIMARY_MODEL`; UNKNOWN; 8192; `build_native_system_prompt(...)`; schema `native_adaptation_output`. | strict JSON | voice script is indexed by downstream sections, TTS, and validators. **BRITTLE** | once per content/language | adapter retry; caller error handling; no AI rewrite | 4 | silent bad narration or hard TTS failure |
| C11 | `app/agents/agent2_discovery/system_prompt.py:657` `generate_story_blueprint` | scripting/visuals | Extract the narrative blueprint (hook, turns, payoff, descriptors). | `PRIMARY_MODEL`; UNKNOWN; 4096; `_STORY_BLUEPRINT_SYSTEM_PROMPT`; schema `story_blueprint`. | strict JSON | persisted blueprint drives section generation, Shorts, metadata, and storyboard continuity. **BRITTLE** | once per content/language | adapter retry; deterministic field/count validation | 4 | silent story/visual drift or hard downstream failure |
| C12 | `app/agents/agent6_metadata/system_prompt.py:277` `generate_platform_metadata` | metadata | Generate platform title, description, hashtags, and YouTube thumbnail text. | `PRIMARY_MODEL`; UNKNOWN; 2048; `_PLATFORM_METADATA_SYSTEM_PROMPT`; schema `platform_metadata`. | strict JSON | metadata fields go through platform limits and publishing APIs. **BRITTLE** | once per content/platform/language (scales with outputs) | adapter retry; returns `None` on exception | 3 | cosmetic/SEO loss or publish rejection |
| C13 | `app/agents/agent1_setup/system_prompt.py:200` `suggest_publish_timing` | setup | Suggest timezone, weekdays, and publishing hours. | `PRIMARY_MODEL`; UNKNOWN; 256; `_TIMING_SYSTEM_PROMPT`; schema `publish_timing_suggestion`. | strict JSON | days count warning; values persisted as schedule config. **BRITTLE** | once per channel setup | adapter retry; no fallback | 3 | cosmetic/schedule misconfiguration |
| C14 | `app/agents/agent1_setup/system_prompt.py:597,616` inside `research_channel_ideas` (defined at 521; two calls) | setup | Validate channel concept/config, then produce explanatory research narrative. | `PRIMARY_MODEL` for both tasks; UNKNOWN; 2048 (`channel_concept_validation`) and 8192 (`channel_research`); respective prompts; schemas `channel_concept_validation`, `channel_research_narrative`. | strict JSON | narrative consumes `concept["editable_config"]`; `_merge_research_steps` combines both. **BRITTLE** | once per channel research request (two calls) | adapter retry; no alternate model path | 3 | hard onboarding failure or bad config |
| C15 | `app/agents/agent1_setup/system_prompt.py:136` `suggest_field` | setup | Suggest one channel configuration field value. | `PRIMARY_MODEL`; UNKNOWN; caller `max_tokens` default 256; `_SYSTEM_PROMPT`; no schema/JSON enforcement. | free text | stripped string is written into channel config; field-specific validation may reject it. | per field/operator interaction (scales with setup interactions) | adapter retry; raises on failure | 3 | cosmetic/bad onboarding config |
| C16 | `app/agents/agent2_discovery/system_prompt.py:1502` `score_story_for_gate` | discovery | Score a candidate story across gate dimensions. | `PRIMARY_MODEL`; UNKNOWN; 512; `_SINGLE_STORY_SCORING_SYSTEM_PROMPT`; schema `story_gate_scoring`. | strict JSON / classification scores | score dict dimensions are checked and determine candidate acceptance. **BRITTLE** | once per candidate/story (scales with discovery volume) | adapter retry; no quality-rewrite | 2 | silent story selection error |
| C17 | `app/agents/agent2_discovery/system_prompt.py:1660` `generate_shorts_plan` | scripting | Plan 3–5 child Short parts from a long-form script. | `SECONDARY_MODEL`; UNKNOWN; 4096; `_SHORTS_PLANNER_SYSTEM_PROMPT`; schema `shorts_plan`. | strict JSON | `total_parts` range and part fields drive child-script calls. **BRITTLE** | once per long-form content | adapter retry; deterministic range checks; no AI retry | 3 | hard child-generation failure or silent coverage gaps |
| C18 | `app/agents/agent2_discovery/services/fetcher.py:181` `fetch_batch` → `call_llm_with_tools` | discovery | Browse sources and select the highest-engagement story. | `PRIMARY_MODEL` (task pinned Anthropic); UNKNOWN; `_STORY_FETCH_MAX_TOKENS`; `_SINGLE_STORY_SYSTEM_PROMPT`; tool loop with web search, no JSON schema. | free text intended as JSON object | `_parse_story` parses it; malformed output triggers C19. **BRITTLE** | once per discovery batch; scales with channel/source runs | tool rounds up to `_STORY_FETCH_MAX_ROUNDS`; returns empty on failure | 4 | hard empty discovery or retry burn |
| C19 | `app/agents/agent2_discovery/services/fetcher.py:207` `fetch_batch` fallback → `call_llm` | discovery | Reformat prose from C18 into a Story JSON object. | `SECONDARY_MODEL`; UNKNOWN; `_STORY_REFORMAT_MAX_TOKENS`; `_SINGLE_STORY_REFORMAT_PROMPT`; no forced schema. | free text intended as JSON object | `_parse_story` consumes it; failure returns empty list. **BRITTLE** | only on C18 parse failure; scales with failed discovery calls | fallback path; adapter retry | 2 | retry burn or missing content |
## Wrapper layers and provider leaves

- `app/services/llm_client.py:39` `call_llm` dispatches to `anthropic_llm_client.call_claude` or `openai_llm_client.call_gpt` according to `settings.llm_provider`.
- `app/services/llm_client.py:67` `call_llm_structured` delegates to `call_llm_structured_with_usage` and discards usage.
- `app/services/llm_client.py:94` `call_llm_structured_with_usage` dispatches to Anthropic/OpenAI structured adapters.
- `app/services/llm_client.py:134` `call_llm_with_tools` always dispatches to Anthropic (required for server-side `web_search`).
- `app/services/anthropic_llm_client.py:184` `_call_claude_core` → `messages.create` (free text); retries `_MAX_RETRIES`.
- `app/services/anthropic_llm_client.py:399` `call_claude_structured_with_usage` → `messages.create` with forced `tool_choice`; retries `_MAX_RETRIES`.
- `app/services/anthropic_llm_client.py:511` `call_claude_with_tools` → `messages.create` in a multi-round tool loop.
- `app/services/openai_llm_client.py:110` `_call_gpt_core` → `chat.completions.create` (free text); retries `_MAX_RETRIES`.
- `app/services/openai_llm_client.py:267` `call_gpt_structured_with_usage` → `chat.completions.create` with forced function tool; retries `_MAX_RETRIES`. No production agent currently directly selects OpenAI; it is available through the provider switch.
- `app/services/anthropic_llm_client.py:90` and `app/services/openai_client.py:12` are client singletons, not calls themselves.

## Call graph

```text
Agent 1 setup
  suggest_field ───────────────┐
  suggest_publish_timing ─────┤
  research_channel_ideas ──────┤→ app.services.llm_client
                               │    ├→ Anthropic adapter → messages.create
                               │    └→ OpenAI adapter → chat.completions.create (opt-in)
Agent 2 discovery              │
  fetch_batch ─────────────────┤→ call_llm_with_tools → Anthropic tool loop → messages.create
  fetch_batch fallback ────────┤→ call_llm → provider adapter
  generate_story_premise ──────┤
  revise_story_premise ────────┤
  expand_story_premise ────────┤
  generate_story_blueprint ────┤
  generate_section ─────────────┤
  generate_native_script ──────┤
  score_story_for_gate ────────┤
  generate_shorts_plan ────────┤
  generate_short_episode_script ┤
  generate_solo_short_script ───┘
Agent 4 visuals
  generate_storyboard_batch ───→ structured adapter → messages.create/chat.completions.create
  remap_beats_for_short ───────→ structured adapter → messages.create/chat.completions.create
Agent 6 metadata
  generate_thumbnail_prompt ───→ structured adapter → messages.create/chat.completions.create
  generate_platform_metadata ──→ structured adapter → messages.create/chat.completions.create
```

## Existing routing layer

- `app/services/model_routing.py:86-145` is the canonical task table. `PRIMARY_MODEL` covers most generation, research, scoring, metadata, and setup tasks; `SECONDARY_MODEL` covers `content_reformat`, `shorts_planner`, and `short_storyboard_remap`.
- `app/services/model_routing.py:151` `resolve_model(task, model_override, provider=...)` resolves the provider-specific configured model. Override wins; then provider pin; then `CLAUDE_TIER=dev` secondary override (except pinned `story_research`); then task table.
- `app/config.py:21` `LLM_PROVIDER` selects Anthropic (default) or opt-in OpenAI. `OPENAI_PRIMARY_MODEL`/`OPENAI_SECONDARY_MODEL` are required only for that provider.
- `app/services/llm_client.py:134` is a competing special route: tool calls always use Anthropic regardless of `LLM_PROVIDER`.
- No call-site temperature routing exists. No per-agent hardcoded production model IDs were found; adapter tests may pass test overrides, but those are not runtime call sites.

## Flags

### Violates “no per-video AI calls”

- C02, C04, C08, C09, C10, C12, C17, and C19 are per-section, per-Short, per-platform, per-language, or failure-driven calls. C01/C03/C07/C11 are per-content calls. These all scale with content volume.

### Output judged/scored by another LLM

- C16 (`score_story_for_gate`) is an LLM scoring/classification call whose result gates story acceptance. The former script/Short quality-judge and rewrite loops are explicitly removed in source comments; no active second-LLM quality judge was found for generated scripts or visuals.

### Hardcoded model strings bypassing routing

- No active application call site passes a literal model ID. `model_override` exists in adapters and tests, but production callers omit it. Provider names (`anthropic`/`openai`) are adapter routing, not model IDs.

### Creative model actively dangerous

- C02, C03, C04, C08, C09, C10, C11, C12, C13, C14, C16, and C17 are strict-schema outputs consumed by brittle Python parsers, validators, enum coercers, field/index lookups, timestamp/media IDs, or publishing APIs. A model that changes format can cause hard crashes, retries, empty content, or silently wrong video. C18/C19 also have a brittle “JSON intended but not schema-enforced” contract.

### Other notable reliability coupling

- C08/C09 have deterministic beat-count, timestamp, assignment, enum, and media-reuse logic after the LLM response; failures can surface as render-time errors rather than at the call boundary.
- C14’s second call consumes the first call’s `editable_config`, so the pair is coupled even though each has its own schema.
