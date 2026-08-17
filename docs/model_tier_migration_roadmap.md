# Model tier migration roadmap

1. **Replace the routing table with four named tiers.** In `app/services/model_routing.py`, `app/config.py`, and deployment `.env` templates, replace PRIMARY/SECONDARY with SPECIALIST, FLAGSHIP, WORKHORSE, and BUDGET. Add the requested task→tier→temperature entries, leaving FLAGSHIP unassigned. Add startup validation for all required provider variables and reject missing/stale values; do not fall back to a default model. Reverting means redeploying the previous commit and `.env`; do not read old environment-variable names alongside the new ones. Keep `story_research` pinned to Anthropic. Use these configured IDs: OpenAI `gpt-5.5-pro`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-5.6-luna`; Anthropic `claude-fable-5`, `claude-opus-5`, `claude-sonnet-5`, `claude-haiku-4-5-20251001`.

2. **Remove AI publish-timing suggestion after tracing the setup flow.** Delete C13’s backend call, prompt/schema/task route, API endpoint, UI button/state, and related tests only after updating all callers. `ScheduleSection` already seeds per-language defaults (`UTC`, empty days, 18:00–20:00, six-hour Shorts spread), and `handleSchedule` persists them through `upsertTimings`; activation readiness requires a timing row but does not reject empty `optimal_days`. The defaults therefore make the separate static-default follow-up unnecessary. The UI exposes the empty day picker but does not explicitly warn that no days are selected.

3. **Thread temperature without changing existing behavior by omission.** Add an optional temperature parameter through `call_llm`, `call_llm_structured`, `call_llm_structured_with_usage`, and `call_llm_with_tools`, then through both provider adapters. Pass the task-table value at each listed call site; omitted temperature must preserve today’s provider default. Do not touch prompts, schemas, max tokens, retries, or tool-loop behavior. Add one test only: omitting temperature produces a request identical to today’s.

4. **Log requested and answered model identity.** Log the provider response’s actual `response.model` at both adapter leaves, alongside the requested model ID. This is logging only: no persistence, migration, or schema change. The step covers every adapter call, including the three Specialist tasks where routing may differ from the answered model.

## Open questions

- `CLAUDE_TIER=dev` is deleted with the old branch; no replacement mode.
- Answered-model identity is logged only.
- C13’s static-default follow-up is dropped: existing `ScheduleSection` defaults are persisted and satisfy the timing-row readiness check.

## Observations / separate follow-up work

- `tests/test_harness_gate_score_display.py` cannot collect because it imports the missing `DISCOVERY_NONE_MESSAGE` from `test_pipeline/test_full_pipeline.py`. This predates the tier migration and is outside its scope.
- `tests/test_local_quality_scripts.py` cannot collect because `scripts.local_quality.common` is absent. This predates the tier migration and is outside its scope.
- Five OpenAI adapter tests fail under the repository’s test stub because it does not provide the SDK exception classes (`RateLimitError`, `APITimeoutError`, and related types). No production task currently selects the OpenAI provider path; this is separate test-fixture work.
- Anthropic rejects `temperature` for the Claude 5 model family (HTTP 400, `temperature is deprecated for this model`). A live run exposed this when `story_gate_scoring` at `0.2` failed while `story_premise` at `1.0` passed.
- The OpenAI adapter still forwards temperature when supplied. This is untested against `gpt-5.5-pro` / `gpt-5.6-*`, which may have the same restriction; verify before running with `LLM_PROVIDER=openai`.
