from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.services.image_model_registry import MODEL_CAPABILITIES, resolve_model_alias
from app.services.llm_provider_registry import resolve_provider


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://user:password@localhost:5432/content_factory"
    redis_url: str = "redis://localhost:6379"

    # Master text-LLM provider switch (roadmaps/llm_provider_switch_roadmap.md).
    # "anthropic" (default) reproduces every existing behavior unchanged.
    # "openai" is not yet wired into any call path as of this Phase 0
    # groundwork — setting it today changes nothing until the Phase 1-3
    # dispatch layer and provider-aware model routing land. See
    # llm_provider_registry.py for the per-provider capability table this
    # validates against.
    llm_provider: str = "anthropic"

    anthropic_api_key: str = ""
    # Roadmap 4.2 / audit S-2 (exec-6): both slots are Sonnet-class so no
    # MODEL_ROUTING task defaults to Haiku anymore. (The SECONDARY_MODEL-tier
    # quality gate this note originally referenced, script_quality_check, was
    # itself deleted by the Elimination Mandate — see
    # code_report/forensic_output_audit_borrasca_run.md D1.1.)
    primary_model: str = "claude-sonnet-5"
    secondary_model: str = "claude-sonnet-4-6"
    # "dev" forces the configured secondary model for every Claude call except hard quality/tool exceptions.
    # "prod" uses MODEL_ROUTING (the default). Set CLAUDE_TIER=dev in .env during development.
    claude_tier: str = "prod"
    elevenlabs_api_key: str = ""
    openai_api_key: str = ""
    # OpenAI model IDs for the two MODEL_ROUTING slots
    # (roadmaps/llm_provider_switch_roadmap.md §7 Phase 3 wires these into
    # resolve_model() when llm_provider="openai"; unread by any runtime code
    # path as of this Phase 0 groundwork). Left empty by default — required
    # only once an operator opts into LLM_PROVIDER=openai.
    openai_primary_model: str = ""
    openai_secondary_model: str = ""

    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    telegram_webhook_url: str = ""     # set in production; leave empty to use polling in dev
    telegram_webhook_secret: str = "" # random string for X-Telegram-Bot-Api-Secret-Token verification

    fal_key: str = ""
    google_knowledge_graph_api_key: str = ""

    fernet_key: str = ""
    secret_key: str = "change-me-in-production"

    remotion_path: str = "./remotion"
    media_path: str = "./media"      # base directory for audio/video files
    # Full path to the node binary to use for Remotion (must be Node ≥18).
    # Set in .env when nvm is used: NODE_BIN=/home/user/.nvm/versions/node/v20.19.6/bin/node
    node_bin: str = "node"

    # Remotion --concurrency value for normal renders.
    # High-video-count renders (>40 video sections) are capped at render_concurrency // 2 (min 1).
    # Safe-retry renders always use concurrency=1.
    render_concurrency: int = 4

    # Chunked rendering: split long MainVideo renders into segments and concatenate with ffmpeg.
    # Reduces Chromium memory pressure for videos longer than chunk_duration_sec.
    # Set CHUNKED_RENDER_ENABLED=false to disable (e.g. short test videos or when ffmpeg unavailable).
    chunked_render_enabled: bool = True
    chunk_duration_sec: int = 90

    # Parallel chunk rendering: number of chunks rendered concurrently (ThreadPoolExecutor).
    # Default 1 (sequential) — safe for any VPS. Set CHUNK_PARALLEL_WORKERS=2 only after
    # measuring single-chunk peak RSS on the VPS (/usr/bin/time -v npx remotion render ...).
    # Rule: enable parallelism only when 2× single-chunk peak RSS < 80% of total RAM.
    chunk_parallel_workers: int = 1

    # Remotion pre-bundling: bundle the Remotion project once per code change instead of
    # re-bundling on every render call. Hash of src/ tree + package-lock determines reuse.
    # Set REMOTION_PRE_BUNDLE=true to enable; old bundles auto-pruned (keep last 2).
    remotion_pre_bundle: bool = False

    # Agent 4 child Shorts: cap individual visual holds so sparse remaps do not
    # leave one image on screen for long short-form spans.
    #
    # A 5000 ms value (independent review of real output, code_report/
    # 8abd7fea_independent_video_output_review.md, finding 9) was tried and
    # reverted: a real run (code_report/36e0ec63-3ce1-467e-aaba-251a9a85844c_logs.txt)
    # showed real Shorts consistently come back with ~19-25 beats over
    # ~100-120s of audio — averaging almost exactly 5000 ms/beat with zero
    # headroom — so the hard beats*max_hold>=duration invariant in
    # map_storyboard_beats_to_timestamps() (VISUAL_DENSITY_INVARIANT_FAILED)
    # failed for nearly every child Short language, in both cases where it
    # would have passed at 6000.
    #
    # A second lowering attempt, 6000 -> 3000 (TikTok short-native pacing pass,
    # operator request: "avoid static holds >3s unless narratively justified"),
    # hit VISUAL_DENSITY_INVARIANT_FAILED on its first real live run (content
    # fbfac459, a ~104.5 s Solo Short: beats=33 max_hold_ms=3000
    # capacity_ms=99000 duration_ms=104520). Root-caused rather than reverted
    # outright: the run requested 58 beats (duration_ms /
    # short_visual_beat_seconds_target), Claude's 3 sub-batches delivered 40,
    # and `_drop_surplus_fallback_beats()`'s thinning floor
    # (`min_fallback_beat_hold_ms`, 1600 ms — tuned for the OLD, sparser
    # ~3s/beat target) then dropped 7 more beats from one 8-beat fallback
    # cluster crammed into a 3580 ms real span, landing at 33 — 2 short of
    # the 35 this cap required. That floor is now shape-aware
    # (`short_min_fallback_beat_hold_ms`, below) so a dense Short's fallback
    # clusters aren't thinned against a floor sized for a much sparser
    # target. `short_visual_beat_seconds_target` was also pulled back from
    # 1.8 to 2.2 — 58 requested beats needed 3 Claude sub-batches, and two of
    # the three independently undershot their own sub-target by 39-58%;
    # 2.2s/beat needs ~48 beats/3 sub-batches for this same video, less
    # compounded under-delivery risk than 58/3. With both fixes, this cap is
    # set to 4000 rather than re-tested at 3000 outright — real margin
    # (needs only 27 beats for a 104.5 s video, vs. the 33-40 this exact
    # run's beats-before-thinning already showed even under the old, more
    # aggressive settings) without re-running the same live experiment a
    # third time in immediate succession. Do not lower this again without a
    # real multi-run sample proving delivered (not requested) beat counts
    # hold a real margin above `duration_ms / candidate_cap`.
    short_visual_max_hold_ms: int = 4000

    # Hook-window visual density (TikTok short-native pacing pass): the first
    # `short_visual_hook_window_ms` of ANY short-form render (Solo Short direct
    # storyboard, or a child-of-parent Short's remapped beats) additionally caps
    # each beat at `short_visual_hook_max_hold_ms` instead of the general
    # `short_visual_max_hold_ms` above — a viewer decides whether to keep
    # watching in the first few seconds, and a static opening frame reads as
    # low-production-value. Applied as a pure post-mapping backstop in
    # `_apply_visual_hold_cap()` (advances the next existing beat, exactly like
    # the general cap — never creates a beat or touches audio/subtitle timing).
    # Never applied to parent long-form rendering.
    short_visual_hook_window_ms: int = 3000
    short_visual_hook_max_hold_ms: int = 1500

    # Target seconds-per-beat used to size the storyboard's target_beat_count
    # for short-form content only (Solo Shorts' direct storyboard pass;
    # child-of-parent Shorts are remapped from the parent's own beats via a
    # separate prompt, see _SHORT_REMAP_SYSTEM_PROMPT in storyboard.py).
    # Replaces the generic 3.0s fallback for short-form generation so a Short
    # is asked for meaningfully more beat density than the old default —
    # denser cuts read as energetic; a 3s/beat average is a slideshow at
    # TikTok/Reels pacing. Parent long-form pacing (4.0s/beat, `youtube_long`)
    # is untouched.
    #
    # 2.5 seconds is the pacing target. The separate 4.0-second maximum hold
    # is only a hard safety ceiling and must never be used as the target.
    short_visual_beat_seconds_target: float = 2.5

    # Minimum real-time span (ms) a beat inside a proportional-fallback
    # cluster may hold before `_drop_surplus_fallback_beats()` thins it —
    # short-form override of `min_fallback_beat_hold_ms` (1600 ms) above.
    # Added the same day as the `short_visual_max_hold_ms` /
    # `short_visual_beat_seconds_target` root-cause fix documented there:
    # 1600 ms was tuned against a ~3s/beat target and, applied unchanged to a
    # denser short-form target, thinned an 8-beat fallback cluster down to
    # just 1 surviving beat for a 3580 ms real span — because
    # `_drop_surplus_fallback_beats()` also reserves a slot for the trusted
    # anchor beat immediately preceding the cluster, 1600 ms leaves room for
    # only 2 total slots (3580 // 1600 = 2) in that span. 1000 ms is not an
    # arbitrary retune: it matches `INTENSITY_FLOOR_MS["high"]` (storyboard.py)
    # — a mismatched (fallback) beat is deliberately allowed to hold no
    # LESS time than a legitimately-matched high-intensity beat already can,
    # never less. Never applied to parent long-form content.
    short_min_fallback_beat_hold_ms: int = 1000

    # Shorts "Part N of M" corner label. Remotion renders subtitles ONLY
    # (audit G-0) — this label is the single allowed, operator-approved
    # exception. The operator requires this series-position label throughout
    # every standalone Short, so it is enabled by default.
    short_part_label_enabled: bool = True

    # Channel logo watermark (CLAUDE.md §8.9) — a static, semi-transparent
    # overlay burned into every render for a channel with a derived
    # logo_watermark_path. Never per-video-generated; one derivation reused
    # across every render for that channel. width_pct is a fraction of the
    # composition's own frame width, aspect preserved on the image itself.
    channel_watermark_opacity: float = 0.55
    channel_watermark_width_pct: float = 0.12

    # Agent 4 parent long-form: last-line hold cap after timestamp mapping. Even
    # if every upstream guard (hint proximity window, anchor span sanity) is
    # defeated, no non-terminal parent beat may hold a single image longer than
    # this. Applied in split_into_beats() by advancing the next beat — never by
    # creating beats or touching audio/subtitle timing.
    #
    # A 7000 ms value (independent review of real output, finding 9 above)
    # was tried and reverted: a real run made this cap tight enough to force
    # a cascading chain of consecutive over-cap shortenings near the end of a
    # 116-beat parent video, which pushed the terminal beat's forced start
    # past its own fixed end (duration_ms) — a zero-width last beat that
    # failed Agent 5's props sanity check ("Section 115: end <= start") and
    # failed the render entirely for both languages. See
    # `_apply_visual_hold_cap()` in `agent4_visuals/subagents/storyboard.py`
    # for the defensive floor added alongside this revert. 9000 restores the
    # original, proven-safe margin; do not lower this again without a
    # real-run proof that no beat sequence can chain-collapse the terminal
    # beat at the new value.
    parent_visual_max_hold_ms: int = 9000

    # Minimum real-time span a beat inside a proportional-fallback cluster may
    # hold before it is deterministically thinned (content 069d8d06 diagnostic,
    # 2026-08-05): when several consecutive beats fail hint matching and land
    # in the same short gap between two trusted anchors, proportional
    # interpolation can pack them into sub-second/low-second slices — each one
    # showing an image unrelated to the instant of narration it plays against.
    # _drop_surplus_fallback_beats() (agent4_visuals/subagents/storyboard.py)
    # keeps only as many evenly-spaced beats from such a cluster as this floor
    # allows, dropping the rest, rather than shipping a rapid-fire run of
    # mismatched flashes.
    min_fallback_beat_hold_ms: int = 1600

    # 214377ac audit finding 4 / Gate C: a fallback beat's visual content
    # was authored for a DIFFERENT narration position than where proportional
    # interpolation finally placed it — that mismatch is not detectable by
    # any deterministic scoring signal tested (content-word overlap and
    # proper-noun overlap both failed to separate known-bad fallback beats
    # from good real-anchored ones on real data), so fallback status itself
    # (script_text_missing=True) is treated as the defect and regenerated
    # unconditionally, capped per content to bound worst-case paid-call cost.
    # See _regenerate_fallback_beat_visuals() in agent4_visuals/subagents/storyboard.py.
    fallback_beat_visual_regen_cap: int = 5

    # Post-render verification: run ffprobe/blackdetect/silencedetect after every render.
    # Set VERIFY_RENDERS=false to skip (e.g. in CI or when ffmpeg is unavailable).
    verify_renders: bool = True

    # Dev-mode transcription (roadmap 6.7 / audit §8.6): when True, local
    # faster-whisper runs FIRST and the OpenAI Whisper API is the fallback —
    # zeroes out Whisper spend during iteration. Default False: OpenAI Whisper
    # stays primary in production (quality: word timings from the hosted model).
    whisper_local_primary: bool = False

    # Agent 3 TTS post-processing (pre-next-test roadmap Tier 1 R1): any
    # interior narration silence longer than this is capped to this length.
    # A real production run measured 31% of a 12:40 video as near-digital
    # silence (219 gaps ≥0.5s, median 1.1s) — paragraph-per-sentence scripts
    # × ElevenLabs v3 per-utterance pauses, with nothing bounding pause
    # length anywhere. Applied per TTS chunk, BEFORE concatenation and
    # section-boundary computation, so Whisper, beats, captions, and
    # section_boundaries all derive from the compressed audio and can never
    # desync. Set to 0 (or negative) to disable compression entirely.
    audio_max_interior_silence_ms: int = 650

    # TikTok short-native narration pacing (operator request: Shorts should
    # feel fast, energetic, and continuous — not a slower-paced long-form
    # voice compressed into a short window). All four settings below apply
    # ONLY when generate_audio()/prepare_script_for_tts() are called with
    # is_short_episode=True (Solo Shorts and child-of-parent Shorts alike);
    # parent long-form narration is unaffected by any of them.

    # Tighter interior-silence cap for Shorts than settings.audio_max_interior_silence_ms
    # above (350ms vs. 650ms) — a Short has ~90 real seconds to hook a viewer,
    # so dead air is more costly there than in a 10+ minute parent video.
    short_audio_max_interior_silence_ms: int = 350
    # Short-form ceiling for the two deliberately-longer "dramatic" gaps
    # _compress_interior_silence() still allows per chunk (900ms for parent
    # long-form) — a genuine narrative pause in a Short should still be
    # noticeably shorter than one in a 10+ minute video.
    short_audio_dramatic_silence_max_ms: int = 500

    # Deterministic reveal-gated pause insertion (_apply_pacing_markers()):
    # how many "..." (or "[dramatic pause]" for eleven_v3) markers may be
    # mechanically inserted into a Short's narration on top of whatever the
    # script itself already contains. The long-form cap is 6
    # (_MAX_PAUSE_INSERTIONS); Shorts used to get a HIGHER cap of 10 under the
    # theory that "denser content benefits from more pacing cues" — backwards
    # for a format that should read as one continuous, energetic take. Each
    # insertion is still gated on _is_reveal_beat_sentence() scoring >= 2 (a
    # real reveal, not just a transition word), so this is a ceiling on an
    # already-rare event, not a blanket pause generator.
    short_audio_max_reveal_pause_insertions: int = 2

    # Audio-design mix stability (live-canary follow-up, content 8087411a,
    # roadmap code_report/audio_image_alignment_and_mix_stability_roadmap.md
    # Fix 5): the Remotion-native ducking envelope
    # (remotion_builder._build_audio_mix_props) merges two nearby narration
    # speech-ranges into one continuous "speaking" period only when the gap
    # between them is <= this many ms; a gap larger than it triggers a full
    # duck release/re-engage cycle. The long-form default (120ms, hardcoded
    # in the function, unchanged) is well under this pipeline's own
    # 350-500ms short-form interior-silence caps above — every ordinary
    # inter-phrase pause in a Short was triggering a release/re-engage
    # cycle, which independent measurement traced to perceived "background
    # music instability." Short props building passes this value explicitly;
    # main (long-form) props building keeps the function's 120ms default.
    short_audio_duck_merge_gap_ms: int = 600

    # TikTok narration speed multiplier — applied only to TTS models whose
    # provider API actually accepts numeric speed control: ElevenLabs
    # eleven_multilingual_v2 / eleven_flash_v2_5 (VoiceSettings.speed).
    # Deliberately NOT applied to eleven_v3 — ElevenLabs' v3 (alpha) model
    # does not expose a numeric speed control at all (pacing is controlled
    # entirely through audio tags and punctuation; see tts.py's
    # AUDIO_TAGS_INSTRUCTION/_apply_pacing_markers) — sending "speed" to it
    # would be an unverified assumption this codebase is not permitted to
    # test against the live API (CLAUDE.md §19.1). Set to 1.0 to disable.
    short_tts_speed_multiplier: float = 1.10

    # Agent 4 image routing. The master switch remains the incident-response
    # kill switch; model choice is controlled by the four tier bindings below.
    image_routing_enabled: bool = True
    image_model_cheap: str = "flux_2_flash"
    image_model_default: str = "gpt_image_2_medium"
    image_model_high: str = "seedream_5_pro"
    image_model_identity: str = "seedream_5_pro_edit"
    image_model_identity_fallback: str = "nano_banana_2_edit"
    image_routing_default_threshold: int = 2
    image_routing_high_threshold: int = 4
    image_routing_cover_frame_floor: str = "default"

    @model_validator(mode="after")
    def validate_llm_provider(self):
        self.llm_provider = resolve_provider(self.llm_provider)
        # roadmaps/llm_provider_switch_roadmap.md §7 Phase 3: fail loud at
        # settings load — not three tasks into a run when the first
        # openai-routed call finally needs a model ID that was never
        # configured (model_routing._configured_model()'s own guard is the
        # runtime backstop; this is the earlier, preferred failure point).
        if self.llm_provider == "openai":
            missing = [
                name for name in ("openai_primary_model", "openai_secondary_model")
                if not getattr(self, name)
            ]
            if missing:
                raise ValueError(
                    f"LLM_PROVIDER=openai requires {', '.join(missing)} to be set "
                    f"(env: {', '.join(n.upper() for n in missing)})"
                )
        return self

    @model_validator(mode="after")
    def validate_image_model_bindings(self):
        if not 0 <= self.image_routing_default_threshold < self.image_routing_high_threshold:
            raise ValueError(
                "IMAGE_ROUTING thresholds must satisfy 0 <= DEFAULT < HIGH"
            )
        self.image_routing_cover_frame_floor = self.image_routing_cover_frame_floor.strip().lower()
        if self.image_routing_cover_frame_floor not in {"cheap", "default", "high"}:
            raise ValueError(
                "IMAGE_ROUTING_COVER_FRAME_FLOOR must be cheap, default, or high"
            )
        for field in (
            "image_model_cheap", "image_model_default", "image_model_high",
            "image_model_identity", "image_model_identity_fallback",
        ):
            value = getattr(self, field).strip()
            setattr(self, field, value)
            if not value:
                if field in ("image_model_cheap", "image_model_default"):
                    raise ValueError(f"{field.upper()} must be bound")
                continue
            model_key = resolve_model_alias(value)
            if field in ("image_model_identity", "image_model_identity_fallback") and not MODEL_CAPABILITIES[model_key]["supports_reference"]:
                raise ValueError(f"{field.upper()}={value!r} does not support reference images")
        return self

    # Agent 6 roadmap (code_report/agent6_metadata_roadmap.md), Check 6 /
    # Phase E: metadata sits in METADATA_PENDING_APPROVAL, reviewable/editable
    # by the operator, until check_metadata_auto_approve()'s periodic sweep
    # promotes it to METADATA_APPROVED once this many seconds have passed
    # since Content.metadata_generated_at. Default 3600 (1 hour) — operator-
    # confirmed, mirrors the TODO brief's original suggestion.
    metadata_auto_approve_seconds: int = 3600

    # Phase 1 of code_report/elevenlabs_audio_design_roadmap.md — audio-design
    # (music/ambience/SFX) feature-flag surface. Mirrors the image_routing_*
    # shape above: a master switch plus one switch per capability, everything
    # defaulting off until an operator opts in. Nothing in the pipeline reads
    # these yet — Phase 1 is foundation only (this config plus a standalone,
    # uncalled client module, app/services/elevenlabs_audio_client.py).
    audio_design_enabled: bool = False
    audio_design_allow_sfx: bool = False
    audio_design_allow_ambience: bool = False
    audio_design_allow_music: bool = False
    audio_design_sfx_volume: float = 0.8
    audio_design_ambience_volume: float = 0.5
    audio_design_music_volume: float = 0.35

    # Phase 9: explicit Short policy. Child and Solo Shorts both use these;
    # ambience defaults off to avoid crowding the denser short-form mix,
    # while music and sparse foreground SFX remain available.
    short_audio_design_allow_sfx: bool = True
    short_audio_design_allow_ambience: bool = False
    short_audio_design_allow_music: bool = True
    short_audio_design_sfx_volume: float = 0.9
    short_audio_design_ambience_volume: float = 0.35
    short_audio_design_music_volume: float = 0.30

    # Live-canary fix (content 3ff882b4): the v1 deterministic SFX planner
    # fires a cue on every qualifying beat regardless of how close the
    # previous cue was — a real 87s Short with 9 "object"-motif beats (common
    # in a hoarding/object-heavy story) fired 11 near-identical "clunk"
    # sounds, including three within 6 seconds of each other. This is a
    # minimum real-time gap enforced across ALL motifs after planning, before
    # generation — the closest-together cue in a colliding pair is dropped
    # (lower beat_intensity loses; earlier wins on a tie), never both.
    audio_design_min_sfx_spacing_ms: int = 6000

    # Live-canary fix (prisoners/forgery counterfeiting review): the 6s
    # spacing above is a much higher CUE DENSITY relative to video length in
    # a ~90s Short than in an 8-12 minute long-form video — proportionally
    # far more SFX-triggered bed ducks per minute (AudioDesignTracks.tsx's
    # per-cue duck, below) than the same mechanism produces in long-form,
    # read by a real review as "background intensity changes... noticeable
    # rather than invisible." Short-form callers pass this wider spacing
    # instead; long-form is completely unaffected (it never reads this
    # setting). See `plan_sfx_cues_for_beats(..., is_short_episode=True)`.
    short_audio_design_min_sfx_spacing_ms: int = 9000

    # Platform publishing credential verification / Agent 7 roadmap
    # (code_report/agent7_publisher_and_credential_verification_roadmap.md).
    # App-level OAuth client identifiers — shared across every channel; each
    # channel's own per-(language, platform) access/refresh token lives
    # encrypted in ChannelPlatform.credentials_encrypted, never here.
    tiktok_client_key: str = ""
    tiktok_client_secret: str = ""

    # This backend's own externally-reachable origin, used to build the
    # OAuth redirect_uri registered with each platform's developer console
    # (must match exactly what's registered there). Providers reject
    # non-HTTPS redirect URIs outside local development — set a real public
    # HTTPS domain here before connecting a platform in production.
    public_base_url: str = "http://localhost:8000"
    # Origin of the Agent 1 setup wizard SPA — used only as the postMessage
    # target origin the OAuth callback page's confirmation script posts to
    # (roadmap §7's popup+postMessage pattern; the wizard never navigates
    # away from itself, so no deep-link/resume routing was needed).
    frontend_base_url: str = "http://localhost:5173"


settings = Settings()
