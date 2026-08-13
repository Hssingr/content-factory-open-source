"""Agent 4 — v1 deterministic SFX-cue planner (roadmap Phase 5,
`code_report/elevenlabs_audio_design_roadmap.md`).

Ownership: Agent 4 (roadmap §6 Decision 1 — planning+generation lives
alongside Agent 4's existing visual-planning-and-generation scope, mirrored
here the same way `app.services.flux_client` is a shared, agent-agnostic
client Agent 4 already owns the calling side of). Agent 5 stays
render-only: nothing in this module is imported by `app.agents.agent5_render`.

**v1 only — deterministic, no AI call (roadmap §6 Decision 13 / Overengineering
flags):** a fixed Python table maps each beat's already-generated
`motif`/`beat_intensity` (Agent 4's existing storyboard schema, CLAUDE.md
§11.4) to a Sound Effects prompt template. Only motifs that represent a
genuinely discrete, sound-producing physical event get an entry — ambient/
background motifs are `environment`-driven and are Phase 6 (Ambience)
scope, not this table's job (roadmap §2.3: "a door slam vs. a room tone").
A v2 AI-driven planner (`call_claude_structured(task="audio_design_planning",
...)`) is explicitly deferred until this v1 output has been reviewed and
shown insufficient — do not build it speculatively.

No-op by default: `generate_sfx_cues_for_language_beats()` returns its input
completely unchanged unless both `settings.audio_design_enabled` and
`settings.audio_design_allow_sfx` are `True` (both default `False`, Phase 1).
"""

from __future__ import annotations

import logging
import re
import uuid

from app.config import settings
from app.services.elevenlabs_audio_client import generate_music_cached, generate_sound_effect_cached

logger = logging.getLogger(__name__)

# v1 deterministic motif -> beat_intensity -> SFX prompt template mapping.
# Extend this table when a new motif needs a discrete SFX cue — never fork a
# second table. Motifs not listed here (face, photo, exterior, text,
# reflection, document, room, other) are not sound-producing events in v1
# and deliberately receive no cue — a documented sparsity, not an omission.
# "hands" IS listed (live-canary fix, prisoners/forgery counterfeiting review):
# a close-up hands-doing-something beat (stamping, counting, operating
# machinery) is one of the most common shots in a craft/process story and was
# previously silently given zero SFX at all — neither this generic table nor
# the story-specific refinement below covered it, since the refinement is
# gated to `object`/`other` only. "hands" now gets the same
# concept-keyword-first, generic-fallback-second treatment as "object".
_SFX_PROMPT_TEMPLATES: dict[str, dict[str, str]] = {
    "doorway": {
        "high":   "a heavy door slamming shut abruptly",
        "medium": "a door opening and closing with a creak",
        "low":    "a door latch clicking softly shut",
    },
    "corridor": {
        "high":   "urgent footsteps running fast on a hard floor",
        "medium": "footsteps walking steadily down a hallway",
        "low":    "a single soft footstep on a wooden floor",
    },
    "clock": {
        "high":   "a clock chiming loudly with tense mechanical ticking",
        "medium": "a clock ticking steadily in a quiet room",
        "low":    "a faint, distant clock tick",
    },
    "phone": {
        "high":   "a phone ringing loudly and insistently",
        "medium": "a phone ringtone, one short burst",
        "low":    "a muffled phone vibrating on a table",
    },
    "screen": {
        "high":   "a sharp urgent electronic alert beep",
        "medium": "a soft electronic notification chime",
        "low":    "a faint electronic hum from a screen",
    },
    "object": {
        "high":   "a heavy object dropping and clattering onto a hard floor",
        "medium": "an object being set down firmly on a hard surface",
        "low":    "a soft rustle of paper or cloth",
    },
    "hands": {
        "high":   "hands moving quickly and firmly over an object or surface, brisk friction and contact",
        "medium": "hands handling an object steadily, soft friction and occasional contact",
        "low":    "a faint, soft sound of hands lightly touching a surface",
    },
}

# Sound effects play under narration, never over it — a conservative
# starting relative volume (Phase 8 owns real ducking; this is a static
# fallback until then, mirroring Decision 12's own "starting default, not
# locked" framing for the ducking target).
_DEFAULT_SFX_VOLUME = 0.8
_DEFAULT_AMBIENCE_VOLUME = 0.5
_DEFAULT_MUSIC_VOLUME = 0.35

# Storyboard environment enum -> restrained, loop-friendly room-tone prompt.
# Prompts explicitly exclude foreground events so Phase 5 SFX and Phase 6
# ambience do not compete for the same sonic role.
#
# Keys must match `_VALID_ENVIRONMENTS` in
# `app.agents.agent4_visuals.subagents.storyboard` (and the `environment`
# enum in the storyboard schema) exactly — this dict has no second source of
# truth to stay in sync with. A live-canary review (2026-08-10) found this
# table had drifted from that enum: it used "domestic_interior" where the
# real beat field is "indoor_domestic" (a commonly-dominant environment, so
# every one of its ambience beats silently fell through to the generic
# "other" prompt instead of a room tone), was entirely missing
# "corridor_interior"/"abstract_dark"/"open_landscape", and carried three
# dead keys ("outdoor_rural"/"medical"/"school") that no beat can ever
# produce. Fixed to the real 12-value enum.
_AMBIENCE_PROMPTS: dict[str, str] = {
    "underwater": "subtle underwater ambience, muted currents and distant bubbles, no music, no foreground events",
    "indoor_office": "quiet office room tone, soft ventilation and distant activity, no voices, no music",
    "indoor_domestic": "quiet residential room tone, subtle house creaks and distant air movement, no voices, no music",
    "forest_nature": "subtle forest ambience, light wind through leaves and distant birds, no music",
    "urban_street": "distant city street ambience, restrained traffic wash and footsteps, no horns, no music",
    "corridor_interior": "quiet interior hallway ambience, faint room tone and distant muffled activity, no voices, no music",
    "abstract_dark": "subtle low ambient drone, minimal texture, no voices, no music, no foreground events",
    "open_landscape": "open outdoor ambience, gentle wind and distant natural room tone, no music",
    "laboratory": "quiet laboratory ambience, soft ventilation and low equipment hum, no alarms, no music",
    "industrial": "restrained industrial ambience, low machinery rumble and ventilation, no alarms, no music",
    "vehicle": "steady vehicle interior ambience, low engine and road noise, no horns, no music",
    "other": "subtle neutral atmospheric room tone, no voices, no music, no foreground events",
}


def _section_environment(section: dict, beats: list[dict]) -> str:
    """Return the dominant beat environment within a real section window."""
    start, end = int(section.get("start_ms", 0)), int(section.get("end_ms", 0))
    counts: dict[str, int] = {}
    for beat in beats:
        overlap = min(end, int(beat.get("audio_end_ms", 0))) - max(start, int(beat.get("audio_start_ms", 0)))
        if overlap > 0:
            env = str(beat.get("environment") or "other")
            counts[env] = counts.get(env, 0) + overlap
    return max(counts, key=counts.get) if counts else "other"


# Minimum duration a beat-derived environment run must span before it earns
# its own ambience clip — a run shorter than this is folded into a
# neighboring run instead. Without this floor, a single stray/misclassified
# beat's `environment` value would force an extra generated ambience clip
# and an extra audible switch, recreating in miniature the exact
# "background keeps changing" complaint `_environment_runs_from_beats()`
# exists to reduce (live-canary fix, prisoners/forgery counterfeiting
# review — see the module-level note above `_environment_runs_from_beats`).
_MIN_AMBIENCE_RUN_MS = 4_000


def _environment_runs_from_beats(beats: list[dict]) -> list[dict]:
    """Group consecutive beats sharing one `environment` value into scene runs.

    This is the ambience "section" source for content whose real TTS
    `section_boundaries` carries no per-scene granularity — always true for
    flat, unsectioned Short narration: a Short's script has no
    `[INTRO]`/`[SECTION N]`/`[OUTRO]` markers, so `AudioFile
    .section_boundaries` collapses to exactly one entry spanning the whole
    video (`_split_script_into_section_units()` in `agent3_audio/services/tts.py`
    returns a single unit for unmarked text). `plan_ambience_for_sections()`
    fed that one entry can only ever pick ONE ambience texture for the
    entire Short, regardless of how many distinct physical settings the
    beats actually visit (prison -> print shop -> riverside -> prison) —
    the direct, structural cause of a real review calling out ambience as
    "not specific enough to every scene."

    Pure, deterministic, no AI call — reuses each beat's own already-
    generated `environment` field (Agent 4's storyboard schema, same value
    `_section_environment()` already reads). Runs shorter than
    `_MIN_AMBIENCE_RUN_MS` are folded into a neighboring run so a single
    stray/misclassified beat can't force an extra ambience switch.
    """
    ordered = sorted(beats, key=lambda b: int(b.get("audio_start_ms", 0) or 0))
    raw_runs: list[dict] = []
    for beat in ordered:
        start_ms = int(beat.get("audio_start_ms", 0) or 0)
        end_ms = int(beat.get("audio_end_ms", 0) or 0)
        if end_ms <= start_ms:
            continue
        environment = str(beat.get("environment") or "other")
        if raw_runs and raw_runs[-1]["environment"] == environment:
            raw_runs[-1]["end_ms"] = max(raw_runs[-1]["end_ms"], end_ms)
        else:
            raw_runs.append({"environment": environment, "start_ms": start_ms, "end_ms": end_ms})

    if not raw_runs:
        return []

    # Fold any run under the floor into a neighbor, then re-coalesce any runs
    # that end up ADJACENT and sharing one environment as a result (folding a
    # short blip into its predecessor can bring two same-environment runs
    # next to each other with nothing left between them) — looped to a fixed
    # point so a cascade of folds/coalesces (a short run between two runs of
    # the SAME environment, for example) fully collapses in one call rather
    # than leaving a redundant extra run one merge pass would have caught.
    runs = raw_runs
    changed = True
    while changed:
        changed = False
        merged: list[dict] = [dict(runs[0])]
        for run in runs[1:]:
            if (run["end_ms"] - run["start_ms"]) < _MIN_AMBIENCE_RUN_MS:
                merged[-1]["end_ms"] = max(merged[-1]["end_ms"], run["end_ms"])
                changed = True
            elif merged[-1]["environment"] == run["environment"]:
                merged[-1]["end_ms"] = max(merged[-1]["end_ms"], run["end_ms"])
                changed = True
            else:
                merged.append(dict(run))
        # The very first run has no earlier run to absorb into if it's short
        # — fold it forward into the second run instead.
        if len(merged) > 1 and (merged[0]["end_ms"] - merged[0]["start_ms"]) < _MIN_AMBIENCE_RUN_MS:
            merged[1]["start_ms"] = merged[0]["start_ms"]
            merged.pop(0)
            changed = True
        runs = merged

    return [
        {
            "section_type": "scene",
            "section_index": idx,
            "start_ms": run["start_ms"],
            "end_ms": run["end_ms"],
        }
        for idx, run in enumerate(runs)
    ]


def plan_ambience_for_sections(section_boundaries: list[dict], beats: list[dict]) -> list[dict]:
    """Pure deterministic section-level ambience plan using real TTS spans."""
    planned = []
    for section in section_boundaries or []:
        start, end = int(section.get("start_ms", 0)), int(section.get("end_ms", 0))
        if end <= start:
            continue
        environment = _section_environment(section, beats)
        planned.append({
            "section_type": section.get("section_type", "body"),
            "section_index": section.get("section_index"),
            "start_ms": start,
            "end_ms": end,
            "environment": environment,
            "prompt": _AMBIENCE_PROMPTS.get(environment, _AMBIENCE_PROMPTS["other"]),
            "local_path": "",
            "duration_ms": 0,
            "volume": _DEFAULT_AMBIENCE_VOLUME,
            "loop": True,
        })
    return planned


def generate_ambience_for_sections(
    content_id: uuid.UUID,
    section_boundaries: list[dict] | None,
    beats: list[dict],
    *,
    inherited: list[dict] | None = None,
    is_short_episode: bool = False,
) -> list[dict]:
    """Plan and resolve ambience, failing open per section.

    Child content may pass its parent's assignments. Matching section
    type/index reuses the cached parent asset while retaining the child's own
    real section timing; unmatched sections generate normally.
    """
    allowed = settings.audio_design_allow_ambience and (
        not is_short_episode or settings.short_audio_design_allow_ambience
    )
    if not (settings.audio_design_enabled and allowed):
        return []
    # A section_boundaries list whose entries carry a real `section_type`
    # (parent long-form content — always "intro"/"body"/"outro", see
    # `agent3_audio.services.tts._parse_section_context()`) is used as-is,
    # regardless of how many entries it has. Flat, unsectioned Short
    # narration produces boundary entries with `section_type=None`
    # (`_parse_section_context()` on unmarked text) — that is the real
    # signal this content has no genuine per-scene granularity to derive
    # ambience windows from, NOT bare entry count: a valid single-"intro"
    # section list must still be used as-is, never treated as "flat." Only
    # when every entry lacks a real `section_type` (or the list is empty)
    # does this fall back to grouping the already-timestamped beats' own
    # `environment` field into scene runs instead (see
    # `_environment_runs_from_beats()` above).
    effective_sections = section_boundaries or []
    if not any(entry.get("section_type") for entry in effective_sections):
        effective_sections = _environment_runs_from_beats(beats)
    planned = plan_ambience_for_sections(effective_sections, beats)
    inherited_by_key = {
        (item.get("section_type"), item.get("section_index")): item
        for item in (inherited or []) if item.get("local_path")
    }
    for item in planned:
        item["volume"] = (
            settings.short_audio_design_ambience_volume
            if is_short_episode else settings.audio_design_ambience_volume
        )
        parent_item = inherited_by_key.get((item["section_type"], item["section_index"]))
        if parent_item:
            item.update({
                "prompt": parent_item.get("prompt", item["prompt"]),
                "environment": parent_item.get("environment", item["environment"]),
                "local_path": parent_item["local_path"],
                "duration_ms": int(parent_item.get("duration_ms", 0)),
            })
            continue
        try:
            path, measured_ms = generate_sound_effect_cached(
                item["prompt"], str(content_id), asset_type="ambience",
                duration_seconds=30.0,
                cache_key_extra=f"section={item['section_type']}:{item['section_index']}",
                unit_label="ambience",
            )
            item["local_path"], item["duration_ms"] = path, measured_ms
        except Exception as exc:
            logger.warning(
                "AUDIO_DESIGN_AMBIENCE_FAILED_NONFATAL content_id=%s section=%s:%s error=%s",
                content_id, item["section_type"], item["section_index"], exc,
            )
    return [item for item in planned if item["local_path"]]


def _section_delivery_mood(section: dict, position: int, total: int) -> str:
    """Reuse Agent 3's deterministic delivery signal without a second taxonomy."""
    section_type = str(section.get("section_type") or "body")
    if section_type == "intro":
        return "curious, restrained opening"
    if section_type == "outro":
        return "somber, reflective ending"
    index = section.get("section_index")
    if index is not None and int(index) <= 2:
        return "tense, gradual buildup"
    if total and position >= total - 2:
        return "tense, urgent climax"
    return "tense, forward-moving suspense"


def build_music_prompt(
    section_boundaries: list[dict] | None,
    *,
    channel_niche: str = "",
    channel_tone: str = "",
) -> str:
    """Pure deterministic per-content score prompt from existing signals."""
    sections = section_boundaries or []
    moods = []
    for position, section in enumerate(sections):
        mood = _section_delivery_mood(section, position, len(sections))
        if not moods or moods[-1] != mood:
            moods.append(mood)
    arc = " -> ".join(moods) if moods else "tense, restrained narrative underscore"
    context = ", ".join(x.strip() for x in (channel_niche, channel_tone) if x and x.strip())
    return (
        "Instrumental cinematic background score for spoken narration. "
        f"Content context: {context or 'narrative documentary storytelling'}. "
        f"Emotional arc: {arc}. No vocals, no spoken words, no abrupt ending, "
        "subtle arrangement that stays beneath dialogue."
    )


def generate_music_for_content(
    content_id: uuid.UUID,
    duration_ms: int,
    section_boundaries: list[dict] | None,
    *,
    channel_niche: str = "",
    channel_tone: str = "",
    inherited: dict | None = None,
    is_short_episode: bool = False,
) -> dict | None:
    """Resolve one per-content instrumental score, failing open.

    Child-of-parent Shorts reuse the parent's persisted score. Other content
    uses prompt-only composition with best-effort duration, which is always
    independently measured by the shared client.
    """
    allowed = settings.audio_design_allow_music and (
        not is_short_episode or settings.short_audio_design_allow_music
    )
    if not (settings.audio_design_enabled and allowed):
        return None
    if inherited and inherited.get("local_path"):
        result = dict(inherited)
        if is_short_episode:
            result["volume"] = settings.short_audio_design_music_volume
        return result
    if duration_ms <= 0:
        return None
    prompt = build_music_prompt(
        section_boundaries, channel_niche=channel_niche, channel_tone=channel_tone,
    )
    try:
        path, measured_ms = generate_music_cached(
            prompt, str(content_id), music_length_ms=duration_ms,
            force_instrumental=True,
        )
    except Exception as exc:
        logger.warning("AUDIO_DESIGN_MUSIC_FAILED_NONFATAL content_id=%s error=%s", content_id, exc)
        return None
    return {
        "prompt": prompt,
        "local_path": path,
        "requested_duration_ms": duration_ms,
        "duration_ms": measured_ms,
        "volume": (
            settings.short_audio_design_music_volume
            if is_short_episode else settings.audio_design_music_volume
        ),
        "force_instrumental": True,
    }


def plan_sfx_prompt(motif: str, beat_intensity: str) -> str:
    """Pure v1 deterministic lookup: motif + beat_intensity -> SFX prompt.

    Returns ``""`` (never ``None``) when the motif has no discrete-sound
    mapping in v1's table or the intensity value is unrecognized. No
    network, no AI call, no randomness — the same value in, same value out
    every time.
    """
    tier = _SFX_PROMPT_TEMPLATES.get(motif or "")
    if not tier:
        return ""
    return tier.get(beat_intensity or "medium", "")


# Live-canary fix (operator review, content 90f2cbcd-74a9-401e-a17f-f75c1113253d):
# "object"/"other" are v1's two catch-all motifs — every real object in a
# story (a printing press, a stack of banknotes, a lake, a stamp) collapses
# onto the same two generic templates ("a heavy object dropping..." / "an
# object being set down..."), which reads as a repetitive, disconnected
# "generic transition hit" rather than a sound tied to what the beat is
# actually depicting. TikTok's own audio guidance treats sound/voiceover/
# effects as attention and retention tools, not decoration — a cue that
# could belong to any beat in any story fails that bar.
#
# This table is a deterministic, keyword-driven REFINEMENT of the existing
# object/other lookup, not a replacement for it and not a v2 AI planner
# (this module's own Decision 13 rule, above `plan_sfx_prompt()`, still
# holds — no AI call here either). It only ever engages for `object`/`other`
# motif beats and only when the beat's own `flux_prompt`/`visual_intent`
# names one of these concrete, sound-producing concepts — the five
# structural motifs (doorway/corridor/clock/phone/screen) already have a
# reliable, specific sound and are never second-guessed by this table.
# Extend this table (never fork a second one) when a new recurring,
# unambiguous, sound-producing concept is identified in a future review.
_SFX_STORY_KEYWORD_TEMPLATES: dict[str, dict[str, str]] = {
    "printing_press": {
        "high":   "an industrial printing press slamming and clanking loudly at full speed",
        "medium": "a printing press operating steadily with rhythmic mechanical clunks",
        "low":    "a printing press idling with a faint mechanical hum",
    },
    "paper": {
        "high":   "a thick stack of paper slapping down and riffling loudly",
        "medium": "papers being shuffled and stacked with a steady rustle",
        "low":    "a soft rustle of paper",
    },
    "stamp": {
        "high":   "a heavy rubber stamp thudding down hard onto paper repeatedly",
        "medium": "a rubber stamp pressing down onto paper with a firm thud",
        "low":    "a single soft stamp press onto paper",
    },
    "machinery": {
        "high":   "heavy industrial machinery clanking and grinding at full operation",
        "medium": "machinery humming and clicking steadily",
        "low":    "a faint distant machinery hum",
    },
    "cash_handling": {
        "high":   "a thick wad of banknotes being riffled and slapped down forcefully",
        "medium": "banknotes being counted and stacked with a steady riffle",
        "low":    "a soft riffle of banknotes",
    },
    "water_impact": {
        "high":   "a heavy splash as a large object plunges into deep water",
        "medium": "water sloshing and rippling steadily",
        "low":    "a faint lap of water",
    },
}

# Keyword/phrase (base, singular form only — see _plural_aware_phrase_pattern
# below) -> concept. Deliberately conservative: unambiguous terms only (no
# bare "press"/"water"/"money", which would false-positive on unrelated
# scenes — "under pressure", a rainy street, a metaphor). Same accepted
# false-positive/negative tradeoff as every other deterministic keyword
# table in this codebase (§7.9/§11.4's own documented convention).
_SFX_STORY_KEYWORD_TRIGGERS: dict[str, tuple[str, ...]] = {
    "printing_press": ("printing press", "printing plate"),
    "paper": ("paper", "document", "newspaper", "ledger", "manuscript"),
    "stamp": ("stamp", "stamping", "inspect", "inspecting", "inspection"),
    "machinery": ("machinery", "machine", "gear", "engine", "mechanism", "cog"),
    # "money"/"bank note"/"forged"/"forgery"/"counterfeit" added (live-canary
    # fix, prisoners/forgery counterfeiting review): the original list
    # required an exact "banknote"/"currency"/"cash"/"bill"/"pound note"/
    # "coin" match, so a beat whose flux_prompt said "hands stacking forged
    # money" or "a forger examining counterfeit notes" matched nothing and
    # silently fell through to the generic object/high template ("a heavy
    # object dropping and clattering") — the exact "generic editorial impact
    # accent" this table exists to eliminate.
    # "money" is added despite this table's own documented conservatism note
    # above naming it as a rejected bare word: that concern is about
    # NARRATION text, where "money" can appear metaphorically ("worth the
    # money", "money can't buy..."). This lookup only ever inspects
    # `flux_prompt`/`visual_intent` (checked in `plan_story_specific_sfx_prompt()`
    # below) — already-concrete, camera-pointable scene descriptions per
    # Principle A/B2 of the storyboard prompt, not narration prose — so the
    # metaphor risk does not transfer. A bare "note" is deliberately NOT
    # added for the same conservatism reason: unlike "money" it names a
    # common physical object with many unrelated depictions (a musical note,
    # a sticky note, a note on a door) even inside a scene description; only
    # the unambiguous "bank note" / "pound note" / "banknote" phrase forms
    # are matched.
    "cash_handling": (
        "banknote", "bank note", "currency", "cash", "bill", "pound note", "coin",
        "money", "forger", "forgery", "forged", "forging",
        "counterfeit", "counterfeiter", "counterfeiting",
    ),
    "water_impact": ("lake", "river", "splash", "splashing", "submerge", "plunge", "plunging"),
}


def _plural_aware_phrase_pattern(phrase: str) -> str:
    """Word-boundary regex source for a keyword or short phrase, tolerant of
    a trailing "s"/"es" on the LAST word only ("printing press" also matches
    "printing presses"). Same convention as flux_generator.py's
    `_plural_aware_keyword_pattern` — a real live-canary fix in that module
    (plural forms silently missed a whole keyword class) extended here to
    cover multi-word phrases, which that single-word helper doesn't handle.
    """
    words = phrase.split()
    parts = [re.escape(w) for w in words[:-1]]
    parts.append(re.escape(words[-1]) + "(?:e?s)?")
    return r"\b" + r"\s+".join(parts) + r"\b"


_SFX_STORY_KEYWORD_RES: dict[str, "re.Pattern[str]"] = {
    concept: re.compile(
        "|".join(_plural_aware_phrase_pattern(w) for w in words), re.IGNORECASE,
    )
    for concept, words in _SFX_STORY_KEYWORD_TRIGGERS.items()
}
# Motifs this refinement is allowed to override — the two generic catch-alls,
# plus "hands" (live-canary fix: a hands-doing-something beat is one of the
# most common shots in a craft/process story — stamping, counting,
# operating machinery — and was previously excluded from both this
# refinement AND the generic v1 table, so it silently got zero SFX at all).
# The five structural motifs (doorway/corridor/clock/phone/screen) keep
# their existing, reliable v1 sound unconditionally.
_SFX_STORY_KEYWORD_MOTIFS = frozenset({"object", "other", "hands"})


def _match_story_specific_sfx_concept(beat: dict) -> str:
    """Return the matched story-specific SFX concept name for a beat, or ``""``.

    Extracted out of `plan_story_specific_sfx_prompt()` so a caller that also
    needs to know WHICH concept matched (not just the resulting prompt text —
    see `_classify_sfx_duck_class()` below) doesn't have to duplicate this
    matching logic or re-derive the concept from the prompt string.
    """
    if str(beat.get("motif") or "") not in _SFX_STORY_KEYWORD_MOTIFS:
        return ""
    text = f"{beat.get('flux_prompt', '')} {beat.get('visual_intent', '')}"
    for concept, pattern in _SFX_STORY_KEYWORD_RES.items():
        if pattern.search(text):
            return concept
    return ""


def plan_story_specific_sfx_prompt(beat: dict, beat_intensity: str) -> str:
    """Deterministic keyword refinement of the generic object/other SFX
    templates — see the module comment above `_SFX_STORY_KEYWORD_TEMPLATES`.

    Returns `""` (never `None`) when the beat's motif isn't one of the two
    catch-alls this refinement applies to, or when no concept keyword is
    found in the beat's own `flux_prompt`/`visual_intent` text. Checked in
    a fixed table-iteration order (Python dict order = definition order) —
    the first matching concept wins; a beat naming more than one concept is
    an accepted, rare edge case, not specially resolved.
    """
    concept = _match_story_specific_sfx_concept(beat)
    if not concept:
        return ""
    return _SFX_STORY_KEYWORD_TEMPLATES[concept].get(beat_intensity or "medium", "")


# ── Per-cue bed-duck strength classification (live-canary fix, prisoners/
# forgery counterfeiting review) ────────────────────────────────────────────
# A discrete, percussive cue ("impact") should still punch through the
# music/ambience bed; a continuous, textural cue ("texture" — a machine
# hum, a paper rustle, an idling press) is meant to blend into the bed, not
# fight it for -7dB every time it plays. Before this, every cue got the same
# flat duck (`AudioDesignTracks.tsx`'s single `_SFX_BED_DUCK_MULTIPLIER`),
# which is part of what made background intensity read as "changes are
# noticeable rather than invisible" in a real review — especially in a
# Short, where cues are proportionally much more frequent than in long-form.
_SFX_TEXTURAL_CONCEPTS = frozenset({"machinery", "printing_press", "paper", "clock", "hands"})


def _classify_sfx_duck_class(concept_or_motif: str, beat_intensity: str) -> str:
    """Return ``"impact"`` or ``"texture"`` for a resolved SFX cue.

    Deterministic, no AI call — same accepted judgment-call tradeoff as every
    other classification table in this module (not every concept/intensity
    combination is encoded exactly). A concept that is inherently continuous
    (an operating machine, an idling press, paper handling, a ticking clock,
    hands moving) defaults to "texture" regardless of intensity — it isn't a
    discrete event to punch through. Everything else defaults to "impact"
    only at "high" intensity (a genuine shock/reveal moment deserves to cut
    through); "medium"/"low" default to "texture" so the ordinary case blends
    into the bed rather than ducking it.
    """
    if concept_or_motif in _SFX_TEXTURAL_CONCEPTS:
        return "texture"
    return "impact" if beat_intensity == "high" else "texture"


_INTENSITY_RANK: dict[str, int] = {"high": 2, "medium": 1, "low": 0}

# Live-canary fix (content 254c2605-c5e6-494f-b15e-9d8e52b1558e): a real
# production Short tagged a beat depicting a row of period gravestones — the
# story's memorial/aftermath beat, narrated over "Twenty-one people died
# because nobody listened" — as beat_intensity="high" (a legitimate read of
# its emotional/narrative stakes) with motif="object". v1's table has no
# concept of "high" meaning anything other than "loud/kinetic physical
# event," so it fired the object/high template verbatim: "a heavy object
# dropping and clattering onto a hard floor" under a solemn graveside shot —
# the exact "generic impact accent" complaint this planner exists to avoid.
# `beat_intensity` measures narrative weight, not physical loudness, and the
# two diverge exactly at a quiet-but-significant beat like this one.
#
# Deterministic keyword suppression, same word-boundary keyword-matching
# convention already used elsewhere in this codebase for a real, accepted
# false-positive/negative tradeoff in exchange for staying AI-call-free
# (`_IMAGE_STYLE_NEGATIVE_CONSTRAINTS` in system_prompt.py,
# `detect_niche_tone_contradiction()` in niche_tone_check.py) — no v2
# AI-driven planner, per this module's own Decision 13 rule above.
_SOMBER_CONTENT_KEYWORDS = (
    "grave", "graves", "gravestone", "gravestones", "cemetery", "cemeteries",
    "tombstone", "tombstones", "headstone", "headstones", "funeral", "funerals",
    "memorial", "memorials", "mourning", "mourner", "mourners", "coffin",
    "coffins", "casket", "caskets", "burial", "grieving", "eulogy",
)
_SOMBER_KEYWORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(word) for word in _SOMBER_CONTENT_KEYWORDS) + r")\b",
    re.IGNORECASE,
)


def _is_somber_beat_content(beat: dict) -> bool:
    """Pure keyword check against a beat's own visual_intent/flux_prompt —
    no AI call, no network. See the module comment above
    `_SOMBER_CONTENT_KEYWORDS` for the real defect this guards against.
    """
    text = f"{beat.get('visual_intent', '')} {beat.get('flux_prompt', '')}"
    return bool(_SOMBER_KEYWORD_RE.search(text))


def _apply_sfx_cue_spacing(
    beats: list[dict], *, min_spacing_ms: int | None = None,
) -> list[dict]:
    """Drop a planned SFX cue that fires too close to the last KEPT cue.

    v1's motif -> intensity lookup fires independently per beat with no
    awareness of what any other beat just planned — on a story whose
    storyboard naturally produces many beats of the same qualifying motif
    (e.g. "object" beats in a hoarding story), this let cues cluster only a
    few seconds apart, reading as a repetitive, disconnected "clunk-clunk-
    clunk" rather than deliberate sound design (live-canary fix, content
    3ff882b4: 3 near-identical cues inside a single 6-second window).

    Greedy forward scan over already-timestamp-mapped beats (``audio_start_ms``
    must already be real, not a hint): the window re-baselines only on a KEPT
    cue, so a run of colliding candidates is thinned to one per
    ``min_spacing_ms`` window rather than comparing every candidate back to
    the very first one in the run. When two cues collide, the LOWER
    ``beat_intensity`` one is dropped (earlier wins on a tie) — a deterministic,
    no-AI-call selection, consistent with the rest of this v1 planner.

    Pure function: returns new beat dicts, never mutates the input.
    """
    spacing_ms = int(
        min_spacing_ms if min_spacing_ms is not None
        else settings.audio_design_min_sfx_spacing_ms
    )
    if spacing_ms <= 0:
        return list(beats)

    result = [dict(beat) for beat in beats]
    last_kept_idx: int | None = None
    last_kept_ms = 0.0
    for idx, beat in enumerate(result):
        if not beat.get("sfx_prompt"):
            continue
        start_ms = float(beat.get("audio_start_ms", 0) or 0)
        if last_kept_idx is None or (start_ms - last_kept_ms) >= spacing_ms:
            last_kept_idx, last_kept_ms = idx, start_ms
            continue

        # Collides with the last kept cue — drop whichever has the lower
        # beat_intensity; the earlier one wins a tie.
        this_rank = _INTENSITY_RANK.get(str(beat.get("beat_intensity") or "medium"), 1)
        kept_rank = _INTENSITY_RANK.get(
            str(result[last_kept_idx].get("beat_intensity") or "medium"), 1,
        )
        if this_rank > kept_rank:
            logger.info(
                "AUDIO_DESIGN_SFX_CUE_SKIPPED_SPACING beat_order=%s reason=lower_intensity "
                "replaced_by_beat_order=%s gap_ms=%.0f spacing_ms=%d",
                result[last_kept_idx].get("beat_order", last_kept_idx),
                beat.get("beat_order", idx), start_ms - last_kept_ms, spacing_ms,
            )
            result[last_kept_idx]["sfx_prompt"] = ""
            last_kept_idx, last_kept_ms = idx, start_ms
        else:
            logger.info(
                "AUDIO_DESIGN_SFX_CUE_SKIPPED_SPACING beat_order=%s reason=too_close "
                "kept_beat_order=%s gap_ms=%.0f spacing_ms=%d",
                beat.get("beat_order", idx),
                result[last_kept_idx].get("beat_order", last_kept_idx),
                start_ms - last_kept_ms, spacing_ms,
            )
            beat["sfx_prompt"] = ""
    return result


def plan_sfx_cues_for_beats(beats: list[dict], *, is_short_episode: bool = False) -> list[dict]:
    """Plan (never generate) an SFX cue for every qualifying beat, then
    thin the result so no two cues fire closer together than the resolved
    minimum spacing (see ``_apply_sfx_cue_spacing()``) —
    ``settings.short_audio_design_min_sfx_spacing_ms`` when
    ``is_short_episode`` (wider, since a Short's much shorter runtime would
    otherwise pack proportionally far more cues, and therefore far more
    bed-duck dips, into every minute than long-form gets), otherwise
    ``settings.audio_design_min_sfx_spacing_ms``.

    Returns new beat dicts (the input list/dicts are never mutated) with
    ``sfx_prompt``/``sfx_duck_class``/``sfx_local_path``/``sfx_duration_ms``
    keys added. ``sfx_duck_class`` (``"impact"`` or ``"texture"``, ``""``
    when no cue was planned) lets the render layer duck the bed harder for a
    genuine punch-through moment and barely/not at all for a cue meant to
    blend into it — see ``_classify_sfx_duck_class()``. ``sfx_local_path``
    is left pending (``""``) for every beat — `resolve_sfx_cues_for_beats()`
    below is what actually calls the ElevenLabs client via the Phase 3
    cache. Spacing is applied BEFORE resolution so a cue dropped for spacing
    never costs a paid generation call in the first place.
    """
    planned: list[dict] = []
    for beat in beats:
        new_beat = dict(beat)
        intensity = new_beat.get("beat_intensity", "")
        if _is_somber_beat_content(new_beat):
            new_beat["sfx_prompt"] = ""
            new_beat["sfx_duck_class"] = ""
            logger.info(
                "AUDIO_DESIGN_SFX_CUE_SKIPPED_SOMBER_CONTENT beat_order=%s motif=%s "
                "intensity=%s",
                new_beat.get("section_order", new_beat.get("beat_order")),
                new_beat.get("motif", ""), intensity,
            )
        else:
            concept = _match_story_specific_sfx_concept(new_beat)
            if concept:
                story_prompt = _SFX_STORY_KEYWORD_TEMPLATES[concept].get(intensity or "medium", "")
            else:
                story_prompt = ""
            if story_prompt:
                new_beat["sfx_prompt"] = story_prompt
                new_beat["sfx_duck_class"] = _classify_sfx_duck_class(concept, intensity)
                logger.info(
                    "AUDIO_DESIGN_SFX_CUE_STORY_SPECIFIC beat_order=%s motif=%s "
                    "intensity=%s prompt=%s duck_class=%s",
                    new_beat.get("section_order", new_beat.get("beat_order")),
                    new_beat.get("motif", ""), intensity, story_prompt,
                    new_beat["sfx_duck_class"],
                )
            else:
                motif = new_beat.get("motif", "")
                new_beat["sfx_prompt"] = plan_sfx_prompt(motif, intensity)
                new_beat["sfx_duck_class"] = (
                    _classify_sfx_duck_class(motif, intensity) if new_beat["sfx_prompt"] else ""
                )
        new_beat.setdefault("sfx_local_path", "")
        new_beat.setdefault("sfx_duration_ms", 0)
        planned.append(new_beat)
    spacing_ms = (
        settings.short_audio_design_min_sfx_spacing_ms
        if is_short_episode else settings.audio_design_min_sfx_spacing_ms
    )
    return _apply_sfx_cue_spacing(planned, min_spacing_ms=spacing_ms)


def resolve_sfx_cues_for_beats(beats: list[dict], content_id: uuid.UUID) -> list[dict]:
    """Resolve every planned (pending) SFX cue via the Phase 3 cached client.

    Mutates and returns the same list of dicts in place. A single cue's
    generation failure is caught, logged, and skipped (``sfx_local_path``
    stays ``""`` — pending/absent) — it never raises and never touches any
    other beat, matching the roadmap's "a cue that fails generation
    degrades that one cue only" acceptance criterion.
    """
    for beat in beats:
        prompt = beat.get("sfx_prompt", "")
        if not prompt or beat.get("sfx_local_path"):
            continue
        beat_order = beat.get("section_order", beat.get("beat_order"))
        try:
            local_path, duration_ms = generate_sound_effect_cached(
                prompt, str(content_id), asset_type="sfx",
            )
        except Exception as exc:
            logger.warning(
                "AUDIO_DESIGN_SFX_CUE_FAILED_NONFATAL content_id=%s beat_order=%s "
                "prompt=%s error=%s",
                content_id, beat_order, prompt, exc,
            )
            continue
        beat["sfx_local_path"] = local_path
        beat["sfx_duration_ms"] = duration_ms
        logger.info(
            "AUDIO_DESIGN_SFX_CUE_RESOLVED content_id=%s beat_order=%s prompt=%s "
            "path=%s duration_ms=%d",
            content_id, beat_order, prompt, local_path, duration_ms,
        )
    return beats


def generate_sfx_cues_for_language_beats(
    content_id: uuid.UUID, beats: list[dict], *, is_short_episode: bool = False,
) -> list[dict]:
    """Single entrypoint: plan + resolve SFX cues for one language's beats.

    No-op — returns ``beats`` completely unchanged (the same object, not a
    copy) — unless both ``settings.audio_design_enabled`` and
    ``settings.audio_design_allow_sfx`` are ``True``. This is the
    master-switch-plus-per-capability gating shape every other
    `audio_design_*`/`image_routing_*` flag in this codebase already uses
    (CLAUDE.md §11.5). Callers (Agent 4's visual orchestrator) own
    re-persisting the returned beats — this function performs no DB I/O.
    """
    allowed = settings.audio_design_allow_sfx and (
        not is_short_episode or settings.short_audio_design_allow_sfx
    )
    if not (settings.audio_design_enabled and allowed):
        return beats
    planned = plan_sfx_cues_for_beats(beats, is_short_episode=is_short_episode)
    return resolve_sfx_cues_for_beats(planned, content_id)


def extract_resolved_sfx_cues(
    beats: list[dict], *, default_volume: float = _DEFAULT_SFX_VOLUME,
) -> list[dict]:
    """Pure shape transform: resolved beat SFX fields -> caller-supplied `sfx_cues` input list.

    Returns ``[]`` when no beat has a resolved (non-pending) ``sfx_local_path``.
    Produces exactly the ``{"path", "start_ms", "duration_ms", "volume",
    "duck_class"}`` shape `app.agents.agent5_render.services.remotion_builder`'s
    `_build_sfx_cues_props()` (Phase 4, CLAUDE.md §7.9) accepts as its
    caller-supplied input — mirroring `_build_music_props()`/
    `_build_ambience_props()`'s own ``"path"``-keyed input contract, which
    `_build_sfx_cues_props()` itself converts to the ``"src"``-keyed props
    JSON shape. ``duck_class`` (live-canary fix, prisoners/forgery
    counterfeiting review) lets the render layer duck the music/ambience bed
    per-cue instead of by one flat constant — see
    `_classify_sfx_duck_class()`; a cue predating this field (persisted
    before it existed) has no ``sfx_duck_class`` key at all and defaults to
    ``"impact"`` here, matching the flat duck strength every cue used to get.
    """
    cues: list[dict] = []
    for beat in beats:
        local_path = beat.get("sfx_local_path", "")
        if not local_path:
            continue
        cues.append({
            "path":        local_path,
            "start_ms":    beat.get("audio_start_ms", 0),
            "duration_ms": beat.get("sfx_duration_ms", 0),
            "volume":      default_volume,
            "duck_class":  beat.get("sfx_duck_class") or "impact",
        })
    return cues
