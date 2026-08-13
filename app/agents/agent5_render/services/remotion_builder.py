"""Remotion composition builder — assembles all video data into a JSON props file.

The props file is the single source of truth consumed by the Remotion React project.
It is written to ``{media_path}/remotion_props/`` and passed to the Remotion CLI.

Layout of the main props file (build_main_props):
  {
    "content_id": "...",
    "language": "fr",
    "audio_file": "/media/audio/.../fr.mp3",
    "duration_ms": 479300,
    "sections": [...],
    "subtitles": {"style": "standard", "captions": [...]}
  }

Layout of a Short props file (build_short_props — used by Standalone short architecture child short episodes
when they eventually render with the Short.tsx 9:16 composition):
  {
    "content_id": "...",
    "language": "fr",
    "audio_file": "/media/audio/.../fr.mp3",
    "short_index": 0,
    "start_ms": 0,
    "end_ms": 57000,
    "duration_ms": 57000,
    "sections": [...],
    "subtitles": {"style": "karaoke", "captions": [...]},
    "part_label": "Partie 1/3",
    "total_parts": 3
  }
"""

import json
import logging
import os
from pathlib import Path

from app.config import settings

logger = logging.getLogger(__name__)

# Roadmap 2b / audit P0-2 (code_report/forensic_output_audit_borrasca_run.md):
# mirrors Agent 3's cross-timeline invariant at the props-building layer.
_TIMELINE_DRIFT_TOLERANCE = 0.02  # 2%
_REMOTION_FPS = 30


def _build_audio_mix_props(
    whisper_words: list[dict] | None,
    *,
    timeline_start_ms: int = 0,
    duration_ms: int,
    merge_gap_ms: int = 120,
) -> dict:
    """Build merged narration speech windows for Remotion-native ducking.

    ``merge_gap_ms`` is the max silence between two words' ranges that still
    counts as "one continuous speaking period" — a gap wider than it ends
    the current range and starts a new one, which the Remotion ducking
    envelope reads as a real release/re-engage cycle (attack_ms/release_ms
    below). The default (120ms) is long-form's original value; short-form
    callers pass a wider value (settings.short_audio_duck_merge_gap_ms) so
    an ordinary inter-phrase pause — up to 350-500ms by design, see
    settings.short_audio_max_interior_silence_ms/
    short_audio_dramatic_silence_max_ms — doesn't itself trigger a duck
    release (live-canary follow-up, content 8087411a).
    """
    ranges: list[dict] = []
    for word in whisper_words or []:
        raw_start = word.get("start_ms")
        raw_end = word.get("end_ms")
        start = int(raw_start if raw_start is not None else float(word.get("start", 0)) * 1000)
        end = int(raw_end if raw_end is not None else float(word.get("end", 0)) * 1000)
        start, end = start - timeline_start_ms, end - timeline_start_ms
        start, end = max(0, start), min(duration_ms, end)
        if end <= start:
            continue
        if ranges and start - ranges[-1]["end_ms"] <= merge_gap_ms:
            ranges[-1]["end_ms"] = max(ranges[-1]["end_ms"], end)
        else:
            ranges.append({"start_ms": start, "end_ms": end})
    return {
        "speech_ranges": ranges,
        # -10 dB, centered in Decision 12's 8-12 dB starting range.
        "duck_multiplier": 10 ** (-10 / 20),
        "attack_ms": 120,
        "release_ms": 240,
        "crossfade_ms": 400,
    }


def _tile_section_frame_ranges(
    sections: list[dict], *, timeline_start_ms: int, duration_ms: int,
    fps: int = _REMOTION_FPS,
) -> list[tuple[int, int]]:
    """Convert shared millisecond boundaries to gap-free nominal frame ranges.

    Every internal boundary is rounded exactly once and shared by both adjacent
    beats. This avoids the one-frame holes caused by independently rounding a
    beat's start and duration (e.g. 59,680→64,125 ms at 30 fps).
    """
    if not sections:
        return []
    starts = [
        round(((int(section.get("audio_start_ms", 0)) - timeline_start_ms) / 1000) * fps)
        for section in sections
    ]
    starts[0] = 0
    total_frames = max(1, -(-duration_ms * fps // 1000))
    ranges: list[tuple[int, int]] = []
    for index, start in enumerate(starts):
        start = max(0, start)
        end = starts[index + 1] if index + 1 < len(starts) else total_frames
        ranges.append((start, max(start + 1, end)))
    return ranges


def _sections_for_remotion(
    sections: list[dict], *, timeline_start_ms: int, duration_ms: int,
) -> list[dict]:
    ranges = _tile_section_frame_ranges(
        sections, timeline_start_ms=timeline_start_ms, duration_ms=duration_ms,
    )
    return [
        {
            **_section_for_remotion(section),
            "render_start_frame": start_frame,
            "render_end_frame": end_frame,
        }
        for section, (start_frame, end_frame) in zip(sections, ranges)
    ]


def _assert_timeline_alignment(
    *,
    duration_ms: int,
    sections: list[dict],
    captions: list[dict],
    context: str,
) -> None:
    """Raise ValueError if the last caption end or last section end drifts
    from ``duration_ms`` by more than ``_TIMELINE_DRIFT_TOLERANCE``.

    Roadmap 2b / audit P0-2: three independent timelines flow into a render
    (``AudioFile.duration_ms``, Whisper-derived captions, ``VideoSection``-
    derived section spans) and a real production run shipped with captions
    ending at 616,580 ms while sections and the DB's own ``duration_ms``
    ended at 161,724 ms — nothing anywhere compared the three, so the props
    file silently carried both numbers into the same render. This mirrors
    ``agent3_audio.services.audio._assert_duration_transcript_alignment()``
    at the last checkpoint before a corrupted timeline reaches Remotion.

    Args:
        duration_ms: Expected audio duration in milliseconds.
        sections:    Raw section/beat dicts (before `_section_for_remotion()`
                     field trimming — `audio_end_ms` is unaffected either way).
        captions:    Caption chunks as they will be embedded in the props file.
        context:     Human-readable identifier for the error message.

    Raises:
        ValueError: If either comparison exceeds the tolerance.
    """
    if duration_ms <= 0:
        return

    last_section_end_ms = max((s.get("audio_end_ms") or 0 for s in sections), default=0)
    last_caption_end_ms = max((c.get("end_ms") or 0 for c in captions), default=0)

    mismatches: list[str] = []
    if last_section_end_ms > 0:
        drift = abs(last_section_end_ms - duration_ms) / duration_ms
        if drift > _TIMELINE_DRIFT_TOLERANCE:
            mismatches.append(
                f"last_section_end_ms={last_section_end_ms} vs duration_ms={duration_ms} "
                f"(drift={drift:.1%})"
            )
    if last_caption_end_ms > 0:
        drift = abs(last_caption_end_ms - duration_ms) / duration_ms
        if drift > _TIMELINE_DRIFT_TOLERANCE:
            mismatches.append(
                f"last_caption_end_ms={last_caption_end_ms} vs duration_ms={duration_ms} "
                f"(drift={drift:.1%})"
            )

    if mismatches:
        raise ValueError(
            f"Timeline alignment invariant violated in {context}: " + "; ".join(mismatches)
        )


def _assert_audio_cues_within_bounds(
    *,
    duration_ms: int,
    sfx_cues: list[dict] | None,
    context: str,
) -> None:
    """Raise ValueError if any SFX cue starts before 0 or extends past this
    video's own ``duration_ms`` beyond the timeline drift tolerance.

    Parallels ``_assert_timeline_alignment()`` (Phase 4 of
    `code_report/elevenlabs_audio_design_roadmap.md`) — the same
    "catch a corrupted timeline before it reaches Remotion" checkpoint,
    scoped to the new optional audio-cue list. Music/ambience need no
    equivalent check: both play from the composition's own start and are
    bounded by the composition's own duration automatically (a static,
    single continuous track has no per-cue start/end to drift).

    Args:
        duration_ms: Expected video duration in milliseconds.
        sfx_cues:    Raw cue dicts (``start_ms``/``duration_ms`` keys) as
                     supplied by the caller — before ``_build_sfx_cues_props()``
                     field trimming.
        context:     Human-readable identifier for the error message.

    Raises:
        ValueError: If any cue starts negative or ends past duration_ms
            beyond tolerance.
    """
    if not sfx_cues or duration_ms <= 0:
        return

    problems: list[str] = []
    for i, cue in enumerate(sfx_cues):
        start = cue.get("start_ms", 0)
        dur = cue.get("duration_ms", 0)
        end = start + dur
        if start < 0:
            problems.append(f"sfx_cues[{i}] start_ms={start} is negative")
        drift = abs(end - duration_ms) / duration_ms if end > duration_ms else 0.0
        if end > duration_ms and drift > _TIMELINE_DRIFT_TOLERANCE:
            problems.append(
                f"sfx_cues[{i}] end_ms={end} exceeds duration_ms={duration_ms} "
                f"(drift={drift:.1%})"
            )

    if problems:
        raise ValueError(
            f"Audio cue alignment invariant violated in {context}: " + "; ".join(problems)
        )


def _build_watermark_props(
    watermark_path: str | None,
    opacity: float = settings.channel_watermark_opacity,
) -> dict | None:
    """Build the ``watermark`` props block for a channel's derived logo
    watermark (CLAUDE.md §8.9), or None when the channel has no logo.

    ``watermark_path`` is already relative to media_path (the same
    convention ``Channel.logo_watermark_path`` is stored in —
    ``channels/{id}/logo/watermark.png``), so it needs no further
    resolution before being handed to Remotion's ``staticFile()``, unlike
    ``audio_file_path`` (an absolute filesystem path) above.

    ``opacity`` is the operator-chosen transparency
    (``Channel.watermark_opacity``, set from the Logo wizard step's live
    slider) — callers pass it explicitly; the ``settings`` default here is
    only a fallback for a caller that has no channel context.
    """
    if not watermark_path:
        return None
    return {
        "src": watermark_path,
        "opacity": opacity,
        "width_pct": settings.channel_watermark_width_pct,
        "corner": "bottom_right",
    }


# ── Audio design (Phase 4, code_report/elevenlabs_audio_design_roadmap.md) ──
# Optional music/ambience/SFX props, mirroring the watermark pattern above
# exactly: caller supplies an already-resolved local path (relative to
# media_path, the same contract watermark_path already uses — Phase 3's
# generate_sound_effect_cached() returns paths in exactly this shape), the
# builder returns None/[] when nothing is supplied, and the props dict key
# is omitted entirely (never null) rather than written as an empty value.
# No generation call anywhere in this module — Agent 5 remains a pure
# consumer of already-resolved cue data (CLAUDE.md §11A.1); this file does
# not import the shared ElevenLabs audio-design client module at all.

_DEFAULT_AUDIO_CUE_VOLUME = 1.0


def _build_music_props(music: dict | None) -> dict | None:
    """Build the ``music`` props block from a caller-supplied
    ``{"path": str, "volume": float}`` dict, or None when no music was
    supplied. ``path`` is already relative to media_path (see the section
    docstring above) — no ``_audio_rel()`` conversion needed.

    Phase 4 proof-of-concept: static volume only, no ducking (Phase 8).
    """
    if not music or not (music.get("path") or music.get("local_path")):
        return None
    return {
        "src": music.get("path") or music["local_path"],
        "volume": music.get("volume", _DEFAULT_AUDIO_CUE_VOLUME),
    }


def _build_ambience_props(ambience: dict | list[dict] | None) -> dict | list[dict] | None:
    """Build the ``ambience`` props block from a caller-supplied
    ``{"path": str, "volume": float}`` dict, or None when no ambience was
    supplied. ``loop`` is always ``True`` in the emitted props — ambience
    beds are <=30s ElevenLabs Sound Effects clips (CLAUDE.md §7.9) tiled
    across a longer section via Remotion-native ``<Audio loop>`` (decided,
    roadmap §6 Decision 9), never a caller choice.
    """
    if isinstance(ambience, list):
        tracks = [
            {
                "src": item.get("path") or item["local_path"],
                "start_ms": int(item.get("start_ms", 0)),
                "duration_ms": max(1, int(item.get("end_ms", 0)) - int(item.get("start_ms", 0))),
                "volume": item.get("volume", _DEFAULT_AUDIO_CUE_VOLUME),
                "loop": True,
            }
            for item in ambience if (item.get("path") or item.get("local_path")) and int(item.get("end_ms", 0)) > int(item.get("start_ms", 0))
        ]
        return tracks or None
    if not ambience or not ambience.get("path"):
        return None
    return {
        "src": ambience["path"],
        "volume": ambience.get("volume", _DEFAULT_AUDIO_CUE_VOLUME),
        "loop": True,
    }


def _build_sfx_cues_props(sfx_cues: list[dict] | None) -> list[dict] | None:
    """Build the ``sfx_cues`` props list from caller-supplied
    ``{"path": str, "start_ms": int, "duration_ms": int, "volume": float,
    "duck_class": str}`` dicts, or None when no cues were supplied — an
    empty/absent cue list is omitted from the props dict entirely (same "key
    omitted, never null/empty" convention as ``music``/``ambience``/
    ``watermark``), not written as ``[]``.

    ``duck_class`` (live-canary fix, prisoners/forgery counterfeiting
    review) — ``"impact"`` or ``"texture"`` — lets ``AudioDesignTracks.tsx``
    duck the music/ambience bed per-cue instead of by one flat constant for
    every cue; defaults to ``"impact"`` (the pre-existing flat duck
    strength) when a caller doesn't supply it, so this is fully backward
    compatible with any pre-existing cue dict shape.
    """
    if not sfx_cues:
        return None
    return [
        {
            "src": cue["path"],
            "start_ms": cue.get("start_ms", 0),
            "duration_ms": cue.get("duration_ms", 0),
            "volume": cue.get("volume", _DEFAULT_AUDIO_CUE_VOLUME),
            "duck_class": cue.get("duck_class") or "impact",
        }
        for cue in sfx_cues
    ]


def _audio_rel(audio_file_path: str) -> str:
    """Return audio_file_path relative to media_path (for Remotion staticFile)."""
    media_root = Path(settings.media_path).resolve()
    try:
        return str(Path(audio_file_path).resolve().relative_to(media_root))
    except ValueError:
        # Path outside media_root — return as-is and let Remotion handle it
        return audio_file_path


def build_main_props(
    content_id: str,
    language: str,
    audio_file_path: str,
    duration_ms: int,
    sections: list[dict],
    standard_subtitles: list[dict],
    karaoke_subtitles: list[dict],
    watermark_path: str | None = None,
    watermark_opacity: float = settings.channel_watermark_opacity,
    music: dict | None = None,
    ambience: dict | list[dict] | None = None,
    sfx_cues: list[dict] | None = None,
    whisper_words: list[dict] | None = None,
) -> str:
    """Write the main video props JSON and return the file path.

    Args:
        content_id:          UUID of the content record.
        language:            Language code (e.g. "fr").
        audio_file_path:     Absolute path to the language audio file.
        duration_ms:         Total audio duration in milliseconds.
        sections:            All validated + media-enriched sections.
        standard_subtitles:  Caption chunks for the 16:9 video.
        karaoke_subtitles:   Karaoke chunks (kept for future use; not embedded here).
        watermark_path:      Channel.logo_watermark_path, or None for a
                              channel with no logo (CLAUDE.md §8.9).
        watermark_opacity:   Channel.watermark_opacity — ignored when
                              watermark_path is empty.
        music:                Optional ``{"path": str, "volume": float}`` — an
                              already-resolved music bed (CLAUDE.md §7.9/§13's
                              audio-design cache). No planner supplies this yet
                              (Phase 4 of the roadmap is render-layer plumbing
                              only) — callers pass hand-fed fixture data.
        ambience:             Optional ``{"path": str, "volume": float}`` — an
                              already-resolved ambience bed; always loops at
                              render time regardless of what this dict says.
        sfx_cues:             Optional list of
                              ``{"path": str, "start_ms": int, "duration_ms": int,
                              "volume": float}`` — already-resolved discrete cues.

    Returns:
        Absolute path to the written props JSON file.
    """
    _assert_timeline_alignment(
        duration_ms=duration_ms,
        sections=sections,
        captions=standard_subtitles,
        context=f"main props content={content_id} language={language}",
    )
    _assert_audio_cues_within_bounds(
        duration_ms=duration_ms,
        sfx_cues=sfx_cues,
        context=f"main props content={content_id} language={language}",
    )

    props_dir = _ensure_props_dir()
    file_name = f"{content_id}_{language}_main.json"
    file_path = props_dir / file_name

    props = {
        "content_id": content_id,
        "language":   language,
        "audio_file": _audio_rel(audio_file_path),   # relative to media_path (Remotion --public-dir)
        "duration_ms": duration_ms,
        "sections": _sections_for_remotion(
            sections, timeline_start_ms=0, duration_ms=duration_ms,
        ),
        "subtitles": {"style": "standard", "captions": standard_subtitles},
        "audio_mix": _build_audio_mix_props(
            whisper_words, timeline_start_ms=0, duration_ms=duration_ms,
        ),
    }
    watermark = _build_watermark_props(watermark_path, watermark_opacity)
    if watermark:
        props["watermark"] = watermark
    music_props = _build_music_props(music)
    if music_props:
        props["music"] = music_props
    ambience_props = _build_ambience_props(ambience)
    if ambience_props:
        props["ambience"] = ambience_props
    sfx_cues_props = _build_sfx_cues_props(sfx_cues)
    if sfx_cues_props:
        props["sfx_cues"] = sfx_cues_props

    _write_json(file_path, props)
    logger.info("Main props written: %s", file_path)
    return str(file_path)


def build_short_props(
    content_id: str,
    language: str,
    audio_file_path: str,
    short: dict,
    karaoke_subtitles: list[dict],
    watermark_path: str | None = None,
    watermark_opacity: float = settings.channel_watermark_opacity,
    music: dict | None = None,
    ambience: dict | list[dict] | None = None,
    sfx_cues: list[dict] | None = None,
    whisper_words: list[dict] | None = None,
) -> str:
    """Write a props JSON file for a single Short and return the file path.

    Args:
        content_id:          UUID of the content record.
        language:            Language code.
        audio_file_path:     Absolute path to the language audio file.
        short:               Short segment dict with short_index, start_ms, end_ms, sections, etc.
        karaoke_subtitles:   All karaoke captions (filtered to this Short's window).
        watermark_path:      Channel.logo_watermark_path, or None for a
                              channel with no logo (CLAUDE.md §8.9).
        watermark_opacity:   Channel.watermark_opacity — ignored when
                              watermark_path is empty.
        music:                Optional ``{"path": str, "volume": float}`` — see
                              `build_main_props()`'s docstring; same contract.
        ambience:             Optional ``{"path": str, "volume": float}`` — see
                              `build_main_props()`'s docstring; same contract.
        sfx_cues:             Optional list of already-resolved cue dicts — see
                              `build_main_props()`'s docstring; ``start_ms`` is
                              relative to this Short's own timeline (i.e.
                              already offset from the parent audio file's
                              ``start_ms``), not the underlying audio file.

    Returns:
        Absolute path to the written props JSON file.
    """
    props_dir   = _ensure_props_dir()
    short_index = short["short_index"]
    file_name   = f"{content_id}_{language}_short_{short_index}.json"
    file_path   = props_dir / file_name

    short_start = short.get("start_ms", 0)
    short_end   = short.get("end_ms", 0)
    short_captions = [
        c for c in karaoke_subtitles
        if c.get("start_ms", 0) >= short_start and c.get("end_ms", 0) <= short_end
    ]

    _assert_timeline_alignment(
        duration_ms=short_end - short_start,
        sections=short.get("sections", []),
        captions=short_captions,
        context=f"short props content={content_id} language={language} short_index={short_index}",
    )
    _assert_audio_cues_within_bounds(
        duration_ms=short_end - short_start,
        sfx_cues=sfx_cues,
        context=f"short props content={content_id} language={language} short_index={short_index}",
    )

    props = {
        "content_id":  content_id,
        "language":    language,
        "audio_file":  _audio_rel(audio_file_path),  # relative to media_path
        "short_index": short_index,
        "start_ms":    short_start,
        "end_ms":      short_end,
        "duration_ms": short_end - short_start,
        "sections":    _sections_for_remotion(
            short.get("sections", []),
            timeline_start_ms=short_start,
            duration_ms=short_end - short_start,
        ),
        "subtitles":   {"style": "karaoke", "captions": short_captions},
        "part_label":  short.get("part_label", ""),
        "total_parts": short.get("total_parts", 1),
        "audio_mix": _build_audio_mix_props(
            whisper_words, timeline_start_ms=short_start,
            duration_ms=short_end - short_start,
            merge_gap_ms=settings.short_audio_duck_merge_gap_ms,
        ),
    }
    watermark = _build_watermark_props(watermark_path, watermark_opacity)
    if watermark:
        props["watermark"] = watermark
    music_props = _build_music_props(music)
    if music_props:
        props["music"] = music_props
    ambience_props = _build_ambience_props(ambience)
    if ambience_props:
        props["ambience"] = ambience_props
    sfx_cues_props = _build_sfx_cues_props(sfx_cues)
    if sfx_cues_props:
        props["sfx_cues"] = sfx_cues_props

    _write_json(file_path, props)
    logger.info("Short %d props written: %s", short_index, file_path)
    return str(file_path)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _ensure_props_dir() -> Path:
    path = Path(settings.media_path).resolve() / "remotion_props"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_json(file_path: Path, data: dict) -> None:
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _assert_local_url(url: str, context: str) -> None:
    """Raise ValueError if url is a remote http(s) URL.

    Remotion must never receive a remote URL — all assets must be local
    cache/ paths (resolved via Remotion's staticFile / --public-dir).

    Args:
        url:     The media URL to check.
        context: Human-readable identifier for error messages (e.g. "section 3 clip 0").

    Raises:
        ValueError: If url starts with "http://" or "https://".
    """
    if url.startswith("http"):
        raise ValueError(
            f"Remotion builder invariant violated — remote URL in {context}: {url[:120]!r}. "
            "All media must be downloaded to local cache before building props."
        )


def _section_for_remotion(s: dict) -> dict:
    """Return only the keys Remotion needs from a section dict.

    Subtitles-only rendering (audit G-0/G-8): Remotion draws no text except
    the subtitle track, so no overlay/text-card key is emitted — the retired
    ``overlay_text`` fallback to ``script_text`` once made a failed beat
    display its entire narration as a giant card, which is exactly the class
    of defect this rule removes. Every section is an image beat; a legacy
    ``text_card`` visual_type or ``__text_card__`` sentinel from old rows is
    normalized to a plain image section (with no media, if none exists — the
    render blocker owns that failure).

    All media URLs are validated to be local paths (not http/https) before the
    props are written. This invariant is also enforced by _audit_props_for_remote_urls
    in video.py before the render starts.

    Raises:
        ValueError: If media_url is a remote http URL.
    """
    order       = s.get("section_order", 0)
    visual_type = s.get("visual_type", "b-roll")
    if visual_type == "text_card":
        visual_type = "b-roll"

    media_url = s.get("media_url", "")
    if media_url and media_url != "__text_card__":
        _assert_local_url(media_url, f"section {order} media_url")
    else:
        media_url = ""
    media_type = s.get("media_type", "image")
    clips = [{"url": media_url, "type": media_type}] if media_url else []

    return {
        "order":          order,
        "clips":          clips,
        "media_url":      media_url,
        "media_type":     media_type,
        "effect":         s.get("effect", "slow_zoom"),
        "color_grade":    s.get("color_grade", "desaturated"),
        "audio_start_ms": s.get("audio_start_ms", 0),
        "audio_end_ms":   s.get("audio_end_ms", 0),
        "visual_intent":      s.get("visual_intent", ""),
        "visual_type":        visual_type,
        "transition_to_next": s.get("transition_to_next", "cut"),
    }
