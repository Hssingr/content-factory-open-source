"""Shared ElevenLabs audio-design client — the single provider-integration
point (once wired) for non-speech audio generation: sound effects, ambience
beds, and music (CLAUDE.md §6A: audio-design planning/generation is Agent 4
scope; this module is a shared, agent-agnostic service underneath it,
mirroring `app.services.flux_client`'s precedent exactly).

Phase 1 of `code_report/elevenlabs_audio_design_roadmap.md` shipped the
capability table and pure, no-network payload/cache-key builders. Phase 2
added the real Sound Effects call — `_call_sound_effect()` (single-attempt,
low-level) and `generate_sound_effect()` (the public, retried wrapper).
**Phase 3 adds the on-disk cache** — `generate_sound_effect_cached()`,
which wraps `generate_sound_effect()` with a cache-hit/miss check against
`{media_path}/cache/audio_design/{content_id}/{asset_type}/{prompt_hash}.mp3`
(mirrors `app.services.flux_client`'s `{media_path}/cache/{content_id}/{prompt_hash}.jpg`
convention exactly — see CLAUDE.md §13). Still nothing beyond this module:
Phase 7 adds prompt-mode Music generation and caching. Agent 4 is the sole
pipeline caller; see CLAUDE.md §6A and §7.9 for the ownership boundary.

Two real ElevenLabs API surfaces exist (confirmed directly against the
installed `elevenlabs==2.51.0` SDK at roadmap research time — re-verify
against whatever SDK version is actually installed before relying on this
in production, since this environment cannot make live/SDK-introspection
calls itself, CLAUDE.md §19.1):

  - Sound Effects — `client.text_to_sound_effects.convert(text,
    duration_seconds, loop, prompt_influence, model_id, output_format)`,
    confirmed (per the same research) to return an iterator of raw audio
    byte chunks, mirroring `tts.py`'s `client.text_to_speech.convert()`
    convention exactly — `generate_sound_effect()` below joins them the
    same way `tts.py` does (`b"".join(...)`). Ambience reuses this exact
    same API with `loop=True` — ElevenLabs has no separate ambience
    endpoint. `AudioCapability` therefore has only two values (`"sfx"`,
    `"music"`); `AudioAssetType` has three (`"sfx"`, `"ambience"`,
    `"music"`) since ambience is a distinct *asset kind* for caller-facing
    purposes (config flags, cache paths, `VideoSection`/`AudioFile`
    metadata) even though it is not a distinct *capability*. Phase 2 only
    implements the SFX/ambience call — Phase 6 (Ambience support) is the
    real caller that passes `loop=True`; no separate low-level function
    exists for ambience, by design.
  - Music — `client.music.compose()` (simple `prompt` + `music_length_ms`,
    best-effort duration) / `client.music.compose_detailed()` (precise
    `composition_plan` with per-section `duration_ms` +
    `respect_sections_durations=True`). The installed 2.51.0 type surface
    names `music_v1`; prompt mode deliberately omits `model_id` so the
    provider chooses its supported default. Only the simple-mode payload
    builder and prompt-mode call exist here. The composition-plan path is
    deliberately not wired until real output shows simple mode is insufficient
    (ship deterministic-first; see the roadmap's Overengineering flags).

Every asset `generate_sound_effect()` returns is immediately
ffprobe-measured via the existing
`app.agents.agent3_audio.services.storage.measure_audio_duration_ms()` — a
requested duration is always a target, never trusted, matching this
codebase's established "always ffprobe" posture for every other audio
asset type. This module deliberately imports that one pure, generic,
side-effect-free function directly from Agent 3's package rather than
duplicating it or extracting it to a shared location first: Phase 2's own
scope is additive-only (no existing file outside this module is touched),
`tts.py` itself already reaches into `agent3_audio.services.storage` the
same way for the identical reason (`_measure_mp3_bytes_duration_ms()`), and
this module has no real second caller yet to justify an extraction (CLAUDE.md
§7.5-§7.8's own extraction precedent triggers "the moment a second agent
genuinely needs it" — that moment is Agent 4 actually wiring this client in,
not before). Revisit if a future phase finds this import awkward.

The bounded transport retry (`_call_with_transport_retry()`,
`is_permanent_provider_error()`) is a **local, independent duplicate** of
`tts.py`'s `_call_tts_with_transport_retry()`/`is_permanent_tts_provider_error()`
— not an import, not a shared extraction. This was a deliberate judgment
call the roadmap itself flagged as one ("may add a small shared retry
helper if it's worth extracting from tts.py rather than duplicating — do
not over-extract prematurely"): Phase 2's scope is additive-only, and
`tts.py` is a large, already-complex, high-stakes file (CLAUDE.md §10.3/
§10.4) not worth touching for a same-shape-different-module helper this
early. Revisit if a third ElevenLabs call site ever needs the identical
logic.
"""

import hashlib
import logging
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Literal

from elevenlabs.core import ApiError as ElevenLabsApiError

from app.agents.agent3_audio.services.storage import measure_audio_duration_ms
from app.config import settings
from app.services.elevenlabs_client import get_client

logger = logging.getLogger(__name__)

_AUDIO_DESIGN_LOUDNESS_TARGETS = {"sfx": -18.0, "ambience": -15.0, "music": -15.0}
_AUDIO_DESIGN_TRUE_PEAK_DBTP = -2.0
# Loudness-range (dynamic range) target for the loudnorm pass. Ambience and
# music are sustained background BEDS meant to sit steadily under narration,
# not a full mix — 11 LU (a full-mix/broadcast-style target) let a generated
# bed's own internal amplitude swings survive normalization untouched.
# Reviewing real output (2026-08-10) found the Remotion ducking envelope
# itself already correct (the phrase-merge gap comfortably exceeds every
# real post-compression narration pause, so the duck holds flat through a
# whole take) — the residual "gain jumping" was the bed's own uncontrolled
# dynamics, most audible on ambience because it loops a single ~30s
# generation, so whatever swell that one clip has repeats every cycle.
# SFX keeps the looser target: it is a short one-shot accent, not a
# sustained bed, so a wide LRA target has no comparable audible effect.
_AUDIO_DESIGN_LRA_LU = 11.0
_AUDIO_DESIGN_BED_LRA_LU = 4.0
# Live-canary follow-up (content 8087411a, 2026-08-11): loudnorm's LRA
# parameter constrains the file's overall integrated loudness *range*, not
# moment-to-moment peak swings within it — direct ffmpeg peak analysis of a
# real generated music/ambience track found 7-12dB transient swings still
# surviving LRA=4 normalization untouched, which is what a listener actually
# perceives as "the background keeps jumping in volume." A gentle
# compressor pass ahead of loudnorm tames those individual transients before
# the final integrated-loudness match runs, without affecting SFX (a short
# one-shot accent has no comparable sustained-bed dynamics problem).
_AUDIO_DESIGN_COMPRESSOR_THRESHOLD_DB = -20.0
_AUDIO_DESIGN_COMPRESSOR_RATIO = 3.0
_AUDIO_DESIGN_COMPRESSOR_ATTACK_MS = 15.0
_AUDIO_DESIGN_COMPRESSOR_RELEASE_MS = 200.0
# Bump whenever normalization policy changes so pre-policy cache assets can
# never bypass the current perceptual target/peak protection.
_LOUDNESS_CACHE_VERSION = "loudnorm-v3-bed-compressor"

# ── Capability table ──────────────────────────────────────────────────────
# The two real ElevenLabs API surfaces and their documented param
# constraints. Ambience is not a third entry here — see the module
# docstring above — it reuses the "sfx" entry with loop=True.
AudioCapability = Literal["sfx", "music"]

# The caller-facing asset kind — one more value than AudioCapability
# (ambience) because it matters for config flags, cache paths, and
# persisted metadata even though it shares "sfx"'s API constraints.
AudioAssetType = Literal["sfx", "ambience", "music"]

_DEFAULT_OUTPUT_FORMAT = "mp3_44100_128"  # matches tts.py's _ELEVENLABS_OUTPUT_FORMAT

CAPABILITIES: dict[AudioCapability, dict] = {
    "sfx": {
        "sdk_method": "text_to_sound_effects.convert",
        "model_id": "eleven_text_to_sound_v2",
        "min_duration_sec": 0.5,
        "max_duration_sec": 30.0,
        # loop=True guarantees a *seamlessly tileable* clip within the same
        # 0.5-30s cap — it does not extend generation length. Real looping
        # across a longer section is a render-layer concern (Remotion
        # native <Audio loop>, decided — roadmap §6 Decision 9), not
        # something this client synthesizes by requesting more audio.
        "supports_loop": True,
        "default_prompt_influence": 0.3,
        "default_output_format": _DEFAULT_OUTPUT_FORMAT,
    },
    "music": {
        "sdk_method": "music.compose",
        "detailed_sdk_method": "music.compose_detailed",
        "sdk_declared_model_id": "music_v1",
        # respect_sections_durations (composition_plan / compose_detailed)
        # is not used by the v1 runtime path.
        "precise_duration_model_id": "music_v1",
        "min_length_ms": 3_000,
        "max_length_ms": 600_000,
        "section_min_ms": 3_000,
        "section_max_ms": 120_000,
        "default_output_format": _DEFAULT_OUTPUT_FORMAT,
    },
}


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def build_sound_effect_payload(
    text: str,
    *,
    duration_seconds: float | None = None,
    loop: bool = False,
    prompt_influence: float | None = None,
    output_format: str = _DEFAULT_OUTPUT_FORMAT,
) -> dict:
    """Build an ElevenLabs Sound Effects request payload.

    Pure function: no network call, no SDK import. ``duration_seconds`` is
    silently clamped into the documented 0.5-30s range rather than sent
    as-is and left for the API to reject — mirrors
    `app.services.flux_client.build_fal_payload()`'s "never send a
    provider-illegal value" convention. Omitting ``duration_seconds``
    requests the provider's own auto-duration behavior. ``model_id`` is
    always ``CAPABILITIES["sfx"]["model_id"]`` — not yet a caller-configurable
    knob, since only one Sound Effects model is documented.
    """
    caps = CAPABILITIES["sfx"]
    payload: dict = {
        "text": text,
        "loop": bool(loop),
        "prompt_influence": (
            prompt_influence if prompt_influence is not None else caps["default_prompt_influence"]
        ),
        "model_id": caps["model_id"],
        "output_format": output_format,
    }
    if duration_seconds is not None:
        payload["duration_seconds"] = _clamp(
            duration_seconds, caps["min_duration_sec"], caps["max_duration_sec"],
        )
    return payload


def build_ambience_payload(
    text: str,
    *,
    duration_seconds: float | None = None,
    prompt_influence: float | None = None,
    output_format: str = _DEFAULT_OUTPUT_FORMAT,
) -> dict:
    """Build an ambience request payload — the Sound Effects API with
    ``loop=True`` forced on. No separate ambience endpoint exists (see the
    module docstring)."""
    return build_sound_effect_payload(
        text,
        duration_seconds=duration_seconds,
        loop=True,
        prompt_influence=prompt_influence,
        output_format=output_format,
    )


def build_music_payload(
    prompt: str,
    *,
    music_length_ms: int | None = None,
    force_instrumental: bool = False,
    output_format: str = _DEFAULT_OUTPUT_FORMAT,
) -> dict:
    """Build an ElevenLabs Music (simple/prompt-only mode) request payload.

    Pure function: no network call, no SDK import. ``music_length_ms`` is a
    best-effort target per the provider's own documented behavior (§5 of
    the roadmap) — clamped into the documented 3,000-600,000ms range, never
    trusted as the real output length (the real length is always
    ffprobe-measured once a live call exists, Phase 2). Precise
    per-section duration control (`composition_plan` /
    `respect_sections_durations`) is not implemented — see the module
    docstring.
    """
    caps = CAPABILITIES["music"]
    payload: dict = {
        "prompt": prompt,
        "force_instrumental": bool(force_instrumental),
        "output_format": output_format,
    }
    if music_length_ms is not None:
        payload["music_length_ms"] = int(
            _clamp(music_length_ms, caps["min_length_ms"], caps["max_length_ms"]),
        )
    return payload


def build_cache_key_material(
    asset_type: AudioAssetType,
    prompt: str,
    *,
    duration_ms: int | None = None,
    loop: bool = False,
    cache_key_extra: str = "",
) -> str:
    """Build the hash input for the local audio-design cache filename.

    Mirrors `app.services.flux_client.build_cache_key_material()`'s shape:
    a pure string builder, never a hash itself — hashing and the actual
    cache directory/file lookup live in `generate_sound_effect_cached()`
    (Phase 3). ``duration_ms`` here means the *requested* target duration
    (in ms, converted from ``duration_seconds`` by the caller) — never the
    post-generation measured value, since the cache key must be computable
    *before* any request is made. Incorporates ``asset_type``,
    ``duration_ms``, and ``loop`` so a looped ambience request and a
    non-looped SFX request for the identical prompt text can never collide
    on one cache entry — the exact requirement Phase 3 of the roadmap
    calls out.
    """
    parts = [f"type={asset_type}"]
    if duration_ms is not None:
        parts.append(f"duration_ms={duration_ms}")
    if loop:
        parts.append("loop=1")
    if cache_key_extra:
        parts.append(cache_key_extra)
    return "\n".join(parts) + "\n" + prompt


# ── Transport retry (Phase 2) ────────────────────────────────────────────
# A local, independent duplicate of tts.py's
# _call_tts_with_transport_retry()/is_permanent_tts_provider_error() — see
# the module docstring for why this is a duplicate, not a shared import.

_TRANSPORT_ATTEMPTS = 3
_TRANSPORT_BACKOFF_SEC = (2.0, 5.0)

# Account-level ElevenLabs error codes that cannot succeed on retry — the
# request itself is fine, the account isn't. Same set tts.py uses; kept
# duplicated for the same reason the retry wrapper itself is duplicated.
_PERMANENT_ELEVENLABS_ERROR_CODES = {
    "quota_exceeded",
    "invalid_api_key",
    "authentication_failed",
}


def is_permanent_provider_error(exc: Exception) -> bool:
    """True for a provider error that is account/credential-level, not
    transport-level — e.g. an ElevenLabs quota exhaustion or an invalid API
    key. Retrying one of these is guaranteed to reproduce the identical
    failure every time; only fixing the account can change the outcome.
    Mirrors `tts.py`'s `is_permanent_tts_provider_error()` exactly.
    """
    if isinstance(exc, ElevenLabsApiError):
        body = exc.body
        code = None
        if isinstance(body, dict):
            detail = body.get("detail")
            if isinstance(detail, dict):
                code = detail.get("code")
            elif isinstance(detail, str):
                code = detail
        if code in _PERMANENT_ELEVENLABS_ERROR_CODES:
            return True
        # A bare 401 with no recognized body still means the request was
        # rejected on credentials/account grounds, not a network hiccup.
        if exc.status_code == 401:
            return True
    return False


def _call_with_transport_retry(request_fn, *, unit_label: str):
    """Bounded transport retry around ONE audio-design request.

    Same shape as `tts.py`'s `_call_tts_with_transport_retry()`: transport
    failures (timeouts, connection resets, transient 5xx) get up to
    `_TRANSPORT_ATTEMPTS` total attempts with a short backoff. `TypeError`
    propagates immediately (an SDK request-shape mismatch — retrying an
    identical malformed call can never succeed), as does a permanent
    provider error (`is_permanent_provider_error()` — not a transport
    failure, no amount of retrying fixes an exhausted account).
    """
    last_exc: Exception | None = None
    for attempt in range(1, _TRANSPORT_ATTEMPTS + 1):
        try:
            return request_fn()
        except TypeError:
            raise
        except Exception as exc:
            if is_permanent_provider_error(exc):
                logger.error(
                    "AUDIO_DESIGN_PERMANENT_PROVIDER_ERROR unit=%s error=%s "
                    "— not retrying (account/credential issue, not transport)",
                    unit_label, exc,
                )
                raise
            last_exc = exc
            if attempt == _TRANSPORT_ATTEMPTS:
                raise
            wait = _TRANSPORT_BACKOFF_SEC[
                min(attempt - 1, len(_TRANSPORT_BACKOFF_SEC) - 1)
            ]
            logger.warning(
                "AUDIO_DESIGN_TRANSPORT_RETRY unit=%s attempt=%d/%d error=%s "
                "— retrying in %.0fs",
                unit_label, attempt, _TRANSPORT_ATTEMPTS, exc, wait,
            )
            time.sleep(wait)
    raise last_exc  # pragma: no cover — unreachable


def _measure_bytes_duration_ms(mp3_bytes: bytes) -> int:
    """ffprobe-measure in-memory MP3 bytes.

    Writes to a temp file and reuses
    `agent3_audio.services.storage.measure_audio_duration_ms()` — the
    single duration-measurement point (CLAUDE.md §10.3) — rather than a
    second ffprobe-invocation implementation. Mirrors `tts.py`'s
    `_measure_mp3_bytes_duration_ms()` exactly.
    """
    if not mp3_bytes:
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "measure.mp3"
        path.write_bytes(mp3_bytes)
        return measure_audio_duration_ms(path)


def _build_audio_design_filter_chain(asset_type: AudioAssetType) -> str:
    """Build the ffmpeg -af filter chain for one asset type: an optional
    compressor pass (beds only) ahead of the final loudnorm match. Pure
    string construction, no I/O — split out so tests can assert the exact
    chain without running ffmpeg.
    """
    target = _AUDIO_DESIGN_LOUDNESS_TARGETS[asset_type]
    lra = _AUDIO_DESIGN_BED_LRA_LU if asset_type in ("ambience", "music") else _AUDIO_DESIGN_LRA_LU
    filters: list[str] = []
    if asset_type in ("ambience", "music"):
        threshold_linear = 10 ** (_AUDIO_DESIGN_COMPRESSOR_THRESHOLD_DB / 20.0)
        filters.append(
            "acompressor="
            f"threshold={threshold_linear:.6f}:"
            f"ratio={_AUDIO_DESIGN_COMPRESSOR_RATIO}:"
            f"attack={_AUDIO_DESIGN_COMPRESSOR_ATTACK_MS}:"
            f"release={_AUDIO_DESIGN_COMPRESSOR_RELEASE_MS}:"
            "makeup=1"
        )
    filters.append(f"loudnorm=I={target}:TP={_AUDIO_DESIGN_TRUE_PEAK_DBTP}:LRA={lra}")
    return ",".join(filters)


def _normalize_audio_design_loudness(mp3_bytes: bytes, asset_type: AudioAssetType) -> bytes:
    """Normalize beds to -15 LUFS and foreground SFX to -18 LUFS.

    Beds match narration only in silent gaps; Remotion's -10 dB speech duck
    places them near -25 LUFS whenever narration is active. Ambience/music
    beds additionally get a gentle compressor pass ahead of the loudnorm
    match (see the module-level comment above
    `_AUDIO_DESIGN_COMPRESSOR_THRESHOLD_DB`) — SFX is a short one-shot
    accent and gets loudnorm only, unchanged.
    """
    if not mp3_bytes:
        return mp3_bytes
    target = _AUDIO_DESIGN_LOUDNESS_TARGETS[asset_type]
    audio_filter = _build_audio_design_filter_chain(asset_type)
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "in.mp3"
        out_path = Path(tmp) / "out.mp3"
        in_path.write_bytes(mp3_bytes)
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(in_path),
                "-af", audio_filter,
                "-c:a", "libmp3lame", "-b:a", "192k", str(out_path),
            ],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg audio-design loudnorm failed (rc={proc.returncode}): "
                f"{proc.stderr[-300:].decode(errors='replace')}"
            )
        normalized = out_path.read_bytes()
    logger.info(
        "AUDIO_DESIGN_LOUDNESS_NORMALIZED asset_type=%s target_i=%.1fLUFS target_tp=%.1fdBTP "
        "compressed=%s input_bytes=%d output_bytes=%d",
        asset_type, target, _AUDIO_DESIGN_TRUE_PEAK_DBTP,
        asset_type in ("ambience", "music"), len(mp3_bytes), len(normalized),
    )
    return normalized


# ── Sound Effects (Phase 2) ──────────────────────────────────────────────

def _call_sound_effect(
    text: str,
    *,
    duration_seconds: float | None = None,
    loop: bool = False,
    prompt_influence: float | None = None,
    output_format: str = _DEFAULT_OUTPUT_FORMAT,
) -> bytes:
    """Single-attempt, low-level ElevenLabs Sound Effects call. Raises on
    any failure — callers use `generate_sound_effect()` for the retried
    public wrapper. No caching (Phase 3), no duration measurement (done by
    the caller once bytes are in hand).
    """
    payload = build_sound_effect_payload(
        text,
        duration_seconds=duration_seconds,
        loop=loop,
        prompt_influence=prompt_influence,
        output_format=output_format,
    )
    client = get_client()
    chunks = client.text_to_sound_effects.convert(**payload)
    return b"".join(chunks)


def generate_sound_effect(
    text: str,
    *,
    duration_seconds: float | None = None,
    loop: bool = False,
    prompt_influence: float | None = None,
    output_format: str = _DEFAULT_OUTPUT_FORMAT,
    unit_label: str = "sfx",
    asset_type: Literal["sfx", "ambience"] = "sfx",
) -> tuple[bytes, int]:
    """Public wrapper: bounded transport retry around `_call_sound_effect()`,
    then an independent ffprobe measurement of the real result.

    Also the function Phase 6 (Ambience support) will call with
    ``loop=True`` — there is no separate ambience call function, since
    ElevenLabs has no separate ambience endpoint (see the module
    docstring).

    Returns:
        ``(mp3_bytes, measured_duration_ms)`` — ``measured_duration_ms`` is
        always the real, independently-measured length, never the
        requested ``duration_seconds`` — a request is a target, never a
        guarantee (CLAUDE.md §10.3's "always ffprobe" posture, §5 of the
        roadmap: "no stated tolerance/drift figure for either SFX or
        Music").

    Raises:
        RuntimeError: If ``ELEVENLABS_API_KEY`` is not configured
            (propagated from `elevenlabs_client.get_client()`).
        Exception: The last transport error, if every retry attempt fails,
            or immediately for a permanent provider error or a
            request-shape ``TypeError``.

    No caching — every call is a real request. Use
    `generate_sound_effect_cached()` for the cache-aware, on-disk-asset
    entrypoint (Phase 3); this function remains the stable, uncached
    building block it wraps.
    """
    audio_bytes = _call_with_transport_retry(
        lambda: _call_sound_effect(
            text,
            duration_seconds=duration_seconds,
            loop=loop,
            prompt_influence=prompt_influence,
            output_format=output_format,
        ),
        unit_label=unit_label,
    )
    audio_bytes = _normalize_audio_design_loudness(audio_bytes, asset_type)
    duration_ms = _measure_bytes_duration_ms(audio_bytes)
    logger.info(
        "AUDIO_DESIGN_SFX_GENERATED unit=%s loop=%s requested_duration_sec=%s "
        "measured_duration_ms=%d bytes=%d",
        unit_label, loop, duration_seconds, duration_ms, len(audio_bytes),
    )
    return audio_bytes, duration_ms


# ── Music (Phase 7) ─────────────────────────────────────────────────────

def _call_music_compose(
    prompt: str,
    *,
    music_length_ms: int | None = None,
    force_instrumental: bool = True,
    output_format: str = _DEFAULT_OUTPUT_FORMAT,
) -> bytes:
    """Single-attempt prompt-mode Music call; returns joined MP3 bytes.

    The installed SDK's model type currently names only ``music_v1`` while
    the provider default may evolve. Deliberately omit ``model_id`` and let
    ElevenLabs select its supported default instead of pinning an outdated
    assumption from the roadmap research.
    """
    payload = build_music_payload(
        prompt,
        music_length_ms=music_length_ms,
        force_instrumental=force_instrumental,
        output_format=output_format,
    )
    return b"".join(get_client().music.compose(**payload))


def _call_music_compose_detailed(**kwargs) -> bytes:
    """Single-attempt access to the SDK's multipart detailed Music surface.

    Kept as a low-level capability for future composition-plan work. Phase 7
    intentionally does not use this response in the pipeline because the SDK
    returns multipart metadata+audio rather than a plain MP3 stream.
    """
    return b"".join(get_client().music.compose_detailed(**kwargs))


def generate_music(
    prompt: str,
    *,
    music_length_ms: int | None = None,
    force_instrumental: bool = True,
    output_format: str = _DEFAULT_OUTPUT_FORMAT,
) -> tuple[bytes, int]:
    """Retry prompt-mode composition and ffprobe-measure its real duration."""
    audio_bytes = _call_with_transport_retry(
        lambda: _call_music_compose(
            prompt,
            music_length_ms=music_length_ms,
            force_instrumental=force_instrumental,
            output_format=output_format,
        ),
        unit_label="music",
    )
    audio_bytes = _normalize_audio_design_loudness(audio_bytes, "music")
    measured_ms = _measure_bytes_duration_ms(audio_bytes)
    logger.info(
        "AUDIO_DESIGN_MUSIC_GENERATED requested_duration_ms=%s measured_duration_ms=%d bytes=%d",
        music_length_ms, measured_ms, len(audio_bytes),
    )
    return audio_bytes, measured_ms


def generate_music_cached(
    prompt: str,
    content_id: str,
    *,
    music_length_ms: int | None = None,
    force_instrumental: bool = True,
    output_format: str = _DEFAULT_OUTPUT_FORMAT,
) -> tuple[str, int]:
    """Generate/reuse a per-content score in the shared audio-design cache."""
    payload = build_music_payload(
        prompt, music_length_ms=music_length_ms,
        force_instrumental=force_instrumental, output_format=output_format,
    )
    target_ms = payload.get("music_length_ms")
    material = build_cache_key_material(
        "music", prompt, duration_ms=target_ms,
        cache_key_extra=f"{_LOUDNESS_CACHE_VERSION};instrumental={int(force_instrumental)};format={output_format}",
    )
    prompt_hash = hashlib.sha256(material.encode()).hexdigest()[:24]
    media_root = Path(settings.media_path)
    cache_dir = media_root / "cache" / "audio_design" / content_id / "music"
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / f"{prompt_hash}.mp3"
    if local_path.exists():
        measured_ms = measure_audio_duration_ms(local_path)
        logger.info("AUDIO_DESIGN_CACHE_HIT unit=music asset_type=music path=%s duration_ms=%d", local_path, measured_ms)
        return str(local_path.relative_to(media_root)), measured_ms
    audio_bytes, measured_ms = generate_music(
        prompt, music_length_ms=target_ms,
        force_instrumental=force_instrumental, output_format=output_format,
    )
    local_path.write_bytes(audio_bytes)
    relative = str(local_path.relative_to(media_root))
    logger.info("AUDIO_DESIGN_CACHE_MISS_WRITTEN unit=music asset_type=music path=%s duration_ms=%d", relative, measured_ms)
    return relative, measured_ms


# ── On-disk cache (Phase 3) ───────────────────────────────────────────────
# {media_path}/cache/audio_design/{content_id}/{asset_type}/{prompt_hash}.mp3
# — mirrors app.services.flux_client's {media_path}/cache/{content_id}/{prompt_hash}.jpg
# convention exactly (CLAUDE.md §13). Distinct from {media_path}/music/,
# which is reserved for Phase 15.2's operator-curated, license-tracked
# static library (CLAUDE.md §11A.7) — generated assets never write there.

def generate_sound_effect_cached(
    text: str,
    content_id: str,
    *,
    asset_type: Literal["sfx", "ambience"] = "sfx",
    duration_seconds: float | None = None,
    prompt_influence: float | None = None,
    output_format: str = _DEFAULT_OUTPUT_FORMAT,
    cache_key_extra: str = "",
    unit_label: str = "sfx",
) -> tuple[str, int]:
    """Cache-aware wrapper around `generate_sound_effect()` — the real,
    on-disk-asset entrypoint a future Agent 4 planner will call.

    ``loop`` is not a caller-facing parameter here: it is derived
    deterministically from ``asset_type`` (``"ambience"`` -> ``loop=True``,
    ``"sfx"`` -> ``loop=False``) so a caller can never pass a mismatched
    combination — a mismatch a plain ``loop`` bool would allow. ``"music"``
    is deliberately not a valid ``asset_type`` for this function: Music uses
    its distinct ``generate_music_cached()`` wrapper below.

    Cache key is built from the *requested* target duration
    (``duration_seconds`` converted to ms), never the post-generation
    measured value — the key must be computable before any request is
    made, which is the whole point of checking it first.

    Args:
        text: The prompt.
        content_id: Owning content UUID (string) — scopes the cache
            directory, mirroring `flux_client`'s per-content cache
            directories.
        asset_type: ``"sfx"`` or ``"ambience"`` — both a cache-path segment
            and (via the loop derivation above) the real request shape.
        cache_key_extra: Optional extra namespace, e.g. to disambiguate two
            cues with identical prompt text within the same content —
            forwarded to `build_cache_key_material()`.
        unit_label: Forwarded to `generate_sound_effect()` for retry/error
            log lines.

    Returns:
        ``(local_path_relative_to_media_path, duration_ms)`` — mirrors
        `flux_client`'s relative-path return convention (Golden Rule 8:
        Remotion props take local paths only). On a cache hit,
        ``duration_ms`` is freshly re-measured from the cached file via
        ffprobe — never a stored/stale value from generation time (CLAUDE.md
        §10.3's "always ffprobe" rule) — and zero ElevenLabs calls are made.
        On a cache miss, generates via `generate_sound_effect()` (with its
        own bounded transport retry), writes the result to the cache path,
        and returns the fresh ``(path, duration_ms)``.

    Raises:
        Same as `generate_sound_effect()` on a cache miss — this function
        adds no new failure mode of its own beyond normal filesystem
        errors (e.g. a read-only media_path).
    """
    loop = asset_type == "ambience"
    duration_ms_for_key = (
        int(duration_seconds * 1000) if duration_seconds is not None else None
    )
    cache_material = build_cache_key_material(
        asset_type, text,
        duration_ms=duration_ms_for_key, loop=loop,
        cache_key_extra=f"{_LOUDNESS_CACHE_VERSION};{cache_key_extra}",
    )
    prompt_hash = hashlib.sha256(cache_material.encode()).hexdigest()[:24]

    media_path_root = Path(settings.media_path)
    cache_dir = media_path_root / "cache" / "audio_design" / content_id / asset_type
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / f"{prompt_hash}.mp3"

    if local_path.exists():
        duration_ms = measure_audio_duration_ms(local_path)
        logger.info(
            "AUDIO_DESIGN_CACHE_HIT unit=%s asset_type=%s path=%s duration_ms=%d",
            unit_label, asset_type, local_path, duration_ms,
        )
        return str(local_path.relative_to(media_path_root)), duration_ms

    audio_bytes, duration_ms = generate_sound_effect(
        text,
        duration_seconds=duration_seconds,
        loop=loop,
        prompt_influence=prompt_influence,
        output_format=output_format,
        unit_label=unit_label,
        asset_type=asset_type,
    )
    local_path.write_bytes(audio_bytes)
    local_path_str = str(local_path.relative_to(media_path_root))
    logger.info(
        "AUDIO_DESIGN_CACHE_MISS_WRITTEN unit=%s asset_type=%s path=%s duration_ms=%d",
        unit_label, asset_type, local_path_str, duration_ms,
    )
    return local_path_str, duration_ms
