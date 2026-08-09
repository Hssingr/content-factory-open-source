"""Channel logo + derived watermark (CLAUDE.md §8.9).

A channel's logo is set once during Agent 1 setup (a new wizard step,
frontend-only wiring — see app/ui/src/components/tab1/LogoSection.jsx) and
is optional: a channel with no logo renders no watermark on its videos.

Two ways to set a logo:
  - Upload — the operator supplies image bytes directly; accepted
    immediately, no candidate/accept step (the operator already chose the
    exact file).
  - Generate — one fal.ai Schnell call (via the shared
    app.services.flux_client, CLAUDE.md §7.8/§11.5 — never a second fal.ai
    integration point) produces a candidate the operator reviews before
    accepting. Regenerating overwrites only the candidate file; an already
    -accepted logo is untouched until accept_candidate() is called again.

Watermark derivation (derive_watermark()) is a pure, deterministic,
no-network PIL transform — re-run any time the accepted logo changes.

The watermark itself can be further customized after a logo is set:
  - save_uploaded_watermark() replaces the derived watermark with an
    operator-supplied image directly (no re-derivation).
  - revert_watermark_to_derived() undoes that — re-derives from the
    currently-accepted logo.
  - set_watermark_opacity() persists the operator-chosen transparency
    (Channel.watermark_opacity, 0.0-1.0) used at render time.
"""

from __future__ import annotations

import io
import logging
import shutil
import uuid
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Channel
from app.services import flux_client

logger = logging.getLogger(__name__)

# ── Watermark derivation constants ──────────────────────────────────────────
# Pixels darker than this (0-255 grayscale) on a source image with no alpha
# channel are treated as the logo mark (recolored opaque white); lighter
# pixels are treated as background (made transparent). This is a documented
# heuristic, not a general figure/ground solver — same accepted trade-off as
# every other deterministic keyword/threshold heuristic in this codebase
# (CLAUDE.md §11.4's storyboard-validator checks, §11B's font-glyph probe):
# it assumes a dark mark on a light background, the overwhelmingly common
# case for an uploaded/generated logo. A light-on-dark logo would derive an
# inverted (background-colored) watermark — the wizard previews the derived
# result before the operator accepts it, so a bad derivation is caught by a
# human, not shipped silently.
_NO_ALPHA_LUMINANCE_THRESHOLD = 220
# Longer side of the derived watermark, aspect preserved. Never upscales —
# Image.thumbnail() only shrinks, so re-deriving from the same source is
# idempotent and a small source logo is left at its native resolution.
_WATERMARK_MAX_DIMENSION = 512

# ── Logo generation constants ───────────────────────────────────────────────
_LOGO_GENERATION_SIZE = 512  # square candidate image
_MAX_LOGO_UPLOAD_BYTES = 8 * 1024 * 1024  # 8MB


def _logo_dir(channel_id: uuid.UUID) -> Path:
    return Path(settings.media_path) / "channels" / str(channel_id) / "logo"


def _original_path(channel_id: uuid.UUID) -> Path:
    return _logo_dir(channel_id) / "original.png"


def _watermark_path(channel_id: uuid.UUID) -> Path:
    return _logo_dir(channel_id) / "watermark.png"


def _candidate_path(channel_id: uuid.UUID) -> Path:
    return _logo_dir(channel_id) / "candidate.png"


def _relative_logo_path(channel_id: uuid.UUID, filename: str) -> str:
    return f"channels/{channel_id}/logo/{filename}"


# ── Task 2: watermark derivation (pure, deterministic) ──────────────────────

def derive_watermark(source_path: Path, dest_path: Path) -> None:
    """Derive a white-on-transparent watermark PNG from a logo image.

    If the source has an alpha channel, every non-transparent pixel is
    recolored to pure white — the silhouette (alpha shape) is preserved
    exactly, only color is discarded. If the source has no alpha, a
    luminance threshold (_NO_ALPHA_LUMINANCE_THRESHOLD) separates the mark
    from its background.

    Output is always RGBA, normalized to at most _WATERMARK_MAX_DIMENSION
    on its longer side (aspect preserved, never upscaled). Pure function —
    no DB access, no network call, safe to call repeatedly on the same
    source (idempotent: identical input always produces identical output).

    Raises whatever PIL raises on an unreadable source — callers validate
    the source is a real, decodable image before calling this.
    """
    with Image.open(source_path) as source:
        source.load()
        has_alpha = source.mode in ("RGBA", "LA") or (
            source.mode == "P" and "transparency" in source.info
        )
        rgba = source.convert("RGBA")

        if has_alpha:
            _r, _g, _b, alpha = rgba.split()
        else:
            gray = rgba.convert("L")
            alpha = gray.point(lambda p: 255 if p < _NO_ALPHA_LUMINANCE_THRESHOLD else 0)

        white = Image.new("L", rgba.size, 255)
        watermark = Image.merge("RGBA", (white, white, white, alpha))

    watermark.thumbnail((_WATERMARK_MAX_DIMENSION, _WATERMARK_MAX_DIMENSION), Image.LANCZOS)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    watermark.save(dest_path, format="PNG")


# ── Task 3: logo generation (one-time, operator-triggered) ─────────────────

def _build_logo_prompt(channel: Channel) -> str:
    """Channel-agnostic, deterministic prompt template — Python-owned, not
    Claude-generated (no AI call decides the wording; only fal.ai renders
    the image)."""
    subject = channel.niche or channel.description or channel.name
    return (
        f'Flat minimal vector-style emblem logo mark representing "{subject}", '
        f'for a channel named "{channel.name}". '
        "Single bold subject, high contrast, plain solid background, "
        "no photography, no photorealism, no fine detail, no gradients, "
        "no readable text other than optionally the channel name in simple "
        "bold lettering. Clean geometric icon design, flat colors, centered "
        "composition."
    )


def generate_logo_candidate(channel: Channel) -> bool:
    """Generate one logo candidate via one fal.ai Schnell call and store it
    at the channel's candidate path — never touches an already-accepted
    logo (logo_path/logo_watermark_path are untouched; only the candidate
    file is written). Calling this again ("regenerate") simply overwrites
    the same candidate file.

    A fresh cache-key namespace is used on every call (uuid4) so a
    regenerate request always produces a genuinely new image rather than
    reusing the shared Flux cache's identical-prompt hit — the operator
    asked for a new candidate, not the same one back.

    Returns True on success (candidate file written), False on any
    generation/validation failure (logged, non-fatal — the operator can
    retry from the wizard).
    """
    prompt = _build_logo_prompt(channel)
    cache_key_extra = f"logo_candidate:{uuid.uuid4()}"

    raw_relative = flux_client.generate_beat_image(
        prompt, 0, f"channel_logo_{channel.id}",
        environment="other",
        cache_key_extra=cache_key_extra,
        model_key="schnell",
        width=_LOGO_GENERATION_SIZE, height=_LOGO_GENERATION_SIZE,
    )
    if not raw_relative:
        logger.error(
            "LOGO_CANDIDATE_FAILED channel_id=%s reason=fal_generation_failed",
            channel.id,
        )
        return False

    source = Path(settings.media_path) / raw_relative
    try:
        with Image.open(source) as probe:
            probe.verify()
        with Image.open(source) as image:
            normalized = image.convert("RGBA")
            dest = _candidate_path(channel.id)
            dest.parent.mkdir(parents=True, exist_ok=True)
            normalized.save(dest, format="PNG")
    except (UnidentifiedImageError, OSError) as exc:
        logger.error(
            "LOGO_CANDIDATE_FAILED channel_id=%s reason=unreadable_image "
            "exception_type=%s",
            channel.id, type(exc).__name__,
        )
        return False

    logger.info("LOGO_CANDIDATE_GENERATED channel_id=%s", channel.id)
    return True


def accept_candidate(channel: Channel, db: Session) -> Channel:
    """Promote the current candidate to the accepted logo, deriving its
    watermark. Raises FileNotFoundError if no candidate exists yet."""
    candidate = _candidate_path(channel.id)
    if not candidate.is_file():
        raise FileNotFoundError("No logo candidate to accept — generate one first")

    original = _original_path(channel.id)
    original.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(candidate, original)
    derive_watermark(original, _watermark_path(channel.id))

    channel.logo_path = _relative_logo_path(channel.id, "original.png")
    channel.logo_source = "generated"
    channel.logo_watermark_path = _relative_logo_path(channel.id, "watermark.png")
    db.commit()

    logger.info("LOGO_ACCEPTED channel_id=%s source=generated", channel.id)
    return channel


# ── Upload path ──────────────────────────────────────────────────────────────

def save_uploaded_logo(channel: Channel, raw_bytes: bytes, db: Session) -> Channel:
    """Validate and accept an operator-uploaded logo immediately (no
    candidate/accept step — the operator already picked the exact file).

    Raises ValueError on an empty file, an oversized file, or a file PIL
    cannot decode as an image — the router turns this into an HTTP 400.
    """
    if not raw_bytes:
        raise ValueError("Empty file")
    if len(raw_bytes) > _MAX_LOGO_UPLOAD_BYTES:
        raise ValueError(f"Logo file too large (max {_MAX_LOGO_UPLOAD_BYTES // (1024 * 1024)}MB)")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as image:
            normalized = image.convert("RGBA")
            original = _original_path(channel.id)
            original.parent.mkdir(parents=True, exist_ok=True)
            normalized.save(original, format="PNG")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Unsupported or corrupt image file") from exc

    derive_watermark(_original_path(channel.id), _watermark_path(channel.id))

    channel.logo_path = _relative_logo_path(channel.id, "original.png")
    channel.logo_source = "uploaded"
    channel.logo_watermark_path = _relative_logo_path(channel.id, "watermark.png")
    db.commit()

    logger.info("LOGO_UPLOADED channel_id=%s", channel.id)
    return channel


def save_uploaded_watermark(channel: Channel, raw_bytes: bytes, db: Session) -> Channel:
    """Replace the derived watermark with an operator-supplied image
    directly — the "he can change it by uploading a new one" path. Unlike
    the logo itself, this never re-derives anything: the uploaded bytes
    become ``logo_watermark_path`` verbatim (re-encoded to PNG, alpha
    preserved so a transparent upload stays transparent).

    Requires a logo to already be set (``channel.logo_path``) — a
    watermark with nothing to derive it from, and nothing shown alongside
    it in the wizard, has no channel context to belong to. Raises
    ValueError on that precondition, an empty/oversized file, or a file
    PIL cannot decode — the router turns each into an HTTP 400.
    """
    if not channel.logo_path:
        raise ValueError("Set a logo before customizing its watermark")
    if not raw_bytes:
        raise ValueError("Empty file")
    if len(raw_bytes) > _MAX_LOGO_UPLOAD_BYTES:
        raise ValueError(f"Watermark file too large (max {_MAX_LOGO_UPLOAD_BYTES // (1024 * 1024)}MB)")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as image:
            normalized = image.convert("RGBA")
            dest = _watermark_path(channel.id)
            dest.parent.mkdir(parents=True, exist_ok=True)
            normalized.save(dest, format="PNG")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Unsupported or corrupt image file") from exc

    channel.logo_watermark_path = _relative_logo_path(channel.id, "watermark.png")
    db.commit()

    logger.info("WATERMARK_UPLOADED channel_id=%s", channel.id)
    return channel


def revert_watermark_to_derived(channel: Channel, db: Session) -> Channel:
    """Undo a custom watermark upload — re-run derive_watermark() from the
    channel's currently-accepted logo. Raises FileNotFoundError if no logo
    is accepted yet (nothing to derive from)."""
    original = _original_path(channel.id)
    if not channel.logo_path or not original.is_file():
        raise FileNotFoundError("No accepted logo to derive a watermark from")

    derive_watermark(original, _watermark_path(channel.id))
    channel.logo_watermark_path = _relative_logo_path(channel.id, "watermark.png")
    db.commit()

    logger.info("WATERMARK_RESET_TO_DERIVED channel_id=%s", channel.id)
    return channel


def set_watermark_opacity(channel: Channel, opacity: float, db: Session) -> Channel:
    """Persist the operator-chosen watermark transparency (0.0-1.0, CLAUDE.md
    §8.9). Raises ValueError outside that range — the router turns it into
    an HTTP 400. Independent of whether a logo/watermark is set yet — it is
    a channel-level preference, applied the moment a watermark exists."""
    if not (0.0 <= opacity <= 1.0):
        raise ValueError("opacity must be between 0.0 and 1.0")

    channel.watermark_opacity = opacity
    db.commit()

    logger.info("WATERMARK_OPACITY_SET channel_id=%s opacity=%.2f", channel.id, opacity)
    return channel


def clear_logo(channel: Channel, db: Session) -> Channel:
    """Remove the channel's logo (skip/undo) — a logo is optional."""
    for path in (_original_path(channel.id), _watermark_path(channel.id), _candidate_path(channel.id)):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("LOGO_FILE_DELETE_FAILED channel_id=%s path=%s", channel.id, path)

    channel.logo_path = None
    channel.logo_source = None
    channel.logo_watermark_path = None
    db.commit()

    logger.info("LOGO_CLEARED channel_id=%s", channel.id)
    return channel


# ── Serving ──────────────────────────────────────────────────────────────────

_LOGO_VARIANT_PATHS = {
    "original": _original_path,
    "watermark": _watermark_path,
    "candidate": _candidate_path,
}


def read_logo_file(channel_id: uuid.UUID, variant: str) -> Path | None:
    """Return the on-disk path for a logo variant ("original" | "watermark"
    | "candidate"), or None if unset/missing/unknown variant."""
    resolver = _LOGO_VARIANT_PATHS.get(variant)
    if resolver is None:
        return None
    path = resolver(channel_id)
    return path if path.is_file() else None
