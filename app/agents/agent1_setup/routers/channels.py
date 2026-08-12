import json
import logging
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.channel import (
    ChannelCreate, ChannelUpdate, ChannelResponse,
    ChannelConfigUpsert,
    LanguageEntry, VoiceEntry, SourceEntry, PublishTimingEntry,
    CredentialSave, VerifyCredential, WatermarkOpacityUpdate,
)
from app.services.auth import get_current_user_id
from app.services import crypto, platform_verifier
from app.agents.agent1_setup.services import channel_logo, channels as channels_service
from app.agents.agent1_setup.services.activation_readiness import check_activation_readiness

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/agent1/channels", tags=["agent1-channels"])


def _or_404(result, channel_id: uuid.UUID):
    if result is None:
        raise HTTPException(status_code=404, detail=f"Channel {channel_id} not found")
    return result


@router.post("", response_model=ChannelResponse, status_code=201)
def create_channel(
    body: ChannelCreate,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    return channels_service.create(db, user_id, body)


@router.get("", response_model=list[ChannelResponse])
def list_channels(
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    return channels_service.get_all_for_user(db, user_id)


@router.get("/{channel_id}", response_model=ChannelResponse)
def get_channel(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    return _or_404(channels_service.get_by_id(db, channel_id), channel_id)


@router.put("/{channel_id}", response_model=ChannelResponse)
def update_channel(
    channel_id: uuid.UUID,
    body: ChannelUpdate,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    return _or_404(channels_service.update(db, channel_id, body), channel_id)


@router.put("/{channel_id}/config", response_model=ChannelResponse)
def upsert_config(
    channel_id: uuid.UUID,
    body: ChannelConfigUpsert,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    return _or_404(channels_service.upsert_config(db, channel_id, body), channel_id)


@router.put("/{channel_id}/languages", response_model=ChannelResponse)
def replace_languages(
    channel_id: uuid.UUID,
    body: list[LanguageEntry],
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    return _or_404(channels_service.replace_languages(db, channel_id, body), channel_id)


@router.put("/{channel_id}/voices", response_model=ChannelResponse)
def replace_voices(
    channel_id: uuid.UUID,
    body: list[VoiceEntry],
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    return _or_404(channels_service.replace_voices(db, channel_id, body), channel_id)


@router.put("/{channel_id}/sources", response_model=ChannelResponse)
def replace_sources(
    channel_id: uuid.UUID,
    body: list[SourceEntry],
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    return _or_404(channels_service.replace_sources(db, channel_id, body), channel_id)


@router.put("/{channel_id}/timings", response_model=ChannelResponse)
def upsert_timings(
    channel_id: uuid.UUID,
    body: list[PublishTimingEntry],
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    return _or_404(channels_service.upsert_timings(db, channel_id, body), channel_id)


@router.post("/{channel_id}/credentials", response_model=ChannelResponse, status_code=201)
def save_credentials(
    channel_id: uuid.UUID,
    body: CredentialSave,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    # Verify on the raw (not yet encrypted) credentials before storing anything.
    # platform_verifier is fully stubbed today (always returns True) — this enforces
    # the correct verify-before-store pattern so real verification works correctly
    # when platform verifiers are implemented in a future phase (CLAUDE.md §8.3).
    if not platform_verifier.verify(body.platform, body.credentials):
        raise HTTPException(status_code=400, detail="Credential verification failed")
    encrypted = crypto.encrypt(json.dumps(body.credentials))
    return _or_404(
        channels_service.save_credential(db, channel_id, body, encrypted, verified=True),
        channel_id,
    )


@router.post("/{channel_id}/verify")
def verify_credential(
    channel_id: uuid.UUID,
    body: VerifyCredential,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    platform_row = channels_service.get_platform(db, channel_id, body.language, body.platform)
    if platform_row is None or not platform_row.credentials_encrypted:
        raise HTTPException(status_code=404, detail="Credential not found — save credentials first")

    credentials = json.loads(crypto.decrypt(platform_row.credentials_encrypted))
    if not platform_verifier.verify(body.platform, credentials):
        raise HTTPException(status_code=400, detail="Credential verification failed")

    channels_service.verify_credential(db, channel_id, body)
    return {"verified": True, "language": body.language, "platform": body.platform}


@router.post("/{channel_id}/credentials/disconnect", response_model=ChannelResponse)
def disconnect_credential(
    channel_id: uuid.UUID,
    body: VerifyCredential,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Clears a connected credential (real, dashboard-connectable platforms
    like TikTok have no other way to switch accounts — see CLAUDE.md §8.10).
    A no-op, not a 404, when nothing was ever connected for this
    (language, platform)."""
    return _or_404(channels_service.clear_credential(db, channel_id, body), channel_id)


@router.delete("/{channel_id}", status_code=204)
def delete_channel(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    channel = channels_service.get_by_id(db, channel_id)
    _or_404(channel, channel_id)
    if channel.active:
        raise HTTPException(status_code=400, detail="Cannot delete an active channel — deactivate it first")
    channels_service.delete(db, channel_id)


@router.post("/{channel_id}/suggest-timing")
def suggest_timing(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Ask Claude to suggest optimal publish days/times for each channel language.

    Requires Section 2 (languages) and Section 4 config (videos_per_week) to be saved first.
    Returns a list of timing suggestions — one per language — ready to be displayed and edited.
    """
    from app.models import ChannelConfig
    from app.agents.agent1_setup.system_prompt import suggest_publish_timing

    channel = channels_service.get_by_id(db, channel_id)
    _or_404(channel, channel_id)

    config: ChannelConfig | None = db.get(ChannelConfig, channel_id)
    vpw = config.videos_per_week if config else 3

    if not channel.languages:
        raise HTTPException(status_code=400, detail="Save languages first (Section 2)")

    suggestions = []
    for lang_entry in channel.languages:
        try:
            timing = suggest_publish_timing(
                language=lang_entry.language,
                niche=channel.niche,
                videos_per_week=vpw,
                tone=channel.tone,
            )
            suggestions.append({"language": lang_entry.language, **timing})
        except Exception as exc:
            suggestions.append({
                "language": lang_entry.language,
                "error": str(exc),
                "timezone": "UTC",
                "optimal_days": [],
                "optimal_hour_start": 18,
                "optimal_hour_end": 20,
                "shorts_spread_hours": 6,
            })

    return suggestions


@router.get("/{channel_id}/readiness")
def get_readiness(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Return activation readiness status without activating (pre-flight check).

    The frontend calls this on mount in the Activation step so the operator
    can see every blocking issue before clicking Activate (CLAUDE.md §8.3).
    The backend's `check_activation_readiness()` remains the sole source of truth;
    this endpoint just exposes it without mutating anything.
    """
    channel = channels_service.get_by_id(db, channel_id)
    _or_404(channel, channel_id)
    return check_activation_readiness(channel)


@router.post("/{channel_id}/activate", response_model=ChannelResponse)
def activate_channel(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Activate a channel only when it is fully ready (Phase Agent1-V3.4).

    The backend is the source of truth for activation readiness — see
    `activation_readiness.check_activation_readiness()`. This replaces the
    previous `any(p.verified for p in channel.platforms)` check, which let
    a channel activate with only one of several selected platforms
    verified — a real mismatch the V3.1 audit found between this route and
    the frontend's own (stricter) "all platforms verified" gating. A direct
    API call can no longer activate an incomplete or partially-verified
    channel.
    """
    channel = channels_service.get_by_id(db, channel_id)
    _or_404(channel, channel_id)

    readiness = check_activation_readiness(channel)
    if not readiness["ready"]:
        issue_codes = [issue["code"] for issue in readiness["issues"]]
        logger.warning(
            "CHANNEL_ACTIVATION_BLOCKED channel_id=%s issue_codes=%s",
            channel_id, issue_codes,
        )
        detail = "Channel is not ready to activate: " + "; ".join(
            issue["message"] for issue in readiness["issues"]
        )
        raise HTTPException(status_code=400, detail=detail)

    return channels_service.activate(db, channel_id)


@router.post("/{channel_id}/deactivate", response_model=ChannelResponse)
def deactivate_channel(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Deactivate a channel, pausing scheduler pickup without deleting anything.

    No readiness precondition — deactivation must always succeed for an
    existing channel. This is also the required first step before deleting
    an active channel (see delete_channel's "deactivate it first" error).
    """
    channel = channels_service.get_by_id(db, channel_id)
    _or_404(channel, channel_id)
    return channels_service.deactivate(db, channel_id)


# ── Channel logo (CLAUDE.md §8.9) ───────────────────────────────────────────
# Wizard step: upload a file directly, or generate a candidate from channel
# info and accept/regenerate it. A logo is optional throughout — none of
# these endpoints are required before activation.

_ALLOWED_LOGO_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}


@router.post("/{channel_id}/logo/generate")
def generate_channel_logo(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Generate (or regenerate) one logo candidate from the channel's own
    name/niche/description via a single fal.ai Schnell call. Never touches
    an already-accepted logo — only POST .../logo/accept does that."""
    channel = channels_service.get_by_id(db, channel_id)
    _or_404(channel, channel_id)
    ok = channel_logo.generate_logo_candidate(channel)
    if not ok:
        raise HTTPException(status_code=502, detail="Logo generation failed — try again")
    return {"candidate_ready": True}


@router.post("/{channel_id}/logo/accept", response_model=ChannelResponse)
def accept_channel_logo(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Promote the current generated candidate to the channel's accepted
    logo and derive its watermark."""
    channel = channels_service.get_by_id(db, channel_id)
    _or_404(channel, channel_id)
    try:
        channel_logo.accept_candidate(channel, db)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return channels_service.get_by_id(db, channel_id)


@router.post("/{channel_id}/logo/upload", response_model=ChannelResponse)
async def upload_channel_logo(
    channel_id: uuid.UUID,
    file: UploadFile = File(...),
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Upload a logo file directly — accepted immediately, no candidate
    step (the operator already chose the exact file)."""
    channel = channels_service.get_by_id(db, channel_id)
    _or_404(channel, channel_id)
    if file.content_type not in _ALLOWED_LOGO_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported image type: {file.content_type}")
    raw_bytes = await file.read()
    try:
        channel_logo.save_uploaded_logo(channel, raw_bytes, db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return channels_service.get_by_id(db, channel_id)


@router.delete("/{channel_id}/logo", response_model=ChannelResponse)
def delete_channel_logo(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Remove the channel's logo — a logo is optional; this is how the
    operator undoes an upload/accept or clears one before setting another."""
    channel = channels_service.get_by_id(db, channel_id)
    _or_404(channel, channel_id)
    channel_logo.clear_logo(channel, db)
    return channels_service.get_by_id(db, channel_id)


@router.post("/{channel_id}/logo/watermark/upload", response_model=ChannelResponse)
async def upload_channel_watermark(
    channel_id: uuid.UUID,
    file: UploadFile = File(...),
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Replace the derived watermark with an operator-supplied image
    directly — used alongside the opacity slider so the operator can see
    and change exactly what gets burned into every render, not just the
    logo it was derived from."""
    channel = channels_service.get_by_id(db, channel_id)
    _or_404(channel, channel_id)
    if file.content_type not in _ALLOWED_LOGO_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported image type: {file.content_type}")
    raw_bytes = await file.read()
    try:
        channel_logo.save_uploaded_watermark(channel, raw_bytes, db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return channels_service.get_by_id(db, channel_id)


@router.post("/{channel_id}/logo/watermark/reset", response_model=ChannelResponse)
def reset_channel_watermark(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Undo a custom watermark upload — re-derive from the currently
    accepted logo."""
    channel = channels_service.get_by_id(db, channel_id)
    _or_404(channel, channel_id)
    try:
        channel_logo.revert_watermark_to_derived(channel, db)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return channels_service.get_by_id(db, channel_id)


@router.put("/{channel_id}/logo/watermark-opacity", response_model=ChannelResponse)
def set_channel_watermark_opacity(
    channel_id: uuid.UUID,
    body: WatermarkOpacityUpdate,
    user_id: uuid.UUID = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Persist the operator-chosen watermark transparency (0.0-1.0)."""
    channel = channels_service.get_by_id(db, channel_id)
    _or_404(channel, channel_id)
    try:
        channel_logo.set_watermark_opacity(channel, body.opacity, db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return channels_service.get_by_id(db, channel_id)


def _serve_logo_variant(channel_id: uuid.UUID, variant: str) -> Response:
    path = channel_logo.read_logo_file(channel_id, variant)
    if path is None:
        raise HTTPException(status_code=404, detail=f"No {variant} logo image for this channel")
    return Response(content=path.read_bytes(), media_type="image/png")


@router.get("/{channel_id}/logo/original")
def get_channel_logo_original(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
):
    return _serve_logo_variant(channel_id, "original")


@router.get("/{channel_id}/logo/watermark")
def get_channel_logo_watermark(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
):
    return _serve_logo_variant(channel_id, "watermark")


@router.get("/{channel_id}/logo/candidate")
def get_channel_logo_candidate(
    channel_id: uuid.UUID,
    user_id: uuid.UUID = Depends(get_current_user_id),
):
    return _serve_logo_variant(channel_id, "candidate")
