"""Agent 7 — TikTok publishing (Content Posting API Direct Post).

Roadmap: code_report/agent7_publisher_and_credential_verification_roadmap.md
Phase 1's publish slice. This module owns the TikTok-specific orchestration
(which content row, which render file, which stored credential, persistence)
— every actual TikTok API call lives in the shared, provider-agnostic
``app.services.tiktok_client`` (CLAUDE.md §7's "one integration point per
provider" rule), never duplicated here.

TikTok publishing only ever applies to short-form content
(``Content.is_short_episode == True`` — a child-of-parent Short or a Solo
Short). A parent long-form video has no 9:16 render for TikTok to post
(CLAUDE.md §12's platform comparison table) and is always skipped.

Deliberately not built in this phase:

- Facebook/Instagram/YouTube publishers (later roadmap phases).
- ``dispatch_publishing()`` Beat-task wiring — blocked on the
  ``PublishSchedule.content_id=None`` pre-creation/binding design question
  the roadmap doc flags at §7.6. This module owns its own
  ``PublishSchedule`` row directly, keyed by ``(content_id, platform,
  language)``, rather than trying to bind one of ``schedule_content_
  creation()``'s pre-created empty slots — a documented simplification, not
  an oversight. Both mechanisms can coexist in the same table without
  conflict (no unique constraint ties them together); unifying them is
  separate, not-yet-scheduled scope.
- Any operator-facing manual-trigger API/UI — the operator harness
  (``test_pipeline/test_full_pipeline.py``, behind ``--publish-tiktok``) is
  this phase's only caller.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.config import settings
from app.models import Channel, ChannelPlatform, Content, PublishSchedule, VideoMetadata, VideoRender
from app.services import crypto, tiktok_client

logger = logging.getLogger(__name__)

# TikTok's real post_info.title ceiling (2200 UTF-16 runes, per the Direct
# Post API reference). Treated as a plain character count here — a Python
# str's len() undercounts astral-plane characters (rare emoji) relative to
# UTF-16 code units, an accepted approximation matching the same
# char-count-not-code-unit-count convention every other platform-limit
# check in this codebase already uses (Agent 6's platform_limits.py).
_CAPTION_MAX_CHARS = 2200


def _render_file_path(content_id: uuid.UUID, language: str, short_order: int | None) -> str:
    """Mirrors CLAUDE.md §13's artifact-map convention exactly — TikTok
    only ever consumes a "short" format render, never "main"."""
    return f"{settings.media_path}/video/{content_id}/{language}_short_{short_order}.mp4"


def _truncate_caption(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars].rsplit(" ", 1)[0]
    return truncated or text[:max_chars]


def _build_caption(metadata: VideoMetadata) -> str:
    """TikTok has one text field (post_info.title, which doubles as the
    caption) — combine Agent 6's separate description + hashtags into it.
    Prefers description (the longer, more complete text) over title,
    falling back to title only when description is empty."""
    body = (metadata.description or metadata.title or "").strip()
    parts = [body] if body else []
    if metadata.hashtags:
        parts.append(" ".join(str(h) for h in metadata.hashtags))
    caption = " ".join(p for p in parts if p)
    return _truncate_caption(caption, _CAPTION_MAX_CHARS)


def run_tiktok_publish_for_content(
    content_id: uuid.UUID, language: str, db: Session, *, privacy_level: str = "SELF_ONLY",
) -> dict:
    """The Agent 7 TikTok entrypoint for one (content, language) pair.

    ``privacy_level`` is a caller-owned policy decision, not a constant
    baked into this function — while the app runs unaudited/in Sandbox,
    TikTok only accepts ``"SELF_ONLY"`` regardless of what the connected
    account's own audience settings otherwise allow (CLAUDE.md §11C's
    live-canary fix), so every caller defaults to that. Once the app is
    hosted and passes TikTok's Content Posting API audit, a caller can pass
    a different value (e.g. ``"PUBLIC_TO_EVERYONE"``) — today that caller is
    ``test_pipeline/test_full_pipeline.py``'s ``--tiktok-privacy-level``
    flag; a future real publish trigger (API endpoint, Beat task) would
    thread its own value the same way. ``tiktok_client.publish_video()``
    still validates the requested value against the creator's real
    ``privacy_level_options`` and fails loud on a mismatch — this default
    does not bypass that check.

    Idempotent: a prior PUBLISHED row for this exact (content_id,
    platform="tiktok", language) short-circuits immediately without calling
    TikTok again. A prior FAILED row is retried (same row, retry_count
    incremented) — matching test_full_pipeline.py's own established
    "FAILED is a failure state, not valid data; retrying is the default
    resumable behavior" convention used by every earlier pipeline stage.

    Returns a dict with at least a "status" key — never raises for an
    ordinary ineligibility reason (wrong Content.status, no connected
    TikTok, no render, no metadata); those come back as
    {"status": "skipped", "reason": ...}. A real TikTok-side failure
    (auth, upload, or a FAILED/TIMEOUT terminal status) comes back as
    {"status": "failed", "reason": ...} — also never raised, so a caller
    iterating multiple content rows is never interrupted by one failure
    (the same per-item degrade convention Agent 3/Agent 6 already use).
    """
    content = db.get(Content, content_id)
    if content is None:
        return {"status": "skipped", "reason": "content_not_found"}

    label = f"content={content_id} language={language}"

    if not content.is_short_episode:
        logger.info("TIKTOK_PUBLISH_SKIPPED %s reason=parent_has_no_short_form_render", label)
        return {"status": "skipped", "reason": "parent_has_no_short_form_render"}

    if content.status != "METADATA_APPROVED":
        logger.info("TIKTOK_PUBLISH_SKIPPED %s reason=content_status_%s", label, content.status)
        return {"status": "skipped", "reason": f"content_status_is_{content.status}"}

    existing = (
        db.query(PublishSchedule)
        .filter_by(content_id=content_id, platform="tiktok", language=language)
        .first()
    )
    if existing is not None and existing.status == "PUBLISHED":
        logger.info(
            "TIKTOK_PUBLISH_ALREADY_PUBLISHED %s platform_video_id=%s", label, existing.platform_video_id,
        )
        return {"status": "already_published", "platform_video_id": existing.platform_video_id}

    channel = db.get(Channel, content.channel_id)
    if channel is None:
        return {"status": "skipped", "reason": "channel_not_found"}

    platform_row = (
        db.query(ChannelPlatform)
        .filter_by(channel_id=channel.id, language=language, platform="tiktok")
        .first()
    )
    if platform_row is None or not platform_row.verified or not platform_row.credentials_encrypted:
        logger.info("TIKTOK_PUBLISH_SKIPPED %s reason=not_connected_or_verified", label)
        return {"status": "skipped", "reason": "tiktok_not_connected_or_verified"}

    render = (
        db.query(VideoRender)
        .filter_by(content_id=content_id, language=language, format="short")
        .first()
    )
    if render is None:
        logger.info("TIKTOK_PUBLISH_SKIPPED %s reason=no_short_render", label)
        return {"status": "skipped", "reason": "no_short_render"}

    file_path = _render_file_path(content_id, language, render.short_order)
    if not os.path.exists(file_path):
        logger.error("TIKTOK_PUBLISH_FAILED %s reason=render_file_missing path=%s", label, file_path)
        return {"status": "failed", "reason": f"render_file_missing:{file_path}"}

    metadata_row = (
        db.query(VideoMetadata)
        .filter_by(content_id=content_id, language=language, platform="tiktok")
        .first()
    )
    if metadata_row is None:
        logger.info("TIKTOK_PUBLISH_SKIPPED %s reason=no_tiktok_metadata", label)
        return {"status": "skipped", "reason": "no_tiktok_metadata"}

    caption = _build_caption(metadata_row)

    try:
        credentials = json.loads(crypto.decrypt(platform_row.credentials_encrypted))
    except ValueError:
        logger.error("TIKTOK_PUBLISH_FAILED %s reason=credential_decrypt_failed", label)
        return {"status": "failed", "reason": "credential_decrypt_failed"}

    if existing is None:
        schedule = PublishSchedule(
            content_id=content_id, platform="tiktok", language=language,
            scheduled_at=datetime.now(timezone.utc),
        )
        db.add(schedule)
    else:
        schedule = existing
        schedule.retry_count = (schedule.retry_count or 0) + 1
    schedule.status = "PUBLISHING"
    schedule.failure_reason = None
    db.commit()

    logger.info("TIKTOK_PUBLISH_START %s file=%s caption_len=%d", label, file_path, len(caption))

    try:
        # privacy_level is passed explicitly, as a real caller-owned policy
        # decision, rather than relying on tiktok_client's own implicit
        # SELF_ONLY default — see this function's own docstring.
        result = tiktok_client.publish_video(
            credentials, file_path=file_path, caption=caption, privacy_level=privacy_level,
        )
    except tiktok_client.TikTokPublishError as exc:
        schedule.status = "FAILED"
        schedule.failure_reason = str(exc)[:2000]
        db.commit()
        logger.error("TIKTOK_PUBLISH_FAILED %s reason=%s", label, exc)
        return {"status": "failed", "reason": str(exc)}

    if result["status"] == "PUBLISH_COMPLETE":
        schedule.status = "PUBLISHED"
        schedule.published_at = datetime.now(timezone.utc)
        schedule.platform_video_id = result.get("post_id") or result["publish_id"]
        schedule.platform_title = caption[:512]
        db.commit()
        logger.info("TIKTOK_PUBLISH_DONE %s platform_video_id=%s", label, schedule.platform_video_id)
        return {"status": "published", "platform_video_id": schedule.platform_video_id}

    schedule.status = "FAILED"
    schedule.failure_reason = f"tiktok_status={result['status']} fail_reason={result.get('fail_reason')}"[:2000]
    db.commit()
    logger.error("TIKTOK_PUBLISH_FAILED %s reason=%s", label, schedule.failure_reason)
    return {"status": "failed", "reason": schedule.failure_reason}


def run_tiktok_publish_for_all_languages(
    content_id: uuid.UUID, db: Session, *, privacy_level: str = "SELF_ONLY",
) -> list[dict]:
    """The per-content entrypoint (one call per content row) — mirrors every
    other agent's own "per-content orchestrator loops over its own
    per-language worker" convention (Agent 5's ``_process_language()``,
    Agent 6's per-``(language, platform)`` loop). Resolves which languages
    actually have a short-form render, then calls
    ``run_tiktok_publish_for_content()`` once per language.

    ``privacy_level`` is forwarded unchanged to every language — see
    ``run_tiktok_publish_for_content()``'s own docstring for why this is a
    caller-owned parameter rather than a hardcoded constant.

    Returns a list of per-language result dicts (each carrying the same
    keys ``run_tiktok_publish_for_content()`` returns, plus ``"language"``).
    A content row with no short-form render at all (not yet rendered, or a
    parent that structurally never has one) returns a single-element list
    with ``"language": None``.

    The three "nothing to do" checks below (content missing / parent /
    zero renders) are intentionally duplicated from
    ``run_tiktok_publish_for_content()``'s own checks rather than delegated
    to it with a placeholder language — a placeholder would reach that
    function's *language-scoped* checks (PublishSchedule/ChannelPlatform)
    before its render check, misreporting e.g. "not connected" instead of
    "no short render" for a channel with no render yet. These three
    conditions are simple and stable enough that duplicating them here is
    cheaper than that ambiguity.
    """
    content = db.get(Content, content_id)
    if content is None:
        return [{"status": "skipped", "reason": "content_not_found", "language": None}]
    if not content.is_short_episode:
        return [{"status": "skipped", "reason": "parent_has_no_short_form_render", "language": None}]

    languages = sorted({
        r.language for r in db.query(VideoRender).filter_by(content_id=content_id, format="short").all()
    })
    if not languages:
        return [{"status": "skipped", "reason": "no_short_render", "language": None}]

    return [
        {**run_tiktok_publish_for_content(content_id, language, db, privacy_level=privacy_level), "language": language}
        for language in languages
    ]
