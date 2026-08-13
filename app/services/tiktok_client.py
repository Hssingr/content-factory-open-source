"""The single TikTok API integration point (CLAUDE.md §7 shared-service
pattern — mirrors ``app.services.flux_client``/``elevenlabs_audio_client``:
one true integration point per provider, never a second one forked inside
an agent).

Two areas of scope:

- OAuth authorization-code exchange/refresh and credential verification
  (the read-only ``GET /v2/user/info/`` call) — the real replacement for
  ``platform_verifier._verify_tiktok``'s stub (Phase 1 of
  code_report/agent7_publisher_and_credential_verification_roadmap.md §3).
- The Content Posting API's Direct Post flow — ``creator_info/query``,
  chunked ``FILE_UPLOAD`` init + upload, and ``status/fetch`` polling
  (Phase 1's publish slice). Agent-specific orchestration (which content
  row, which render file, persistence) lives in
  ``app.agents.agent7_publish.services.tiktok_publisher``, not here — this
  module only ever talks to TikTok's API.

Every call in this module is synchronous ``httpx`` (matching
``app.services.telegram_client``'s existing raw-REST convention) — TikTok
has no official Python SDK worth adopting.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

_AUTHORIZE_URL = "https://www.tiktok.com/v2/auth/authorize/"
_TOKEN_URL = "https://open.tiktokapis.com/v2/oauth/token/"
_USER_INFO_URL = "https://open.tiktokapis.com/v2/user/info/"
_CREATOR_INFO_URL = "https://open.tiktokapis.com/v2/post/publish/creator_info/query/"
_VIDEO_INIT_URL = "https://open.tiktokapis.com/v2/post/publish/video/init/"
_STATUS_FETCH_URL = "https://open.tiktokapis.com/v2/post/publish/status/fetch/"

# video.publish is requested up front (not added later) so the same OAuth
# grant this module obtains for verification is already sufficient for
# Agent 7's publish flow when that phase lands — re-consenting a second time
# for one extra scope would be a needless operator round-trip.
SCOPES = "user.info.basic,video.publish"

_REQUEST_TIMEOUT_SECONDS = 15.0
# Chunk PUTs move real megabytes over the wire, not a small JSON payload —
# needs real headroom beyond the plain API-call timeout above.
_UPLOAD_CHUNK_TIMEOUT_SECONDS = 120.0

# FILE_UPLOAD chunking rules (TikTok Content Posting API media transfer
# guide): a chunk must be 5-64 MB, except the final chunk which may run up
# to 128 MB to absorb the remainder; a video under 5 MB uploads as one
# single chunk equal to its own size. 1-1000 total chunks allowed.
_MIN_CHUNK_SIZE_BYTES = 5 * 1024 * 1024
_MAX_CHUNK_SIZE_BYTES = 64 * 1024 * 1024
_MAX_FINAL_CHUNK_SIZE_BYTES = 128 * 1024 * 1024
# Comfortably mid-range (well inside the 5-64 MB legal band) — keeps chunk
# count low for a typical Short-length mp4 (usually a few tens of MB)
# without ever approaching the 1000-chunk ceiling on a larger file.
_TARGET_CHUNK_SIZE_BYTES = 10 * 1024 * 1024

# TikTok caps each user access_token to 6 requests/minute on the publish
# endpoints (creator_info/init/status combined) — the status poll interval
# must stay well under that, accounting for the two calls that already
# preceded it in the same run.
_DEFAULT_POLL_INTERVAL_SECONDS = 10.0
_DEFAULT_POLL_TIMEOUT_SECONDS = 300.0

_TERMINAL_PUBLISH_STATUSES = {"PUBLISH_COMPLETE", "FAILED"}


class TikTokAuthError(Exception):
    """Raised when TikTok's OAuth token endpoint rejects a request (bad
    code, bad refresh token, misconfigured client credentials, or a
    transport failure) — never raised for an ordinary "not connected yet"
    state, which callers represent as no stored credentials at all."""


class TikTokPublishError(Exception):
    """Raised when a Content Posting API call (creator_info/init/upload/
    status) fails outright — a transport error, a rejected request, or a
    malformed response. A publish that TikTok itself reports as FAILED
    after otherwise succeeding is NOT raised as this — see publish_video()'s
    return contract."""


def _redirect_uri() -> str:
    return f"{settings.public_base_url.rstrip('/')}/api/agent1/oauth/tiktok/callback"


def build_authorize_url(state: str) -> str:
    """The URL to redirect the operator's browser to for TikTok consent."""
    if not settings.tiktok_client_key:
        raise RuntimeError("TIKTOK_CLIENT_KEY is not set")
    redirect_uri = _redirect_uri()
    # TikTok validates redirect_uri against its own registered value BEFORE
    # ever showing the consent screen, and rejects a mismatch entirely inside
    # TikTok's own page — our server never sees that failure, so the only way
    # to debug it from this side is to log the exact value we sent and
    # compare it, byte-for-byte, against the TikTok Developer Portal's Login
    # Kit redirect URI (a real production issue: PUBLIC_BASE_URL accidentally
    # including the callback path itself double-appends it here).
    logger.info("TIKTOK_AUTHORIZE_REDIRECT_URI redirect_uri=%s", redirect_uri)
    params = {
        "client_key": settings.tiktok_client_key,
        "response_type": "code",
        "scope": SCOPES,
        "redirect_uri": redirect_uri,
        "state": state,
    }
    return f"{_AUTHORIZE_URL}?{urlencode(params)}"


def exchange_code_for_token(code: str) -> dict:
    """Exchange an authorization code (from the callback's ``?code=``) for
    an access/refresh token pair. Raises ``TikTokAuthError`` on failure."""
    return _call_token_endpoint({
        "client_key": settings.tiktok_client_key,
        "client_secret": settings.tiktok_client_secret,
        "code": code,
        "grant_type": "authorization_code",
        "redirect_uri": _redirect_uri(),
    })


def refresh_access_token(refresh_token: str) -> dict:
    """Exchange a still-valid refresh_token for a new access/refresh pair.
    TikTok rotates the refresh token on every call — the caller must
    persist the new one, not just the new access_token."""
    return _call_token_endpoint({
        "client_key": settings.tiktok_client_key,
        "client_secret": settings.tiktok_client_secret,
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
    })


def _call_token_endpoint(data: dict) -> dict:
    if not settings.tiktok_client_key or not settings.tiktok_client_secret:
        raise TikTokAuthError("TIKTOK_CLIENT_KEY/TIKTOK_CLIENT_SECRET are not set")

    headers = {"Content-Type": "application/x-www-form-urlencoded", "Cache-Control": "no-cache"}
    try:
        response = httpx.post(_TOKEN_URL, data=data, headers=headers, timeout=_REQUEST_TIMEOUT_SECONDS)
    except httpx.HTTPError as exc:
        logger.error("TIKTOK_TOKEN_REQUEST_FAILED error=%s", exc)
        raise TikTokAuthError(f"TikTok token request failed: {exc}") from exc

    try:
        body = response.json()
    except ValueError:
        logger.error("TIKTOK_TOKEN_RESPONSE_NOT_JSON status=%s body=%r", response.status_code, response.text[:300])
        raise TikTokAuthError(f"TikTok token endpoint returned a non-JSON response (status {response.status_code})")

    # The OAuth token endpoint's error shape is flat ({"error": "...",
    # "error_description": "..."}) — distinct from every other TikTok v2
    # endpoint's {"data": ..., "error": {"code": ..., "message": ...}}
    # wrapper (see fetch_user_info below). Do not assume they match.
    if response.status_code != 200 or "access_token" not in body:
        message = body.get("error_description") or body.get("error") or f"HTTP {response.status_code}"
        logger.error("TIKTOK_TOKEN_EXCHANGE_FAILED status=%s body=%s", response.status_code, body)
        raise TikTokAuthError(f"TikTok token exchange failed: {message}")

    return body


def build_credentials_from_token_response(token_response: dict) -> dict:
    """Pure transform: TikTok's raw token-endpoint response -> the JSON
    shape Content Factory stores in ChannelPlatform.credentials_encrypted.
    Kept separate from the network call so the expiry-timestamp math is
    unit-testable without mocking httpx."""
    now = datetime.now(timezone.utc)
    expires_in = int(token_response.get("expires_in", 0))
    refresh_expires_in = int(token_response.get("refresh_expires_in", 0))
    return {
        "open_id": token_response.get("open_id", ""),
        "access_token": token_response.get("access_token", ""),
        "access_token_expires_at": (now + timedelta(seconds=expires_in)).isoformat() if expires_in else None,
        "refresh_token": token_response.get("refresh_token", ""),
        "refresh_token_expires_at": (
            (now + timedelta(seconds=refresh_expires_in)).isoformat() if refresh_expires_in else None
        ),
        "scope": token_response.get("scope", ""),
    }


def fetch_user_info(access_token: str) -> dict | None:
    """GET /v2/user/info/ — returns the ``user`` dict on success, ``None``
    on any failure (bad/expired token, transport error, or a business-logic
    error embedded in a 200 response — TikTok's v2 API does this, so a 200
    status alone is not proof of success)."""
    headers = {"Authorization": f"Bearer {access_token}"}
    params = {"fields": "open_id,display_name"}
    try:
        response = httpx.get(_USER_INFO_URL, headers=headers, params=params, timeout=_REQUEST_TIMEOUT_SECONDS)
    except httpx.HTTPError as exc:
        logger.warning("TIKTOK_USER_INFO_REQUEST_FAILED error=%s", exc)
        return None

    try:
        body = response.json()
    except ValueError:
        logger.warning("TIKTOK_USER_INFO_RESPONSE_NOT_JSON status=%s", response.status_code)
        return None

    error = body.get("error") or {}
    if response.status_code != 200 or error.get("code") not in (None, "ok"):
        logger.warning(
            "TIKTOK_USER_INFO_FAILED status=%s error_code=%s message=%s",
            response.status_code, error.get("code"), error.get("message"),
        )
        return None

    return (body.get("data") or {}).get("user")


def verify_credentials(credentials: dict) -> bool:
    """The real replacement for ``platform_verifier._verify_tiktok``'s
    stub. Deliberately never refreshes an expired access_token itself — a
    verify call is a read-only check; auto-refresh belongs to a dedicated
    scheduled task (roadmap §3.5) since it mutates stored credentials. An
    access_token that has expired since it was stored correctly fails
    verification here, surfacing "reconnect TikTok" to the operator rather
    than silently rewriting the row mid-check."""
    access_token = credentials.get("access_token", "")
    open_id = credentials.get("open_id", "")
    if not access_token or not open_id:
        logger.warning("TIKTOK_VERIFY_MISSING_FIELDS")
        return False

    user = fetch_user_info(access_token)
    if user is None:
        return False
    return user.get("open_id") == open_id


# ── Content Posting API — Direct Post (Agent 7 publish flow) ────────────────

def _post_json(url: str, access_token: str, body: dict, *, timeout: float = _REQUEST_TIMEOUT_SECONDS) -> dict:
    """Shared POST helper for every v2 publish endpoint below — they all
    share the same {"data": ..., "error": {"code": ..., "message": ...}}
    response envelope (distinct from the OAuth token endpoint's flat error
    shape, see _call_token_endpoint), so a 200 status alone is never proof
    of success; TikTok can embed a business-logic error in a 200 response."""
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json; charset=UTF-8",
    }
    try:
        response = httpx.post(url, json=body, headers=headers, timeout=timeout)
    except httpx.HTTPError as exc:
        raise TikTokPublishError(f"Request to {url} failed: {exc}") from exc

    try:
        payload = response.json()
    except ValueError:
        raise TikTokPublishError(f"{url} returned a non-JSON response (status {response.status_code})")

    error = payload.get("error") or {}
    if response.status_code != 200 or error.get("code") not in (None, "ok"):
        raise TikTokPublishError(
            f"{url} failed: status={response.status_code} code={error.get('code')} "
            f"message={error.get('message')} log_id={error.get('log_id')}"
        )
    return payload.get("data") or {}


def query_creator_info(access_token: str) -> dict:
    """POST /v2/post/publish/creator_info/query/ — must be called before
    every direct-post init (TikTok's own documented flow, §3.4 of the
    roadmap doc): returns the creator's real allowed privacy_level_options,
    disabled-feature flags, and max video duration. Raises TikTokPublishError
    on failure (including an expired access_token — the caller's orchestrator
    is expected to have already verified the credential separately)."""
    return _post_json(_CREATOR_INFO_URL, access_token, {})


def _compute_chunk_plan(video_size: int) -> tuple[int, int]:
    """Pure: derive (chunk_size, total_chunk_count) from a video's total
    byte size per TikTok's FILE_UPLOAD rules (see the module-level chunk
    size constants above). The final chunk absorbs whatever remainder
    doesn't divide evenly — computed by the caller (upload_video_file),
    not here, since this function only decides the plan, not the byte
    ranges themselves.

    Whenever the plan resolves to a single chunk — either because the video
    is under the 5 MB single-chunk threshold, or because it's merely too
    small to reach a second _TARGET_CHUNK_SIZE_BYTES chunk (e.g. an 8 MB
    video) — chunk_size is reported as the video's own real size, never the
    10 MB target: declaring a chunk_size larger than the video itself would
    misdescribe the single PUT that actually follows."""
    if video_size <= 0:
        raise ValueError(f"video_size must be positive, got {video_size}")
    if video_size < _MIN_CHUNK_SIZE_BYTES:
        return video_size, 1
    total_chunk_count = video_size // _TARGET_CHUNK_SIZE_BYTES
    if total_chunk_count <= 1:
        return video_size, 1
    return _TARGET_CHUNK_SIZE_BYTES, total_chunk_count


def init_video_upload(
    access_token: str,
    *,
    video_size: int,
    chunk_size: int,
    total_chunk_count: int,
    privacy_level: str,
    title: str = "",
    disable_duet: bool = False,
    disable_comment: bool = False,
    disable_stitch: bool = False,
) -> dict:
    """POST /v2/post/publish/video/init/ (source=FILE_UPLOAD). Returns
    {"publish_id": ..., "upload_url": ...} — upload_url is valid for one
    hour. Raises TikTokPublishError on failure."""
    body = {
        "post_info": {
            "title": title,
            "privacy_level": privacy_level,
            "disable_duet": disable_duet,
            "disable_comment": disable_comment,
            "disable_stitch": disable_stitch,
            # Every video produced by Content Factory is AI-generated. TikTok
            # uses this flag to apply its creator-labelled AI disclosure to
            # the published post.
            "is_aigc": True,
        },
        "source_info": {
            "source": "FILE_UPLOAD",
            "video_size": video_size,
            "chunk_size": chunk_size,
            "total_chunk_count": total_chunk_count,
        },
    }
    data = _post_json(_VIDEO_INIT_URL, access_token, body)
    if not data.get("publish_id") or not data.get("upload_url"):
        raise TikTokPublishError(f"video/init response missing publish_id/upload_url: {data}")
    return data


def upload_video_file(upload_url: str, file_path: str, *, video_size: int, chunk_size: int, total_chunk_count: int) -> None:
    """Uploads the local mp4 to TikTok's upload_url in sequential chunks
    (TikTok requires sequential PUTs — parallelizing them is explicitly
    disallowed by the media transfer guide). Raises TikTokPublishError on
    any chunk failure; does not retry — a partial upload is not resumable
    by this function (the init response's upload_url is single-use)."""
    with open(file_path, "rb") as fh:
        for chunk_index in range(total_chunk_count):
            start = chunk_index * chunk_size
            is_last = chunk_index == total_chunk_count - 1
            end = (video_size - 1) if is_last else (start + chunk_size - 1)
            length = end - start + 1
            if length > _MAX_FINAL_CHUNK_SIZE_BYTES:
                raise TikTokPublishError(
                    f"Computed final chunk of {length} bytes exceeds TikTok's "
                    f"{_MAX_FINAL_CHUNK_SIZE_BYTES}-byte final-chunk ceiling — chunk plan is wrong"
                )
            fh.seek(start)
            data = fh.read(length)
            headers = {
                "Content-Type": "video/mp4",
                "Content-Length": str(length),
                "Content-Range": f"bytes {start}-{end}/{video_size}",
            }
            try:
                response = httpx.put(upload_url, content=data, headers=headers, timeout=_UPLOAD_CHUNK_TIMEOUT_SECONDS)
            except httpx.HTTPError as exc:
                raise TikTokPublishError(
                    f"Chunk {chunk_index + 1}/{total_chunk_count} upload failed: {exc}"
                ) from exc
            # 206 (Partial Content) for intermediate chunks, 201 (Created) once
            # the final chunk completes the upload — both are success; anything
            # else (including a bare 200) is treated as a failure rather than
            # optimistically assumed fine.
            if response.status_code not in (200, 201, 206):
                raise TikTokPublishError(
                    f"Chunk {chunk_index + 1}/{total_chunk_count} upload rejected: "
                    f"status={response.status_code} body={response.text[:300]!r}"
                )


def fetch_publish_status(access_token: str, publish_id: str) -> dict:
    """POST /v2/post/publish/status/fetch/ — returns
    {"status": "PROCESSING_UPLOAD"|"PUBLISH_COMPLETE"|"FAILED"|...,
    "fail_reason": ..., "publicaly_available_post_id": [...]}."""
    return _post_json(_STATUS_FETCH_URL, access_token, {"publish_id": publish_id})


def publish_video(
    credentials: dict,
    *,
    file_path: str,
    caption: str,
    privacy_level: str | None = None,
    disable_duet: bool = False,
    disable_comment: bool = False,
    disable_stitch: bool = False,
    poll_interval_sec: float = _DEFAULT_POLL_INTERVAL_SECONDS,
    poll_timeout_sec: float = _DEFAULT_POLL_TIMEOUT_SECONDS,
    sleep_fn=time.sleep,
    time_fn=time.monotonic,
) -> dict:
    """The full Direct Post flow: creator_info -> init -> chunked upload ->
    poll status. Raises TikTokPublishError for any transport/request
    failure along the way (nothing was posted). Returns
    {"publish_id": ..., "status": "PUBLISH_COMPLETE"|"FAILED"|"TIMEOUT",
    "fail_reason": ..., "post_id": str | None} once TikTok reaches a
    terminal status or the poll window elapses — a "FAILED"/"TIMEOUT"
    result here is a real, already-attempted TikTok post that didn't
    finish successfully, not an exception, since the upload itself did
    reach TikTok; the caller decides how to record that distinction.

    ``sleep_fn``/``time_fn`` are injection points for tests only — no
    production caller passes them.
    """
    access_token = credentials.get("access_token", "")
    if not access_token:
        raise TikTokPublishError("credentials dict has no access_token")

    creator_info = query_creator_info(access_token)
    # Logged unconditionally (not just on failure) so a real init/upload
    # rejection can be cross-checked against exactly which TikTok account
    # and privacy state the API itself is operating on — a real production
    # debugging need: "unaudited_client_can_only_post_to_private_accounts"
    # persisted even after the operator confirmed the account's Privacy
    # toggle was on, and there was no way to see, from this side, whether
    # TikTok's server was even evaluating the same account.
    logger.info(
        "TIKTOK_PUBLISH_CREATOR_INFO creator_username=%s creator_nickname=%s "
        "privacy_level_options=%s max_video_post_duration_sec=%s",
        creator_info.get("creator_username"), creator_info.get("creator_nickname"),
        creator_info.get("privacy_level_options"), creator_info.get("max_video_post_duration_sec"),
    )
    allowed_privacy = creator_info.get("privacy_level_options") or []

    # Live-canary fix (real production run, a private test account):
    # privacy_level_options reflects the ACCOUNT's own audience settings,
    # not the app's audit status — a private account returns
    # ["FOLLOWER_OF_CREATOR", "MUTUAL_FOLLOW_FRIENDS", "SELF_ONLY"], never
    # trimmed down to just ["SELF_ONLY"] the way an earlier version of this
    # comment assumed. The unaudited-app restriction (SELF_ONLY required,
    # regardless of what else the account allows) is a SEPARATE constraint
    # TikTok enforces at video/init time. Blindly taking allowed_privacy[0]
    # picked "FOLLOWER_OF_CREATOR" here and TikTok correctly rejected it
    # with unaudited_client_can_only_post_to_private_accounts — a
    # convincing-looking 403 that had nothing to do with the account's own
    # privacy setting (which was already correctly private) and everything
    # to do with which of ITS OWN allowed options this code chose.
    if privacy_level:
        resolved_privacy = privacy_level
    elif "SELF_ONLY" in allowed_privacy:
        # The safe default whenever the caller doesn't request a specific
        # level: required unconditionally pre-audit, and the
        # least-surprising choice post-audit too, since nothing in this
        # codebase yet lets a creator actually choose a level (Agent 7 has
        # no such UI/mechanism yet — CLAUDE.md §11C). Logged, not silent
        # (CLAUDE.md §15 rule 3).
        resolved_privacy = "SELF_ONLY"
        logger.warning(
            "TIKTOK_PUBLISH_PRIVACY_LEVEL_DEFAULTED resolved_privacy=SELF_ONLY allowed=%s", allowed_privacy,
        )
    else:
        resolved_privacy = allowed_privacy[0] if allowed_privacy else None

    if not resolved_privacy or resolved_privacy not in allowed_privacy:
        # Fail loud rather than silently substituting a privacy level the
        # creator never actually authorized (CLAUDE.md §15 rule 3).
        raise TikTokPublishError(
            f"privacy_level {resolved_privacy!r} is not in this creator's allowed "
            f"options {allowed_privacy!r} — TikTok's own consent screen decides this per creator"
        )

    video_size = Path(file_path).stat().st_size
    chunk_size, total_chunk_count = _compute_chunk_plan(video_size)

    init_result = init_video_upload(
        access_token,
        video_size=video_size, chunk_size=chunk_size, total_chunk_count=total_chunk_count,
        privacy_level=resolved_privacy, title=caption,
        disable_duet=disable_duet, disable_comment=disable_comment, disable_stitch=disable_stitch,
    )
    publish_id = init_result["publish_id"]
    logger.info(
        "TIKTOK_PUBLISH_INIT publish_id=%s video_size=%d chunk_size=%d total_chunk_count=%d privacy_level=%s",
        publish_id, video_size, chunk_size, total_chunk_count, resolved_privacy,
    )

    upload_video_file(
        init_result["upload_url"], file_path,
        video_size=video_size, chunk_size=chunk_size, total_chunk_count=total_chunk_count,
    )
    logger.info("TIKTOK_PUBLISH_UPLOAD_COMPLETE publish_id=%s", publish_id)

    deadline = time_fn() + poll_timeout_sec
    while True:
        status = fetch_publish_status(access_token, publish_id)
        current = status.get("status", "")
        if current in _TERMINAL_PUBLISH_STATUSES:
            post_ids = status.get("publicaly_available_post_id") or []
            logger.info("TIKTOK_PUBLISH_STATUS_TERMINAL publish_id=%s status=%s", publish_id, current)
            return {
                "publish_id": publish_id,
                "status": current,
                "fail_reason": status.get("fail_reason"),
                "post_id": post_ids[0] if post_ids else None,
            }
        if time_fn() >= deadline:
            logger.warning("TIKTOK_PUBLISH_STATUS_POLL_TIMEOUT publish_id=%s last_status=%s", publish_id, current)
            return {"publish_id": publish_id, "status": "TIMEOUT", "fail_reason": None, "post_id": None}
        sleep_fn(poll_interval_sec)
