"""OAuth "Connect <platform>" routes for Agent 1's Credentials step (§8.4
step 8) — TikTok today; Facebook/YouTube are later roadmap phases (see
code_report/agent7_publisher_and_credential_verification_roadmap.md). Meta
does not need this router at all — a Business Suite System User token is a
real, dashboard-generated, paste-able credential, so it stays on the manual
form in ``routers/channels.py``'s existing ``POST .../credentials``.

Two legs per platform:

- ``GET .../channels/{channel_id}/{platform}/connect`` — redirects the
  operator's browser to the provider's consent screen. The frontend opens
  this in a popup window, never the main wizard tab (``CredentialRow.jsx``).
- ``GET /api/agent1/oauth/{platform}/callback`` — the provider redirects
  here after consent. This must be a single, fixed URL with no
  ``channel_id`` in the path — it has to exactly match whatever redirect
  URI is registered in the provider's developer console. Which
  channel/language a given redirect belongs to instead travels in the
  signed ``state`` query param (``app.services.oauth_state``). Returns a
  tiny self-closing HTML page that posts the result to ``window.opener``
  and closes itself — the wizard SPA never navigates away from itself, so
  no deep-link/resume routing was needed anywhere in the frontend.
"""

from __future__ import annotations

import json
import logging
import uuid

from fastapi import APIRouter, Depends, Query
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.schemas.channel import CredentialSave
from app.services import crypto, oauth_state, tiktok_client
from app.agents.agent1_setup.services import channels as channels_service

logger = logging.getLogger(__name__)

router = APIRouter(tags=["agent1-oauth"])


@router.get("/api/agent1/channels/{channel_id}/tiktok/connect")
def tiktok_connect(channel_id: uuid.UUID, language: str = Query(...)):
    state = oauth_state.build_state(channel_id, language, "tiktok")
    try:
        authorize_url = tiktok_client.build_authorize_url(state)
    except RuntimeError as exc:
        # Missing TIKTOK_CLIENT_KEY/SECRET — a real, expected state before an
        # operator has registered a TikTok developer app, not a bug. This
        # endpoint is only ever opened as a popup (never fetch()ed), so fail
        # the same way the callback does: a friendly page that posts an
        # error back to the opener instead of an unhandled 500 stack trace
        # the popup would otherwise show raw.
        logger.warning("TIKTOK_CONNECT_NOT_CONFIGURED error=%s", exc)
        return _popup_response(
            "tiktok", "error",
            "TikTok isn't configured on this server yet — set TIKTOK_CLIENT_KEY and "
            "TIKTOK_CLIENT_SECRET in .env, then restart the backend.",
        )
    return RedirectResponse(authorize_url)


@router.get("/api/agent1/oauth/tiktok/callback")
def tiktok_callback(
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
    db: Session = Depends(get_db),
):
    if error:
        logger.warning("TIKTOK_OAUTH_DENIED error=%s description=%s", error, error_description)
        return _popup_response("tiktok", "error", error_description or error)

    payload = oauth_state.parse_state(state) if state else None
    if payload is None:
        logger.warning("TIKTOK_OAUTH_CALLBACK_BAD_STATE")
        return _popup_response(
            "tiktok", "error", "This connection link expired or is invalid — please try again."
        )

    if not code:
        return _popup_response("tiktok", "error", "TikTok did not return an authorization code.")

    try:
        token_response = tiktok_client.exchange_code_for_token(code)
    except tiktok_client.TikTokAuthError as exc:
        logger.error("TIKTOK_OAUTH_TOKEN_EXCHANGE_FAILED error=%s", exc)
        return _popup_response("tiktok", "error", "Could not complete the TikTok connection. Please try again.")

    credentials = tiktok_client.build_credentials_from_token_response(token_response)

    # Fetched directly here (not via verify_credentials()) so the operator
    # can actually see which TikTok account they connected — the real gap
    # reported in production: nothing in the UI showed this, so a stale or
    # wrong account could stay connected indefinitely with no way to tell.
    # This is the same open_id-match check verify_credentials() performs
    # internally, just done inline so display_name isn't thrown away.
    user_info = tiktok_client.fetch_user_info(credentials["access_token"])
    if user_info is None or user_info.get("open_id") != credentials["open_id"]:
        logger.error("TIKTOK_OAUTH_POST_EXCHANGE_VERIFY_FAILED channel_id=%s", payload["channel_id"])
        return _popup_response(
            "tiktok", "error", "TikTok issued a token but it failed verification. Please try again."
        )
    display_name = (user_info.get("display_name") or "").strip()
    credentials["display_name"] = display_name

    # platform_channel_id is the plain (unencrypted) column the frontend
    # already reads for every platform (PlatformResponse.platform_channel_id)
    # — showing the human-readable @handle here means the operator can see
    # which account is connected without a new decrypt-and-return-secrets
    # endpoint. Falls back to open_id only if TikTok ever returns an empty
    # display_name (should not happen in practice, but open_id is still a
    # real, if opaque, identifier rather than showing nothing).
    save = CredentialSave(
        language=payload["language"],
        platform="tiktok",
        platform_channel_id=display_name or credentials["open_id"],
        credentials=credentials,
    )
    encrypted = crypto.encrypt(json.dumps(credentials))
    result = channels_service.save_credential(
        db, uuid.UUID(payload["channel_id"]), save, encrypted, verified=True,
    )

    if result is None:
        logger.error("TIKTOK_OAUTH_CHANNEL_NOT_FOUND channel_id=%s", payload["channel_id"])
        return _popup_response("tiktok", "error", "That channel no longer exists.")

    logger.info(
        "TIKTOK_OAUTH_CONNECTED channel_id=%s language=%s open_id=%s display_name=%s",
        payload["channel_id"], payload["language"], credentials["open_id"], display_name,
    )
    return _popup_response(
        "tiktok", "success", None, language=payload["language"], platform_channel_id=display_name or credentials["open_id"],
    )


def _popup_response(
    platform: str, status: str, message: str | None, language: str | None = None,
    platform_channel_id: str | None = None,
) -> HTMLResponse:
    """A minimal, self-closing confirmation page rendered only inside the
    OAuth popup window (never the main wizard tab). Posts the outcome to
    ``window.opener`` via ``postMessage`` and closes itself — the actual UI
    update happens in the frontend's own listener (``CredentialRow.jsx``),
    not here. ``platform_channel_id`` (e.g. the connected TikTok @handle)
    lets the frontend show which account just got connected immediately,
    without a follow-up fetch."""
    payload = {
        "source": "content-factory-oauth",
        "platform": platform,
        "status": status,
        "language": language,
        "message": message,
        "platform_channel_id": platform_channel_id,
    }
    body_text = (
        "Connected — you can close this window."
        if status == "success"
        else (message or "Something went wrong.")
    )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{platform.capitalize()} connection</title></head>
<body style="font-family: system-ui, sans-serif; padding: 2rem; color: #222;">
<p>{body_text}</p>
<script>
  (function () {{
    var payload = {json.dumps(payload)};
    var targetOrigin = {json.dumps(settings.frontend_base_url)};
    if (window.opener) {{
      try {{ window.opener.postMessage(payload, targetOrigin); }} catch (e) {{}}
      window.close();
    }}
  }})();
</script>
</body></html>"""
    return HTMLResponse(content=html)
