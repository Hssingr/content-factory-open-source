"""Shared, provider-agnostic OAuth ``state`` parameter signing.

Every OAuth "Connect <platform>" flow (TikTok now; Facebook/YouTube in later
roadmap phases — see
code_report/agent7_publisher_and_credential_verification_roadmap.md) needs to
carry which ``(channel_id, language, platform)`` a redirect belongs to
through a provider's authorize/callback hop, without trusting the callback
request alone to prove that (the request comes from the provider's server,
not our own frontend, so there's no session/auth header to check it against).

Reuses the existing Fernet key (``app.services.crypto``) rather than a
second signing secret. The ``ttl`` on decrypt is what makes this safe to
hand to a browser and back: an intercepted or replayed state token stops
working once it expires, unlike a plain signed-but-unbounded token.
"""

import json
import logging
import uuid

from app.services import crypto

logger = logging.getLogger(__name__)

# Generous enough for a human to actually complete a provider's consent
# screen (including a slow "which account?" picker), short enough that a
# leaked/replayed state token is useless within minutes.
DEFAULT_TTL_SECONDS = 600


def build_state(channel_id: uuid.UUID, language: str, platform: str) -> str:
    payload = {"channel_id": str(channel_id), "language": language, "platform": platform}
    return crypto.encrypt(json.dumps(payload))


def parse_state(token: str, ttl: int = DEFAULT_TTL_SECONDS) -> dict | None:
    """Decrypt and validate a state token.

    Returns ``None`` (never raises) on any failure — expired, tampered,
    truncated, or malformed — so every callback caller can treat every
    failure mode identically (redirect back with one generic error) rather
    than distinguishing "expired" from "corrupted" for a value the operator
    never directly controls.
    """
    try:
        payload = json.loads(crypto.decrypt(token, ttl=ttl))
    except (ValueError, json.JSONDecodeError) as exc:
        logger.warning("OAUTH_STATE_INVALID error=%s", exc)
        return None
    if (
        not isinstance(payload, dict)
        or not payload.get("channel_id")
        or not payload.get("language")
        or not payload.get("platform")
    ):
        logger.warning("OAUTH_STATE_MALFORMED payload=%r", payload)
        return None
    return payload
