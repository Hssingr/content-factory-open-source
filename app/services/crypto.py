import logging

from cryptography.fernet import Fernet, InvalidToken

from app.config import settings

logger = logging.getLogger(__name__)

_fernet: Fernet | None = None


def _get_fernet() -> Fernet:
    global _fernet
    if _fernet is None:
        if not settings.fernet_key:
            raise RuntimeError("FERNET_KEY is not set — generate one with: python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\"")
        _fernet = Fernet(settings.fernet_key.encode())
    return _fernet


def encrypt(plaintext: str) -> str:
    return _get_fernet().encrypt(plaintext.encode()).decode()


def decrypt(ciphertext: str, ttl: int | None = None) -> str:
    """Decrypt a Fernet token.

    ``ttl`` (seconds) rejects a token whose embedded Fernet timestamp is
    older than that window — used for short-lived OAuth ``state`` tokens
    (app.services.oauth_state), never for at-rest credential storage, which
    passes no ttl and must never expire.
    """
    try:
        return _get_fernet().decrypt(ciphertext.encode(), ttl=ttl).decode()
    except InvalidToken as exc:
        logger.error("Failed to decrypt credential — token may be corrupted, expired, or key mismatch")
        raise ValueError("Credential decryption failed") from exc
