"""Canonical recurring-character reference generation for Agent 4."""

from __future__ import annotations

import hashlib
import io
import logging
import re
import shutil
import unicodedata
from pathlib import Path

import httpx
from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Content
from app.services.flux_client import generate_beat_image
from app.services.image_model_registry import MODEL_CAPABILITIES, resolve_model_alias
from app.services.story_blueprint_resolution import (
    resolve_effective_story_blueprint,
    resolve_story_blueprint_content,
)
from app.services.real_person_identity import (
    ReferenceCandidate,
    identity_request_headers,
    resolve_google_person_identity,
    resolve_wikimedia_person_identity,
)

logger = logging.getLogger(__name__)
_REFERENCE_DOWNLOAD_TIMEOUT = 20.0
_MAX_REFERENCE_BYTES = 15 * 1024 * 1024


def _character_key(name: str) -> str:
    normalized = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", normalized.lower()).strip("-") or "character"
    digest = hashlib.sha256(name.casefold().encode()).hexdigest()[:8]
    return f"{slug[:48]}-{digest}"


def build_neutral_reference_prompt(character: dict) -> str:
    """Describe persistent identity only, excluding story wardrobe/state."""
    identity_fields = (
        "apparent_age_band", "build", "hair_color", "hair_length", "hair_style",
        "facial_hair", "distinguishing_facial_features",
    )
    details = [str(character.get(field) or "").strip() for field in identity_fields]
    details = [detail for detail in details if detail and detail.lower() != "none"]
    return (
        "Neutral character identity reference portrait, front-facing three-quarter body, "
        f"{', '.join(details)}, neutral expression, plain fitted unbranded gray clothing, "
        "plain light-gray studio background, even soft daylight, accurate facial geometry, "
        "natural skin texture, no story-specific wardrobe, no costume, no props, no action, "
        "no injury, no dramatic emotion, no text, no watermark"
    )


def _reference_generation_model() -> str:
    for binding in (
        settings.image_model_high,
        settings.image_model_default,
        settings.image_model_cheap,
    ):
        if not binding:
            continue
        model_key = resolve_model_alias(binding)
        if not MODEL_CAPABILITIES[model_key].get("requires_reference", False):
            return model_key
    raise ValueError("No bound text-to-image model can generate character references")


def _download_reference_candidate(candidate: ReferenceCandidate, target: Path) -> bool:
    """Download, decode, and normalize a trusted source image to local JPEG."""
    try:
        response = httpx.get(
            candidate.image_url,
            timeout=_REFERENCE_DOWNLOAD_TIMEOUT,
            follow_redirects=True,
            headers=identity_request_headers(),
        )
        response.raise_for_status()
        if len(response.content) > _MAX_REFERENCE_BYTES:
            raise ValueError("reference image exceeds 15 MiB limit")
        with Image.open(io.BytesIO(response.content)) as source:
            source.load()
            image = source.convert("RGB")
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            target.parent.mkdir(parents=True, exist_ok=True)
            image.save(target, format="JPEG", quality=92, optimize=True)
        return True
    except (httpx.HTTPError, UnidentifiedImageError, OSError, ValueError) as exc:
        logger.warning(
            "REAL_PERSON_REFERENCE_DOWNLOAD_FAILED source=%s entity=%s url=%s error=%s",
            candidate.source, candidate.entity_id, candidate.image_url, exc,
        )
        return False


def _resolve_and_store_real_person(name: str, target: Path) -> tuple[ReferenceCandidate | None, bool]:
    """Try Google first, then Wikimedia; return whether a real human was resolved."""
    known_real_person = False
    google, google_known = resolve_google_person_identity(name)
    known_real_person |= google_known
    if google and _download_reference_candidate(google, target):
        return google, True
    wikimedia, wikimedia_known = resolve_wikimedia_person_identity(name)
    known_real_person |= wikimedia_known
    if wikimedia and _download_reference_candidate(wikimedia, target):
        return wikimedia, True
    return None, known_real_person


def ensure_character_references(content: Content, db: Session) -> dict:
    """Idempotently generate and persist one neutral reference per character."""
    blueprint = resolve_effective_story_blueprint(content, db)
    characters = blueprint.get("character_descriptors") or []
    if not characters or not settings.image_routing_enabled or not settings.image_model_identity:
        return blueprint

    owner = resolve_story_blueprint_content(content, db)
    owner_id = str(owner.id)
    character_dir = Path(settings.media_path) / "cache" / owner_id / "characters"
    model_key: str | None = None
    updated_characters: list = []
    changed = False

    for raw_character in characters:
        if not isinstance(raw_character, dict) or not str(raw_character.get("name") or "").strip():
            updated_characters.append(raw_character)
            continue
        character = dict(raw_character)
        key = _character_key(str(character["name"]).strip())
        relative_path = f"cache/{owner_id}/characters/{key}.jpg"
        target = Path(settings.media_path) / relative_path
        recorded = str(character.get("reference_image") or "")
        recorded_path = Path(settings.media_path) / recorded if recorded else None
        existing_path = recorded_path if recorded_path and recorded_path.is_file() else None
        if existing_path and character.get("reference_image_source"):
            updated_characters.append(character)
            continue
        if existing_path:
            # Phase 2 references had no provenance. Resolve them exactly once so
            # a generated likeness of a known person can be replaced in place.
            candidate, known_real_person = _resolve_and_store_real_person(
                str(character["name"]).strip(), target,
            )
            if candidate:
                character.update({
                    "reference_image": relative_path,
                    "reference_image_source": candidate.source,
                    "reference_verified_real_person": True,
                    "reference_identity_entity_id": candidate.entity_id,
                    "reference_source_page_url": candidate.source_page_url,
                    "reference_license_url": candidate.license_url,
                })
            else:
                character.update({
                    "reference_image_source": (
                        "generated_real_person_fallback"
                        if known_real_person else "generated_character"
                    ),
                    "reference_verified_real_person": False,
                })
            updated_characters.append(character)
            changed = True
            continue
        if not target.is_file():
            candidate, known_real_person = _resolve_and_store_real_person(
                str(character["name"]).strip(), target,
            )
            if candidate:
                character.update({
                    "reference_image_source": candidate.source,
                    "reference_verified_real_person": True,
                    "reference_identity_entity_id": candidate.entity_id,
                    "reference_source_page_url": candidate.source_page_url,
                    "reference_license_url": candidate.license_url,
                })
            else:
                model_key = model_key or _reference_generation_model()
                generated = generate_beat_image(
                    build_neutral_reference_prompt(character),
                    0,
                    owner_id,
                    environment="other",
                    cache_key_extra=f"character_reference:{key}",
                    model_key=model_key,
                    width=1024,
                    height=1024,
                    allow_safe_fallback=False,
                    allow_prompt_fallback=False,
                )
                if not generated:
                    logger.error(
                        "CHARACTER_REFERENCE_FAILED content=%s character=%s model=%s",
                        owner_id, character["name"], model_key,
                    )
                    updated_characters.append(character)
                    continue
                source = Path(settings.media_path) / generated
                character_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                character.update({
                    "reference_image_source": (
                        "generated_real_person_fallback"
                        if known_real_person else "generated_character"
                    ),
                    "reference_verified_real_person": False,
                    "reference_generation_model": model_key,
                })
        elif not character.get("reference_image_source"):
            character["reference_image_source"] = "generated_character_legacy"
            character["reference_verified_real_person"] = False
        character["reference_image"] = relative_path
        updated_characters.append(character)
        changed = True
        logger.info(
            "CHARACTER_REFERENCE_READY content=%s character=%s source=%s path=%s",
            owner_id, character["name"],
            character.get("reference_image_source"), relative_path,
        )

    if changed:
        owner.story_blueprint = {**blueprint, "character_descriptors": updated_characters}
        db.flush()
        return owner.story_blueprint
    return blueprint
