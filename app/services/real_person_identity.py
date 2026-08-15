"""Resolve trustworthy real-person reference-image candidates."""

from __future__ import annotations

import logging
import unicodedata
from dataclasses import dataclass

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

_GOOGLE_KG_URL = "https://kgsearch.googleapis.com/v1/entities:search"
_WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"
_COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
_HTTP_TIMEOUT = 12.0
_USER_AGENT = (
    "ContentFactoryIdentityBot/1.0 "
    "(https://github.com/Hssingr/content-factory) httpx"
)


def identity_request_headers(*, google_api_key: str = "") -> dict[str, str]:
    """Shared identification headers for identity APIs and image downloads."""
    headers = {"User-Agent": _USER_AGENT, "Api-User-Agent": _USER_AGENT}
    if google_api_key:
        headers["X-Goog-Api-Key"] = google_api_key
    return headers


@dataclass(frozen=True)
class ReferenceCandidate:
    image_url: str
    source: str
    entity_id: str
    source_page_url: str = ""
    license_url: str = ""


@dataclass(frozen=True)
class ResolutionOutcome:
    candidates: tuple[ReferenceCandidate, ...] = ()
    known_real_person: bool = False


def _normalized_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _get_json(url: str, *, params: dict, headers: dict | None = None) -> dict:
    request_headers = identity_request_headers()
    request_headers.update(headers or {})
    response = httpx.get(
        url, params=params, timeout=_HTTP_TIMEOUT, follow_redirects=True,
        headers=request_headers,
    )
    response.raise_for_status()
    return response.json()


def resolve_google_person_identity(name: str) -> tuple[ReferenceCandidate | None, bool]:
    if not settings.google_knowledge_graph_api_key:
        return None, False
    try:
        payload = _get_json(
            _GOOGLE_KG_URL,
            params={"query": name, "types": "Person", "limit": 5},
            # Never put credentials in the URL: httpx logs request URLs.
            headers=identity_request_headers(
                google_api_key=settings.google_knowledge_graph_api_key,
            ),
        )
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        logger.warning("GOOGLE_KG_PERSON_LOOKUP_FAILED name=%r error=%s", name, exc)
        return None, False

    exact = []
    for item in payload.get("itemListElement") or []:
        entity = item.get("result") or {}
        entity_types = entity.get("@type") or []
        if isinstance(entity_types, str):
            entity_types = [entity_types]
        if "Person" in entity_types and _normalized_name(entity.get("name", "")) == _normalized_name(name):
            exact.append(entity)
    if len(exact) != 1:
        logger.info(
            "GOOGLE_KG_PERSON_NOT_ACCEPTED name=%r reason=%s exact_matches=%s",
            name, "no_exact_person" if not exact else "ambiguous_exact_person", len(exact),
        )
        return None, bool(exact)
    entity = exact[0]
    image = entity.get("image") or {}
    image_url = str(image.get("contentUrl") or "")
    if not image_url.startswith("https://"):
        logger.info(
            "GOOGLE_KG_PERSON_NOT_ACCEPTED name=%r reason=no_https_image entity=%s",
            name, entity.get("@id") or "",
        )
        return None, True
    logger.info(
        "GOOGLE_KG_PERSON_CANDIDATE name=%r entity=%s image_available=true",
        name, entity.get("@id") or "",
    )
    return ReferenceCandidate(
        image_url=image_url,
        source="google_knowledge_graph",
        entity_id=str(entity.get("@id") or ""),
        source_page_url=str(image.get("url") or (entity.get("detailedDescription") or {}).get("url") or ""),
        license_url=str(image.get("license") or ""),
    ), True


def resolve_wikimedia_person_identity(name: str) -> tuple[ReferenceCandidate | None, bool]:
    try:
        search_payload = _get_json(_WIKIDATA_API_URL, params={
            "action": "wbsearchentities", "search": name, "language": "en",
            "uselang": "en", "type": "item", "limit": 8, "format": "json",
        })
        exact = [
            item for item in search_payload.get("search") or []
            if _normalized_name(item.get("label", "")) == _normalized_name(name)
        ]
        if not exact:
            return None, False
        entity_ids = [str(item.get("id") or "") for item in exact if item.get("id")]
        entity_payload = _get_json(_WIKIDATA_API_URL, params={
            "action": "wbgetentities", "ids": "|".join(entity_ids),
            "props": "claims|sitelinks", "format": "json",
        })
        entities = entity_payload.get("entities") or {}
        humans = []
        for entity_id in entity_ids:
            entity = entities.get(entity_id) or {}
            instance_ids = {
                statement.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id")
                for statement in (entity.get("claims") or {}).get("P31") or []
            }
            if "Q5" in instance_ids:
                humans.append((entity_id, entity))
        if len(humans) != 1:
            logger.info(
                "WIKIDATA_PERSON_NOT_ACCEPTED name=%r reason=%s human_matches=%s",
                name, "no_exact_human" if not humans else "ambiguous_exact_human", len(humans),
            )
            return None, bool(humans)
        entity_id, entity = humans[0]
        claims = entity.get("claims") or {}
        image_claims = claims.get("P18") or []
        if not image_claims:
            return None, True
        filename = image_claims[0].get("mainsnak", {}).get("datavalue", {}).get("value")
        if not isinstance(filename, str) or not filename.strip():
            return None, True
        commons_payload = _get_json(_COMMONS_API_URL, params={
            "action": "query", "titles": f"File:{filename}", "prop": "imageinfo",
            "iiprop": "url|mime|extmetadata", "format": "json",
        })
        pages = (commons_payload.get("query") or {}).get("pages") or {}
        image_info = next(iter(pages.values()), {}).get("imageinfo") or []
        if not image_info:
            return None, True
        info = image_info[0]
        image_url = str(info.get("url") or "")
        if not image_url.startswith("https://"):
            return None, True
        metadata = info.get("extmetadata") or {}
        return ReferenceCandidate(
            image_url=image_url,
            source="wikimedia_commons",
            entity_id=entity_id,
            source_page_url=str(info.get("descriptionurl") or ""),
            license_url=str((metadata.get("LicenseUrl") or {}).get("value") or ""),
        ), True
    except (httpx.HTTPError, ValueError, TypeError, StopIteration) as exc:
        logger.warning("WIKIMEDIA_PERSON_LOOKUP_FAILED name=%r error=%s", name, exc)
        return None, False


def resolve_real_person_identity(name: str) -> ResolutionOutcome:
    """Return Google then Wikimedia candidates and whether the name is a verified human."""
    google, google_known = resolve_google_person_identity(name)
    if google:
        return ResolutionOutcome((google,), True)
    wikimedia, wikimedia_known = resolve_wikimedia_person_identity(name)
    candidates = (wikimedia,) if wikimedia else ()
    return ResolutionOutcome(candidates, google_known or wikimedia_known)
