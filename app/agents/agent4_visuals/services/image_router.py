"""Agent 4 — capability-based visual source/model router (Phase 14.6 foundation).

This module owns the *decision* of which image source/model a beat should use
(reuse / stock / Schnell / Dev / Pro-family). It does not call fal.ai itself
— `flux_generator.py` remains the only direct `fal_client` integration point
(CLAUDE.md §27.1/§7.1-style boundary: provider calls stay behind one wrapper).

Routing contract:
  - `image_routing_enabled` is the global kill switch.
  - Model choice is controlled exclusively by the CHEAP/DEFAULT/HIGH/IDENTITY
    tier bindings.
  - Stock is reserved, never selected — no stock provider exists yet.

See `code_report/phase_14_5_model_routing_feasibility.md` for the research
this design is based on, and `code_report/phase_14_6_unified_visual_router.md`
for this phase's own report.

The model-capability table and fal.ai payload/cache-key construction
(`MODEL_CAPABILITIES`, `ModelKey`, `SizeMode`, `SafetyMode`,
`build_fal_payload()`, `build_cache_key_material()`) moved to the shared
`app.services.flux_client` module (Agent 6 roadmap, Phase A,
`code_report/agent6_metadata_roadmap.md`) — they are provider-integration
details `_call_fal()` itself depends on, not beat-routing decisions, and a
second agent (Agent 6) needed them without importing this package. Re-exported
below so every existing caller of `image_router.MODEL_CAPABILITIES` /
`image_router.build_fal_payload` / `image_router.build_cache_key_material` /
`image_router.ModelKey` is unaffected.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Literal

from app.services.flux_client import (
    MODEL_CAPABILITIES,
    ModelKey,
    SafetyMode,
    SizeMode,
    build_cache_key_material,
    build_fal_payload,
)
from app.services.image_model_registry import MODEL_ALIASES, resolve_model_alias

logger = logging.getLogger(__name__)

RouteSource = Literal["reuse", "stock", "generated", "fallback"]
ComplexityTier = Literal["cheap", "default", "high"]

__all__ = [
    "MODEL_CAPABILITIES",
    "ModelKey",
    "SafetyMode",
    "SizeMode",
    "build_cache_key_material",
    "build_fal_payload",
    "RouteSource",
    "ImageRoute",
    "select_route",
    "resolve_tier_binding",
    "classify_visual_complexity",
    "score_visual_complexity_facts",
]

TIER_BINDING_ALIASES = MODEL_ALIASES

def resolve_tier_binding(binding: str) -> ModelKey | None:
    return resolve_model_alias(binding.strip()) if binding and binding.strip() else None

_SPATIAL_POINTS = {"none": 0, "simple": 1, "precise": 2}
_ACTION_POINTS = {"none": 0, "simple": 1, "complex": 2}
_RENDER_RISKS = {
    "hands", "face_in_focus", "crowd", "reflection", "counted_objects",
    "unusual_pose", "transparent_material",
}
_FACT_FIELDS = (
    "subject_count", "subjects_must_differ", "spatial_constraint",
    "physical_action", "render_risk",
)
_WARNED_INVALID_FACTS: set[tuple[str, str]] = set()
_WARNED_INVALID_FACTS_LOCK = threading.Lock()


@dataclass(frozen=True)
class ImageRoute:
    """The router's decision for one `ImageRequest` — model/source only, no payload."""

    model_key: ModelKey | None     # None when source="reuse" or "stock" (no generation needed)
    source: RouteSource
    reason: str
    complexity_tier: ComplexityTier = "cheap"
    identity_required: bool = False
    complexity_score: int = 0
    complexity_facts: dict | None = None
    complexity_contributions: dict | None = None


def _warn_invalid_fact_once(content_id: str, field: str) -> None:
    key = (str(content_id), field)
    with _WARNED_INVALID_FACTS_LOCK:
        if key in _WARNED_INVALID_FACTS:
            return
        _WARNED_INVALID_FACTS.add(key)
    logger.warning(
        "IMAGE_COMPLEXITY_FACT_INVALID content=%s field=%s action=contributes_zero",
        content_id, field,
    )


def score_visual_complexity_facts(beat: dict, content_id: str = "") -> tuple[int, dict, dict]:
    """Normalize Claude's image facts and return score/facts/contributions.

    Every malformed or missing value fails cheap (zero points). Warnings are
    deduplicated by content and field so one damaged storyboard cannot flood logs.
    """
    if not isinstance(beat, dict):
        beat = {}
    facts: dict = {}
    contributions: dict = {}

    value = beat.get("subject_count")
    valid = isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 5
    if not valid:
        _warn_invalid_fact_once(content_id, "subject_count")
        value = 0
    facts["subject_count"] = value
    contributions["subject_count"] = int(value >= 2)

    value = beat.get("subjects_must_differ")
    if not isinstance(value, bool):
        _warn_invalid_fact_once(content_id, "subjects_must_differ")
        value = False
    facts["subjects_must_differ"] = value
    contributions["subjects_must_differ"] = int(value)

    value = beat.get("spatial_constraint")
    if value not in _SPATIAL_POINTS:
        _warn_invalid_fact_once(content_id, "spatial_constraint")
        value = "none"
    facts["spatial_constraint"] = value
    contributions["spatial_constraint"] = _SPATIAL_POINTS[value]

    value = beat.get("physical_action")
    if value not in _ACTION_POINTS:
        _warn_invalid_fact_once(content_id, "physical_action")
        value = "none"
    facts["physical_action"] = value
    contributions["physical_action"] = _ACTION_POINTS[value]

    raw_risks = beat.get("render_risk")
    if not isinstance(raw_risks, list) or any(risk not in _RENDER_RISKS for risk in raw_risks):
        _warn_invalid_fact_once(content_id, "render_risk")
        risks: list[str] = []
    else:
        risks = list(dict.fromkeys(raw_risks))
    facts["render_risk"] = risks
    # `counted_objects` and subject_count>=2 describe the same underlying
    # burden. Persist both facts for auditability, but never buy the same tier
    # points twice.
    scored_risks = [
        risk for risk in risks
        if not (risk == "counted_objects" and facts["subject_count"] >= 2)
    ]
    contributions["render_risk"] = min(len(scored_risks), 2)

    return sum(contributions.values()), facts, contributions


def classify_visual_complexity(
    beat: dict,
    content_id: str = "",
    *,
    default_threshold: int = 2,
    high_threshold: int = 4,
) -> ComplexityTier:
    score, _facts, _contributions = score_visual_complexity_facts(beat, content_id)
    if score >= high_threshold:
        return "high"
    if score >= default_threshold:
        return "default"
    return "cheap"


def _apply_tier_floor(tier: ComplexityTier, floor: ComplexityTier) -> ComplexityTier:
    order = {"cheap": 0, "default": 1, "high": 2}
    return floor if order[floor] > order[tier] else tier


def select_route(
    beat: dict,
    content_id: str,
    *,
    routing_enabled: bool = False,
    cheap_binding: str = "flux_schnell",
    default_binding: str = "flux_dev",
    high_binding: str = "",
    identity_binding: str = "",
    default_threshold: int = 2,
    high_threshold: int = 4,
    cover_frame_floor: ComplexityTier = "default",
) -> ImageRoute:
    """Decide which model/source a beat's image generation should use.

    Tier bindings are the sole model-selection controls.
    """
    beat_order = beat.get("beat_order", beat.get("section_order", 0))
    cheap_model = resolve_tier_binding(cheap_binding)
    if cheap_model is None:
        raise ValueError("IMAGE_MODEL_CHEAP must be bound")

    score, facts, contributions = score_visual_complexity_facts(beat, content_id)
    complexity: ComplexityTier = (
        "high" if score >= high_threshold
        else "default" if score >= default_threshold
        else "cheap"
    )
    floors: list[str] = []
    if int(beat_order) == 0:
        complexity = _apply_tier_floor(complexity, cover_frame_floor)
        floors.append(f"cover_frame_floor={cover_frame_floor}")
    if beat.get("thumbnail_candidate"):
        complexity = _apply_tier_floor(complexity, cover_frame_floor)
        floors.append(f"thumbnail_floor={cover_frame_floor}")
    fact_reason = ",".join(f"{key}={value}" for key, value in contributions.items() if value)
    reason_detail = f"score={score}" + (f":{fact_reason}" if fact_reason else "")
    if floors:
        reason_detail += ":" + ",".join(floors)

    media_url = str(beat.get("media_url") or "")
    if media_url.startswith("cache/"):
        route = ImageRoute(None, "reuse", f"beat_already_has_local_media:{reason_detail}",
                           complexity, False, score, facts, contributions)
        logger.info(
            "IMAGE_ROUTE_SELECTED content=%s beat=%s model=%s source=%s reason=%s",
            content_id, beat_order, route.model_key, route.source, route.reason,
        )
        return route

    media_strategy = beat.get("media_strategy", "flux_generated")
    if media_strategy not in ("flux_generated", "remotion_text_card"):
        # Stock or any other reserved strategy: no real provider exists yet.
        # _build_beat_section() already overrides stock to flux_generated
        # before beats reach this point, so this branch is defensive/reserved.
        logger.info(
            "IMAGE_ROUTE_FALLBACK content=%s beat=%s reason=stock_disabled_use_cheap",
            content_id, beat_order,
        )
        route = ImageRoute(cheap_model, "generated", f"stock_disabled_fallback_cheap:{reason_detail}",
                           complexity, False, score, facts, contributions)
        logger.info(
            "IMAGE_ROUTE_SELECTED content=%s beat=%s model=%s source=%s reason=%s",
            content_id, beat_order, route.model_key, route.source, route.reason,
        )
        return route

    if not routing_enabled:
        route = ImageRoute(cheap_model, "generated", f"routing_disabled_cheap:{reason_detail}",
                           complexity, False, score, facts, contributions)
        logger.info(
            "IMAGE_ROUTE_SELECTED content=%s beat=%s model=%s source=%s reason=%s",
            content_id, beat_order, route.model_key, route.source, route.reason,
        )
        return route

    identity_model = resolve_tier_binding(identity_binding)
    high_model = resolve_tier_binding(high_binding)
    default_model = resolve_tier_binding(default_binding)
    has_reference = bool(beat.get("character_reference_images"))
    if has_reference and identity_model:
        route = ImageRoute(
            identity_model, "generated", f"identity_reference_available:{reason_detail}",
            complexity, True, score, facts, contributions,
        )
    elif complexity == "high" and high_model:
        route = ImageRoute(high_model, "generated", f"fact_score_high:{reason_detail}", complexity, False, score, facts, contributions)
    elif complexity in {"default", "high"} and default_model:
        route = ImageRoute(default_model, "generated", f"fact_score_default:{reason_detail}", complexity, False, score, facts, contributions)
    else:
        route = ImageRoute(cheap_model, "generated", f"fact_score_cheap:{reason_detail}", complexity, False, score, facts, contributions)

    logger.info(
        "IMAGE_ROUTE_SELECTED content=%s beat=%s model=%s source=%s reason=%s",
        content_id, beat_order, route.model_key, route.source, route.reason,
    )
    return route
