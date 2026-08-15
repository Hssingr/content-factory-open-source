"""Dependency-free image model registry shared by configuration and clients."""

from typing import Literal

ModelKey = Literal[
    "schnell", "dev", "pro_1_1", "pro_1_1_ultra", "flux_2_pro",
    "seedream_4_5", "flux_2_flash", "seedream_5_lite", "gpt_image_2_medium",
    "seedream_5_pro", "seedream_5_pro_edit", "nano_banana_2_edit",
]
SizeMode = Literal["image_size", "aspect_ratio", "named_preset"]
SafetyMode = Literal["enable_safety_checker", "safety_tolerance", "both"]


def _model(endpoint: str, *, size_mode: SizeMode = "image_size", **values) -> dict:
    return {
        "endpoint": endpoint,
        "size_mode": size_mode,
        "supports_steps": False,
        "default_steps": None,
        "supports_guidance": False,
        "default_guidance": None,
        "supports_seed": True,
        "safety_mode": "enable_safety_checker",
        "output_formats": ("jpeg", "png"),
        "supports_reference": False,
        **values,
    }


MODEL_CAPABILITIES: dict[ModelKey, dict] = {
    "schnell": _model("fal-ai/flux-1/schnell", supports_steps=True, default_steps=8),
    "dev": _model(
        "fal-ai/flux/dev", supports_steps=True, default_steps=28,
        supports_guidance=True, default_guidance=3.5,
    ),
    "pro_1_1": _model(
        "fal-ai/flux-pro/v1.1", supports_steps=True, default_steps=28,
        supports_guidance=True, default_guidance=3.5,
        safety_mode="safety_tolerance", max_side=1440,
    ),
    "pro_1_1_ultra": _model(
        "fal-ai/flux-pro/v1.1-ultra", size_mode="aspect_ratio",
        safety_mode="safety_tolerance",
    ),
    "flux_2_pro": _model("fal-ai/flux-2-pro", safety_mode="both"),
    "seedream_4_5": _model(
        "fal-ai/bytedance/seedream/v4.5/text-to-image",
        size_mode="named_preset", output_formats=(), flat_price_usd=0.040,
    ),
    "flux_2_flash": _model(
        "fal-ai/flux-2/flash", supports_guidance=True, default_guidance=2.5,
    ),
    "seedream_5_lite": _model(
        "bytedance/seedream/v5/lite/text-to-image",
        size_mode="named_preset", supports_seed=False, output_formats=(),
    ),
    "gpt_image_2_medium": _model(
        "fal-ai/gpt-image-2", supports_seed=False, quality="medium",
        safety_mode=None,
    ),
    "seedream_5_pro": _model(
        "bytedance/seedream/v5/pro/text-to-image",
        size_mode="named_preset", supports_seed=False,
    ),
    "seedream_5_pro_edit": _model(
        "bytedance/seedream/v5/pro/edit", size_mode="named_preset",
        supports_seed=False, supports_reference=True, requires_reference=True,
        reference_field="image_urls",
    ),
    "nano_banana_2_edit": _model(
        "fal-ai/nano-banana-2/edit", size_mode="aspect_ratio",
        supports_reference=True, requires_reference=True,
        reference_field="image_urls", safety_mode="safety_tolerance",
        flat_price_usd=0.080,
    ),
}

MODEL_ALIASES: dict[str, ModelKey] = {
    "flux_schnell": "schnell",
    "flux_dev": "dev",
    "flux_pro_1_1": "pro_1_1",
    "flux_pro_1_1_ultra": "pro_1_1_ultra",
    "flux_2_pro": "flux_2_pro",
    "seedream_4_5": "seedream_4_5",
    "flux_2_flash": "flux_2_flash",
    "seedream_5_lite": "seedream_5_lite",
    "gpt_image_2_medium": "gpt_image_2_medium",
    "seedream_5_pro": "seedream_5_pro",
    "seedream_5_pro_edit": "seedream_5_pro_edit",
    "nano_banana_2_edit": "nano_banana_2_edit",
}


def resolve_model_alias(value: str) -> ModelKey:
    try:
        return MODEL_ALIASES[value]
    except KeyError as exc:
        raise ValueError(f"Unknown image model binding: {value!r}") from exc
