"""Agent 4 provider wrapper for fal.ai Flux image generation.

The raw fal.ai HTTP call site (`_call_fal()`) and the generic 3-tier cascade
wrapper (`generate_beat_image()`) moved to the shared `app.services.flux_client`
module (Agent 6 roadmap, Phase A, `code_report/agent6_metadata_roadmap.md`) so
a second agent can reuse them without importing this package — re-imported
below (aliased to their original names) so every function in this file that
still calls them needs zero changes. `app.services.flux_client` remains the
only allowed direct `fal_client` integration point in the whole codebase;
nothing in this file talks to `fal_client` directly anymore.

Flux Schnell image generator — one image per storyboard beat via fal.ai.

Each beat's ``flux_prompt`` (written by Claude in the storyboard pass) is sent to
``fal-ai/flux-1/schnell`` on fal.ai. The response contains a CDN image URL which is
downloaded and saved as a JPEG under ``{media_path}/cache/{content_id}/`` using a
SHA-256(prompt)[:24] filename so identical prompts within the same content item reuse
cached images without re-calling fal.ai.

On total failure (cascade + one safe retry with a fresh cache key), the beat's
``media_url`` is left empty and ``fill_failed_beats_from_neighbors()`` reuses the
nearest neighbouring beat's image — subtitles-only rendering (audit G-0): no text
card, no on-screen text of any kind; a repeated neighbouring image is strictly
better. A content item where NO beat generated at all keeps empty media_urls and
is stopped by Agent 5's missing-media blocker (fail loud, never render black).

Every successfully generated image also passes the unified image health gate
(``_ensure_beat_image_healthy()``): near-black, baked-in letterbox, and
off-aspect dimensions are detected via ``media_validation``'s own detectors,
then healed with a bounded two-attempt ladder — a corrective-clause reroll,
then a deterministic prompt rewrite (visual_intent + composition variation +
both corrective clauses) — before neighbor-fill becomes the rare terminal
fallback (explicit operator preference: regenerate with a changed prompt
rather than duplicate a neighbor's image).
"""

import logging
import re
import time
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageStat, UnidentifiedImageError

from app.config import settings
from app.agents.agent4_visuals.services import image_router
from app.agents.agent4_visuals.subagents.storyboard_validator import (
    LOGO_MENTION_WORDS,
    _strip_existing_framing_clause,
    composition_slot_variation,
    has_positive_word_mention,
)
from app.services.flux_client import (
    DEFAULT_MODEL_KEY as _DEFAULT_MODEL_KEY,
    DEFAULT_WIDTH as _DEFAULT_WIDTH,
    DEFAULT_HEIGHT as _DEFAULT_HEIGHT,
    ENV_SAFE_PROMPTS as _ENV_SAFE_PROMPTS,
    ImageContentPolicyViolation,
    generate_beat_image,
)
from app.services.image_model_registry import MODEL_CAPABILITIES, resolve_model_alias

logger = logging.getLogger(__name__)

_INTER_BEAT_SLEEP_SEC = 0.5  # conservative until rate limits confirmed
_PIXEL_HASH_SIZE = 8
# Difference-hash (dHash), not average-hash — upgraded 2026-08-05 (code_report/TODO
# Task 1) after the "Lords of Finance" run (content ce1cd671, 38 stylized-cartoon
# beats) shipped near-identical adjacent image pairs with this dedup mechanism
# already in the tree. Root cause was NOT "exact hash" (there was no byte-exact
# check to begin with) and NOT "path not reached" (the ledger/reroll code was
# correctly wired and ran for every beat) — it was that the old technique
# (average-hash: resize to 8x8, threshold each pixel against the image's own
# mean) is the weakest common perceptual-hash variant, and threshold=3 was
# calibrated for it optimistically. Direct empirical measurement against this
# run's real cached images: the CLOSEST adjacent pair scored aHash distance=10
# (already above the old threshold=3), yet visual inspection showed those two
# images (a mansion exterior at sunset vs. a man on a ship gangway in fog) are
# not remotely similar — aHash's average-brightness-only signal doesn't track
# real compositional similarity for this pipeline's stylized-illustration
# output. dHash (gradient-based: compare each pixel to its right-hand
# neighbor) cleanly separated known-identical images (two beats sharing one
# verbatim recurring-character prompt and thus one cache file: distance=0)
# from every genuinely-different adjacent pair in the same run (all >=25).
# Threshold below is calibrated against that real separation, not guessed.
_PIXEL_HASH_COLLISION_MAX_DISTANCE = 10
CANONICAL_CHARACTER_DESCRIPTOR_KEY = "canonical_character_descriptor_lines"


def canonical_character_descriptor(entry: dict) -> str:
    """Serialize one blueprint descriptor in one immutable field order."""
    if not isinstance(entry, dict):
        return ""
    name = str(entry.get("name") or "").strip()
    # Read compatibility for persisted pre-5.8 blueprints.
    if "description" in entry:
        description = str(entry.get("description") or "").strip()
        age = str(entry.get("age") or "").strip()
        return f"{name}{f', {age}' if age else ''} — {description}" if name and description else ""
    # signature_accessory is the one optional field (214377ac audit finding
    # 2) — an empty accessory degrades to a descriptor line missing that one
    # clause; it never disqualifies the whole descriptor, which would
    # silently disable identity locking for that character entirely.
    fields = {
        key: str(entry.get(key) or "").strip()
        for key in (
            "apparent_age_band", "build", "hair_color", "hair_length", "hair_style",
            "facial_hair", "distinguishing_facial_features", "clothing_garment",
            "clothing_colors",
        )
    }
    if not name or not all(fields.values()):
        return ""
    signature_accessory = str(entry.get("signature_accessory") or "").strip()
    accessory_clause = f"; signature accessory: {signature_accessory}" if signature_accessory else ""
    return (
        f"{name} — apparent age: {fields['apparent_age_band']}; build: {fields['build']}; "
        f"hair: {fields['hair_color']}, {fields['hair_length']}, {fields['hair_style']}; "
        f"facial hair: {fields['facial_hair']}; distinguishing facial features: "
        f"{fields['distinguishing_facial_features']}; clothing: "
        f"{fields['clothing_garment']} in {fields['clothing_colors']}"
        f"{accessory_clause}"
    )

# Luminance gate (operator-confirmed live-canary fix): a real production run
# shipped a beat whose Flux generation was a 100% black JPEG (mean luminance
# 0.0/255) — it passed every existing check, since none of them inspect
# actual pixel content, only file existence/decodability/aspect ratio. This
# floor is the same threshold used to audit that run's cached images (ffprobe
# signalstats YAVG < 24 correlated with visibly black/near-black rendered
# frames once CSS color-grade filters were applied on top).
_LUMINANCE_MEAN_FLOOR = 24.0
_WELL_LIT_REROLL_CLAUSE = (
    "bright well-lit scene, strong visible ambient light source, "
    "no underexposure, no near-black frame"
)
# Corrective clause for the letterbox reroll gate (fix-and-retry, never
# block): a real run shipped Flux generations with black cinematic bars
# baked into the pixels, which the render then displays inside the real
# video frame — double letterboxing that reads as a broken export.
_FULL_BLEED_REROLL_CLAUSE = (
    "full-bleed composition filling the entire frame edge to edge, "
    "no black bars, no letterboxing, no cinematic bars, no borders or "
    "frame around the image"
)

# ── Text-prop detection and sanitization (Phase 14.7, prompt half) ──────────
# Ordinary generated beats (visual_type e.g. "document", "screenshot",
# "b-roll") whose subject is a real-world prop that would naturally carry
# readable text: a document, a missing-person poster, a calendar, a sign, a
# name tag. Image models render such text as illegible gibberish, so Python
# sanitizes the prompt to request a blank/non-legible prop. Under
# subtitles-only rendering (audit G-0) the overlay-derivation half of Phase
# 14.7 is removed — no readable text is ever drawn by Remotion except the
# subtitle track, so the sanitized image simply carries no legible text and
# the narration itself conveys what the prop said.
_TEXT_PROP_KEYWORDS: tuple[str, ...] = (
    "missing person poster", "missing poster", "wanted poster", "poster",
    "case file", "document", "report", "file folder", "calendar",
    "street sign", "sign", "label", "handwritten note", "note", "diary",
    "letter", "newspaper", "article", "phone screen", "text message",
    "phone message", "name tag", "identification card", "id card",
    "license", "headline",
    # Added after an independent review of real output found these exact
    # words in beats that slipped past sanitization (7 of 15 book/ledger/
    # parchment-mentioning beats in one run were uncaught — code_report/
    # 8abd7fea_independent_video_output_review.md, finding 2).
    "book", "ledger", "parchment", "scroll", "manuscript", "notice",
    "notice board", "seal", "wax seal", "checklist", "list", "book cover",
    "cover", "signage", "storefront", "banknote", "bank note", "bill",
    "watermark", "artist credit", "credit line",
)
_TEXT_PROP_FIELDS: tuple[str, ...] = ("flux_prompt", "visual_intent", "motif")

# Word-boundary patterns for the keywords above. Plain substring matching had
# a real false positive: "document" matched inside "documentary photograph" —
# a phrase the storyboard prompt itself recommends — so perfectly valid
# prompts were silently rewritten by the text-prop sanitizer (and kept beats
# were mutated when re-passed through beat building on a segment-level
# retry). \b-anchored search keeps "case file" and "missing person poster"
# matching while "documentary", "signature", "denoted", … no longer trigger.
#
# Plural-aware (live-canary fix, content 3ff882b4): a real production beat's
# original prompt read "...a stack of freshly printed nineteen forties
# newspapers sliding off a printing press conveyor..." — a specific, on-topic,
# well-grounded scene. A strict `\bnewspaper\b` match does NOT match
# "newspapers" (the "s" breaks the trailing word boundary), so
# `derive_text_prop_prompt()`'s reframe-table lookup below silently missed the
# correct, content-specific "newspaper" reframe group and fell through to a
# generic `motif=="document"` fallback instead — replacing the newspaper/
# printing-press scene with an unrelated wax-seal-letter template that Flux
# then rendered as a completely different scene (a smiling figure with a
# sealed parchment letter). Every keyword pattern here (and every ad-hoc
# reframe-table match below) now tolerates an optional trailing "s"/"es" so a
# plural form of any keyword still resolves to its own specific reframe.
@lru_cache(maxsize=256)
def _plural_aware_keyword_pattern(keyword: str) -> "re.Pattern[str]":
    return re.compile(r"\b" + re.escape(keyword) + r"(?:e?s)?\b")


_TEXT_PROP_KEYWORD_PATTERNS: tuple[tuple[str, "re.Pattern[str]"], ...] = tuple(
    (kw, _plural_aware_keyword_pattern(kw)) for kw in _TEXT_PROP_KEYWORDS
)

_META_RULE_FRAGMENT_RE = re.compile(
    r"\b(?:title[ -]?card(?: typography)?|no readable text|legible words?|"
    r"rule phrasing|prompt rule|do not render text)\b",
    re.IGNORECASE,
)
_STYLE_MARKER_RE = re.compile(
    r"\b(?:photorealistic|cinematic realism|cinematic[_ -]cartoon|dark realistic|"
    r"vintage film|digital art|oil painting|watercolor|anime|illustration)\b",
    re.IGNORECASE,
)
_STYLE_CONTINUATION_RE = re.compile(
    r"\b(?:outlines?|color fills?|stylized|palette|grain|render|lighting|sharp focus)\b",
    re.IGNORECASE,
)


def _style_anchor_chunks(prompt: str) -> list[str]:
    """Return the leading configured style clause without paraphrasing it."""
    chunks = [chunk.strip() for chunk in str(prompt or "").split(",") if chunk.strip()]
    style_chunks: list[str] = []
    collecting = False
    for chunk in chunks:
        if _META_RULE_FRAGMENT_RE.search(chunk):
            continue
        if _STYLE_MARKER_RE.search(chunk):
            collecting = True
        elif collecting and not _STYLE_CONTINUATION_RE.search(chunk):
            break
        if collecting:
            style_chunks.append(chunk)
    return style_chunks


def preserve_character_descriptor_lines(beat: dict, prompt: str) -> str:
    """Insert stored canonical descriptor lines verbatim after the style prefix."""
    lines = [
        str(line).strip() for line in beat.get(CANONICAL_CHARACTER_DESCRIPTOR_KEY, [])
        if str(line).strip()
    ]
    if not lines:
        return prompt
    remainder = str(prompt or "").strip(" ,")
    for line in lines:
        remainder = remainder.replace(line, "").strip(" ,")
    style_chunks = _style_anchor_chunks(remainder)
    if not style_chunks:
        style_chunks = _style_anchor_chunks(str(beat.get("flux_prompt") or ""))
    style_anchor = ", ".join(style_chunks)
    if style_anchor and remainder.startswith(style_anchor):
        remainder = remainder[len(style_anchor):].strip(" ,")
    parts = [part for part in (style_anchor, *lines, remainder) if part]
    return ", ".join(parts)

# Applied to EVERY generated beat, not just text-prop beats (independent
# review of real output found a stray "2024." watermark-style mark baked
# into an ordinary portrait/window beat with no document/sign/poster subject
# — code_report/8abd7fea_independent_video_output_review.md, finding 3).
# Flux models occasionally bake in stock-photo-style watermarks, signatures,
# or date stamps regardless of subject; this is the same one-clause-append
# pattern already proven safe for text props, just applied unconditionally.
#
# "no logos" is split out from the always-safe base (214377ac audit finding
# 6a): a real run's beat 0 requested "a bird-logo-shaped wall panel" (a
# legitimate, on-topic subject — Twitter's real HQ signage) and then had
# "no logos" appended onto the SAME prompt, a direct self-contradiction.
# `build_no_artifact_clause()` below drops the logo sub-clause whenever the
# prompt genuinely requests a logo/brand-mark/emblem anywhere (see
# `_is_primary_subject_logo()`'s docstring for why this is a whole-prompt
# check, not a primary-subject-window one); every other beat gets the
# exact, byte-identical clause this constant always produced.
_NO_ARTIFACT_CLAUSE_BASE = "no watermark, no signature, no visible date or timestamp"
_NO_LOGOS_CLAUSE = "no logos"
UNIVERSAL_NO_ARTIFACT_CLAUSE = f"{_NO_ARTIFACT_CLAUSE_BASE}, {_NO_LOGOS_CLAUSE}"

# Task 2a (code_report/TODO, 2026-08-05): a text-bearing keyword merely
# PRESENT somewhere in the scene ("...a market scene, newspapers stacked on
# a nearby cart...") used to trigger the same full material-texture reframe
# as a keyword that IS the prompt's own primary subject — discarding a
# perfectly fine background/context prompt for no reason. A keyword counts
# as the primary subject only when a structured field already says so
# (visual_type/motif == "document") or it falls within the first
# _PRIMARY_SUBJECT_WINDOW_WORDS of the prompt body — where every real
# storyboard prompt's own "of a/an/the <subject>" clause sits (e.g.
# "cinematic cartoon illustration of a rough hand-carved mine tunnel
# entrance"), right after the leading style-anchor clause.
_PRIMARY_SUBJECT_WINDOW_WORDS = 8

# Beat fields scanned when the ONLY question is "does the prompt's own TEXT
# genuinely describe a text-bearing object" — excludes "motif" deliberately.
# _TEXT_PROP_FIELDS (above) includes "motif" for the broad on/off gate
# (is_text_prop_beat()) and for naming which keyword to reference in the
# de-emphasis clause — both harmless, non-destructive uses. But
# _is_primary_subject_text_prop()'s motif=="document" short-circuit (below)
# needs a check that is NOT trivially satisfied by the motif tag's own value:
# scanning "motif" there would make the narrowing a no-op, since a beat
# tagged motif="document" always contains the literal word "document" in its
# own motif field. See code_report/prompt_mutation_pipeline_audit.md Tier 1a.
_TEXT_PROP_PROMPT_ONLY_FIELDS: tuple[str, ...] = ("flux_prompt", "visual_intent")


def _matched_text_prop_keyword(
    beat: dict, fields: tuple[str, ...] = _TEXT_PROP_FIELDS,
) -> str | None:
    """First text-prop keyword found anywhere across ``fields``, or None.

    Shared by is_text_prop_beat() (detection, default fields including
    "motif") and derive_text_prop_prompt() (so the de-emphasis clause can
    name the same keyword the detector matched, instead of a generic
    placeholder) — both use the default, broad field set.
    _is_primary_subject_text_prop() passes ``fields=_TEXT_PROP_PROMPT_ONLY_FIELDS``
    for its motif-short-circuit narrowing (see that constant's docstring).
    """
    haystack = " ".join(str(beat.get(f, "") or "") for f in fields).lower()
    for keyword, pattern in _TEXT_PROP_KEYWORD_PATTERNS:
        if pattern.search(haystack):
            return keyword
    return None


def is_text_prop_beat(beat: dict) -> bool:
    """True for a beat whose prop would naturally carry readable text —
    a document, poster, calendar, sign, name tag, etc. (word-boundary match;
    see _TEXT_PROP_KEYWORD_PATTERNS). This is the overall on/off gate for
    text-prop handling; see _is_primary_subject_text_prop() for the separate
    full-reframe-vs-de-emphasis-only decision inside derive_text_prop_prompt()."""
    return _matched_text_prop_keyword(beat) is not None


def _is_primary_subject_text_prop(beat: dict) -> bool:
    """True when the text-bearing keyword is the prompt's own primary
    subject (head noun phrase), not merely present somewhere in the scene —
    see _PRIMARY_SUBJECT_WINDOW_WORDS above for the deterministic rule.

    The ``visual_type``/``motif == "document"`` short-circuit now requires a
    real keyword match in the prompt TEXT (``_TEXT_PROP_PROMPT_ONLY_FIELDS`` —
    ``flux_prompt``/``visual_intent`` only, never ``motif`` itself) before
    treating the beat as primary-subject. Before this narrowing, the tag
    alone was sufficient — a beat whose prompt explicitly said "plain
    unmarked payroll envelopes... blank timecards" (zero legible-text risk)
    was still routed as primary-subject purely because Claude had tagged
    ``motif="document"``. See
    code_report/prompt_mutation_pipeline_audit.md Tier 1a/1d for the
    corpus evidence this narrowing is based on.

    Uses _STYLE_MARKER_RE directly (not _style_anchor_chunks, which is
    comma-chunk-granular: a real prompt's leading style words and its own
    subject clause typically sit in the SAME first comma-chunk, e.g.
    "cinematic cartoon illustration of a rough hand-carved mine tunnel
    entrance" has no comma before "entrance" — chunk-level stripping would
    discard the subject clause along with the style words). Instead this
    slices right after the style-marker match itself, wherever it falls.
    """
    motif_tagged_document = (
        str(beat.get("visual_type", "") or "").lower() == "document"
        or str(beat.get("motif", "") or "").lower() == "document"
    )
    if motif_tagged_document:
        return _matched_text_prop_keyword(beat, fields=_TEXT_PROP_PROMPT_ONLY_FIELDS) is not None

    prompt = str(beat.get("flux_prompt", "") or "")
    style_match = _STYLE_MARKER_RE.search(prompt)
    body = prompt[style_match.end():].strip(" ,") if style_match else prompt
    window_text = " ".join(body.lower().split()[:_PRIMARY_SUBJECT_WINDOW_WORDS])
    return any(pattern.search(window_text) for _, pattern in _TEXT_PROP_KEYWORD_PATTERNS)


def _is_primary_subject_logo(beat: dict, flux_prompt: str = "") -> bool:
    """True when the prompt genuinely requests a logo/brand-mark/emblem to
    be visible ANYWHERE — not window-limited to the first
    `_PRIMARY_SUBJECT_WINDOW_WORDS`.

    A window-limited version of this check (mirroring
    `_is_primary_subject_text_prop()`'s structured-field-or-early-window
    rule) was tried first and proven wrong against real data: a real run's
    beat 0 requested "a bird-logo-shaped wall panel... blurred in
    background" — a genuine logo request, but described as background
    context well past any reasonable primary-subject window, so the
    window-limited check never caught it (confirmed by running it against
    the actual persisted beat — zero of the run's 28 beats were detected,
    including beat 0, the audit's own named example). `_is_primary_subject_text_prop()`'s
    window scoping exists to avoid a full SCENE REWRITE for a merely
    background text prop; that rationale does not transfer here — a logo
    mentioned anywhere in the prompt, however peripheral, is still a logo
    Flux was asked to render, so "no logos" is still self-contradictory
    regardless of prominence. This function therefore reuses
    `storyboard_validator.has_positive_word_mention()` — the same
    negation-aware, whole-prompt predicate check 23 (`prompt_contradiction`)
    itself uses — so the two can never disagree about what counts as a real
    request. See code_report/214377ac_visual_storyboard_quality_optimizations.md
    finding 6a.

    `flux_prompt` lets a caller pass the CURRENT prompt text (e.g. already
    text-prop-sanitized) rather than the beat's original, stale
    `flux_prompt` field — mirrors how `has_bright_lighting_evidence()` is
    called against the final prompt text, not a beat dict.
    """
    if str(beat.get("visual_type", "") or "").lower() == "logo":
        return True
    if str(beat.get("motif", "") or "").lower() == "logo":
        return True

    prompt = flux_prompt if flux_prompt else str(beat.get("flux_prompt", "") or "")
    return any(has_positive_word_mention(prompt, word) for word in LOGO_MENTION_WORDS)


def build_no_artifact_clause(beat: dict, flux_prompt: str = "") -> str:
    """The universal no-artifact clause, minus "no logos" when the beat's
    own primary subject IS a logo/brand-mark/emblem — appending "no logos"
    onto a beat that legitimately requests one is a direct self-
    contradiction (214377ac audit finding 6a, check 23 `prompt_contradiction`).
    Every other beat gets the exact, byte-identical clause
    `UNIVERSAL_NO_ARTIFACT_CLAUSE` always produced.
    """
    if _is_primary_subject_logo(beat, flux_prompt):
        return _NO_ARTIFACT_CLAUSE_BASE
    return UNIVERSAL_NO_ARTIFACT_CLAUSE


def _strip_meta_rule_fragments(prompt: str) -> str:
    """Remove any comma-chunk that leaks prompt-construction instructional
    vocabulary ("title card", "no readable text", "prompt rule", ...)
    rather than describing the scene.

    The storyboard system prompt explicitly forbids this ("never copy
    instructional vocabulary... into it"), but Claude does not always
    comply. The deleted destructive full-reframe path incidentally
    filtered this out by discarding the entire original prompt; the
    append-only paths below keep the original prompt verbatim, so they
    need this explicit strip themselves. Reuses `_META_RULE_FRAGMENT_RE`
    (already defined above, already used by `_style_anchor_chunks()`) —
    never a second pattern list.
    """
    chunks = [chunk.strip() for chunk in str(prompt or "").split(",")]
    kept = [chunk for chunk in chunks if chunk and not _META_RULE_FRAGMENT_RE.search(chunk)]
    return ", ".join(kept)


def _derive_deemphasis_prompt(beat: dict, matched_keyword: str) -> str:
    """Keep the original prompt, only de-emphasizing the text-bearing
    element — used for a peripheral mention (not the primary subject).
    Never fabricates a generic "the object" placeholder; names the actual
    matched keyword instead."""
    original = _strip_meta_rule_fragments(str(beat.get("flux_prompt", "") or "")).rstrip(". ")
    clause = f"{matched_keyword} out of focus and unreadable in the background"
    rewritten = f"{original}, {clause}" if original else clause
    return preserve_character_descriptor_lines(beat, rewritten)


# A bare negative ("no legible text") leaves the model free to fill the
# text-bearing surface with letterform-shaped gibberish anyway — this
# positive clause gives it something concrete and non-textual to render
# instead, occupying the space the way "no {X}" alone does not.
_PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE = (
    "surfaces show ruled line marks and ink strokes rather than letterforms, "
    "no legible words"
)


def _derive_primary_subject_clause_prompt(beat: dict) -> str:
    """Primary-subject text prop: keep the original prompt, append the
    positive no-legible-text clause. See
    _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE's comment for why positive."""
    original = _strip_meta_rule_fragments(str(beat.get("flux_prompt", "") or "")).rstrip(". ")
    rewritten = (
        f"{original}, {_PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE}"
        if original else _PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE
    )
    return preserve_character_descriptor_lines(beat, rewritten)


def derive_text_prop_prompt(beat: dict) -> str:
    """Append a no-legible-text clause to the beat's own prompt — never
    replace it.

    The former "full reframe" path (which discarded the ENTIRE original
    prompt and rebuilt a new one from a fixed material-texture table,
    `_TEXT_PROP_MATERIAL_REFRAMES`) is deleted. It fired unconditionally on
    any beat tagged `motif=="document"`, regardless of whether the prompt's
    own text requested any legible text at all — a real corpus audit found
    beats whose original prompt explicitly said "plain unmarked payroll
    envelopes... blank timecards" (zero text-rendering risk) get discarded
    and replaced with a generic, story-blind template anyway. A
    corpus-wide search additionally found zero of 2482 persisted beats
    where the story genuinely needs legible on-screen text, and
    system_prompt.py's storyboard prompt already instructs Claude to avoid
    making a text-bearing object the primary subject in the first place —
    this function's job is now only to add one defensive clause on top of
    whatever Claude already wrote, never to rebuild the scene. See
    code_report/prompt_mutation_pipeline_audit.md Tier 1a/1b/1c/1d.

    `_is_primary_subject_text_prop()` still distinguishes primary from
    peripheral, but only to choose which clause to append:
      - primary subject: `_PRIMARY_SUBJECT_NO_LEGIBLE_TEXT_CLAUSE` (a
        positive, non-textual detail to render instead of letterforms).
      - peripheral mention: the existing, milder de-emphasis clause.
    """
    matched_keyword = _matched_text_prop_keyword(beat)
    if _is_primary_subject_text_prop(beat):
        return _derive_primary_subject_clause_prompt(beat)
    return _derive_deemphasis_prompt(beat, matched_keyword or "text")


def generate_beat_image_with_routing(
    beat: dict, content_id: str, tier_counts: dict[str, int],
    width: int = _DEFAULT_WIDTH, height: int = _DEFAULT_HEIGHT,
) -> str | None:
    """Select a model tier for one ordinary (non-text-card) beat, then generate.

    Centralizes the Phase 14.6 routing decision so the parent path
    (`generate_all_beat_images()` below) and the child path
    (`generate_pending_beat_images()` in storyboard.py) make the exact same
    decision with the exact same per-content Pro-tier bookkeeping
    (``tier_counts``, shared across one content item's generation run —
    caller-owned, not persisted).

    With routing explicitly disabled, this resolves to ``"schnell"``. The
    operator-enabled default routes qualifying beats to Dev while ordinary
    beats stay on Schnell. A beat whose ``media_url`` is already a
    local ``cache/`` path short-circuits (``route.source == "reuse"``):
    the existing path is returned untouched with no generation call and no
    tier-count increment.

    ``width``/``height`` default to the repo's landscape default so the
    parent path is unaffected; the child Short path (roadmap 3.1) passes
    1080x1920.
    """
    route = image_router.select_route(
        beat, content_id,
        routing_enabled=settings.image_routing_enabled,
        cheap_binding=settings.image_model_cheap,
        default_binding=settings.image_model_default,
        high_binding=settings.image_model_high,
        identity_binding=settings.image_model_identity,
        default_threshold=settings.image_routing_default_threshold,
        high_threshold=settings.image_routing_high_threshold,
        cover_frame_floor=settings.image_routing_cover_frame_floor,
    )
    beat["routing_reason"] = route.reason
    beat["image_complexity_tier"] = route.complexity_tier
    beat["image_complexity_score"] = route.complexity_score
    beat["image_complexity_facts"] = route.complexity_facts or {}
    beat["image_complexity_contributions"] = route.complexity_contributions or {}
    beat["identity_required"] = route.identity_required

    # Honor the router's reuse decision: a beat whose media_url is already a
    # local cache/ path is returned as-is — no generation call, no tier count.
    # This enforces the documented invariant that already-resolved media is
    # never touched, and keeps IMAGE_ROUTE_TIER_COUNTS an accurate count of
    # actual generations (cache-holding beats previously inflated "schnell").
    # Guarded by a disk check: if the referenced file is gone (operator wiped
    # cache/), fall through to generation so a re-run self-heals instead of
    # shipping a path the media validator would then block forever.
    if route.source == "reuse":
        existing_url = beat.get("media_url") or ""
        if existing_url and (Path(settings.media_path) / existing_url).is_file():
            beat["selected_model"] = "reuse"
            return existing_url
        logger.warning(
            "IMAGE_ROUTE_REUSE_MISSING_ON_DISK content=%s beat=%s media_url=%s "
            "— cached file is gone, regenerating instead of reusing",
            content_id, beat.get("beat_order", beat.get("section_order", 0)), existing_url,
        )

    model_key = route.model_key or _DEFAULT_MODEL_KEY
    beat["selected_model"] = model_key
    # Counted at selection time, deliberately: a hard-failed Pro generation
    # still consumes Pro budget for this content run, so a flaky endpoint can
    # never turn the per-content cap into an unbounded retry spend.
    tier_counts[model_key] = tier_counts.get(model_key, 0) + 1

    idx         = beat.get("beat_order", beat.get("section_order", 0))
    prompt      = beat.get("flux_prompt", "")
    environment = beat.get("environment", "other")
    # Only resolve/upload reference images when the router actually routed
    # this beat to a reference-capable IDENTITY model — every other tier's
    # payload builder never reads reference_image_urls, so building (and,
    # in _call_fal(), uploading) them for a non-identity route was a real
    # fal.ai upload spent on every character-matched beat for no effect.
    reference_image_urls: tuple[str, ...] = ()
    if route.identity_required:
        raw_references = beat.get("character_reference_images", [])
        if isinstance(raw_references, str):
            raw_references = [raw_references]
        reference_image_urls = tuple(str(url) for url in raw_references if str(url))
    identity_request = bool(reference_image_urls and route.identity_required)
    try:
        return generate_beat_image(
            prompt, idx, content_id, environment=environment, model_key=model_key,
            width=width, height=height, reference_image_urls=reference_image_urls,
            allow_safe_fallback=not identity_request,
            allow_prompt_fallback=not identity_request,
            propagate_content_policy=identity_request,
        )
    except ImageContentPolicyViolation:
        fallback_binding = settings.image_model_identity_fallback
        if not (
            identity_request
            and beat.get("reference_verified_real_person")
            and fallback_binding
        ):
            logger.error(
                "IDENTITY_POLICY_REJECTED_NO_FALLBACK content=%s beat=%s model=%s "
                "verified_real_person=%s",
                content_id, idx, model_key,
                bool(beat.get("reference_verified_real_person")),
            )
            return None
        fallback_model = resolve_model_alias(fallback_binding)
        if fallback_model == model_key:
            logger.error(
                "IDENTITY_POLICY_REJECTED_NO_DISTINCT_FALLBACK content=%s beat=%s model=%s",
                content_id, idx, model_key,
            )
            return None
        logger.warning(
            "IDENTITY_POLICY_MODEL_FALLBACK content=%s beat=%s primary_model=%s "
            "fallback_model=%s reason=partner_content_policy_rejection",
            content_id, idx, model_key, fallback_model,
        )
        tier_counts[fallback_model] = tier_counts.get(fallback_model, 0) + 1
        beat["selected_model"] = fallback_model
        beat["routing_reason"] = "identity_policy_fallback"
        try:
            return generate_beat_image(
                prompt, idx, content_id, environment=environment,
                model_key=fallback_model, width=width, height=height,
                reference_image_urls=reference_image_urls,
                allow_safe_fallback=False, allow_prompt_fallback=False,
                propagate_content_policy=True,
            )
        except ImageContentPolicyViolation:
            logger.error(
                "IDENTITY_POLICY_FALLBACK_REJECTED content=%s beat=%s model=%s "
                "reason=content_policy_violation",
                content_id, idx, fallback_model,
            )
            return None


def _append_composition_variation(prompt: str, occurrence: int) -> tuple[str, str]:
    variation = composition_slot_variation(occurrence)
    base = _strip_existing_framing_clause(str(prompt or "").rstrip(". "))
    return (f"{base}, {variation}." if base else f"{variation}.", variation)


def _perceptual_pixel_hash(media_url: str, media_path: Path) -> int | None:
    """Difference-hash (dHash): resize to (_PIXEL_HASH_SIZE+1) x _PIXEL_HASH_SIZE
    grayscale, then one bit per pixel for whether it is brighter than its
    right-hand neighbor. Gradient-based, not average-brightness-based (the
    prior average-hash technique) — empirically much better at separating
    genuinely similar compositions from genuinely different ones for this
    pipeline's stylized-illustration output (code_report/TODO Task 1,
    2026-08-05 "Lords of Finance" investigation; see the module-level comment
    above _PIXEL_HASH_COLLISION_MAX_DISTANCE for the measurement)."""
    path = Path(media_url)
    image_path = path if path.is_absolute() else media_path / path
    try:
        with Image.open(image_path) as image:
            gray = image.convert("L").resize((_PIXEL_HASH_SIZE + 1, _PIXEL_HASH_SIZE))
            pixels = list(gray.getdata())
    except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError) as exc:
        logger.warning(
            "PIXEL_HASH_UNAVAILABLE media_url=%s exception_type=%s exception_message=%s",
            media_url, type(exc).__name__, str(exc),
        )
        return None

    width = _PIXEL_HASH_SIZE + 1
    value = 0
    for row in range(_PIXEL_HASH_SIZE):
        row_start = row * width
        for col in range(_PIXEL_HASH_SIZE):
            left = pixels[row_start + col]
            right = pixels[row_start + col + 1]
            value = (value << 1) | int(left > right)
    return value


def _hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def _find_pixel_collision(
    media_url: str,
    pixel_ledger: list[dict],
    *,
    media_path: Path,
) -> tuple[int, dict, int] | None:
    image_hash = _perceptual_pixel_hash(media_url, media_path)
    if image_hash is None:
        return None
    for entry in pixel_ledger:
        distance = _hamming_distance(image_hash, entry["hash"])
        if distance <= _PIXEL_HASH_COLLISION_MAX_DISTANCE:
            return image_hash, entry, distance
    return None


def _record_pixel_hash(
    media_url: str,
    pixel_ledger: list[dict],
    *,
    media_path: Path,
    beat_order: int,
) -> None:
    image_hash = _perceptual_pixel_hash(media_url, media_path)
    if image_hash is not None:
        pixel_ledger.append({"hash": image_hash, "media_url": media_url, "beat_order": beat_order})


def _dedupe_generated_image_once(
    beat: dict,
    path: str,
    content_id: str,
    tier_counts: dict[str, int],
    pixel_ledger: list[dict],
    *,
    width: int,
    height: int,
) -> str:
    """Reroll one generated image if its perceptual hash collides in this run.

    This is an anti-duplicate guard, not a quality loop: it compares only local
    pixels against earlier accepted images in the same generation call and makes
    at most one deterministic prompt variation.
    """
    media_path = Path(settings.media_path)
    idx = beat.get("beat_order", beat.get("section_order", 0))
    collision = _find_pixel_collision(path, pixel_ledger, media_path=media_path)
    if collision is None:
        _record_pixel_hash(path, pixel_ledger, media_path=media_path, beat_order=idx)
        return path

    _current_hash, prior, distance = collision
    reroll_prompt, variation = _append_composition_variation(
        str(beat.get("flux_prompt", "") or ""),
        len(pixel_ledger),
    )
    reroll_beat = dict(beat)
    reroll_beat["media_url"] = ""
    reroll_beat["flux_prompt"] = reroll_prompt
    logger.warning(
        "PIXEL_DUPLICATE_REROLL content=%s beat=%s prior_beat=%s distance=%d "
        "variation=%r",
        content_id, idx, prior.get("beat_order"), distance, variation,
    )

    reroll_path = generate_beat_image_with_routing(
        reroll_beat, content_id, tier_counts, width=width, height=height,
    )
    if reroll_path:
        beat["flux_prompt"] = reroll_prompt
        post_collision = _find_pixel_collision(reroll_path, pixel_ledger, media_path=media_path)
        if post_collision is not None:
            _hash, post_prior, post_distance = post_collision
            logger.error(
                "PIXEL_DUPLICATE_REROLL_STILL_COLLIDES content=%s beat=%s "
                "prior_beat=%s distance=%d media_url=%s",
                content_id, idx, post_prior.get("beat_order"), post_distance, reroll_path,
            )
        _record_pixel_hash(reroll_path, pixel_ledger, media_path=media_path, beat_order=idx)
        return reroll_path

    logger.error(
        "PIXEL_DUPLICATE_REROLL_FAILED content=%s beat=%s original_media_url=%s",
        content_id, idx, path,
    )
    _record_pixel_hash(path, pixel_ledger, media_path=media_path, beat_order=idx)
    return path


def _mean_luminance(media_url: str, media_path: Path) -> float | None:
    """Mean grayscale luminance (0-255) of a generated image.

    The same signal ffprobe's ``signalstats`` ``YAVG`` measures — used here
    to catch a Flux generation that silently produced a pure-black or
    near-black frame, which nothing else in this module inspects (existence/
    decodability checks pass a black JPEG just as readily as a normal one).
    """
    path = Path(media_url)
    image_path = path if path.is_absolute() else media_path / path
    try:
        with Image.open(image_path) as image:
            mean = ImageStat.Stat(image.convert("L")).mean[0]
    except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError) as exc:
        logger.warning(
            "LUMINANCE_CHECK_UNAVAILABLE media_url=%s exception_type=%s exception_message=%s",
            media_url, type(exc).__name__, str(exc),
        )
        return None
    return mean


def _append_well_lit_clause(prompt: str) -> str:
    base = str(prompt or "").rstrip(". ")
    return f"{base}, {_WELL_LIT_REROLL_CLAUSE}." if base else f"{_WELL_LIT_REROLL_CLAUSE}."


def _detect_image_defect(
    resolved: Path, *, width: int, height: int,
) -> tuple[str, str] | None:
    """Every repairable pixel-defect class behind one call: near-black,
    baked-in letterbox, and off-aspect dimensions — reusing
    ``media_validation``'s own detectors (single implementation, never
    forked). Fail-open on unreadable files (the structural checks own those).
    """
    from app.agents.agent4_visuals.services.media_validation import (
        detect_image_pixel_defect,
        detect_image_wrong_aspect,
    )

    return (
        detect_image_pixel_defect(resolved)
        or detect_image_wrong_aspect(resolved, width / height)
    )


def _build_defect_rewrite_prompt(beat: dict, idx: int) -> str:
    """Deterministic prompt REWRITE for the second healing attempt.

    Per explicit operator preference (2026-07-16), a defective image gets a
    genuinely DIFFERENT image request before any neighbor duplication: built
    from the beat's ``visual_intent`` (or the environment-safe base when the
    intent is too thin), a composition-slot variation drawn from the shared
    24-slot rotation, and BOTH corrective clauses. Pure string construction —
    no AI call. ``base`` is stripped of any framing clause it might
    incidentally already carry (e.g. ``visual_intent`` text mentioning a
    shot distance/angle) before the new variation is appended — the same
    defensive discipline as every other ``composition_slot_variation()``
    append site (214377ac audit finding 6b).
    """
    intent = str(beat.get("visual_intent") or "").strip().rstrip(". ")
    if is_text_prop_beat(beat):
        intent = derive_text_prop_prompt(beat).rstrip(". ")
    environment = str(beat.get("environment") or "other")
    base = intent if len(intent.split()) >= 4 else _ENV_SAFE_PROMPTS.get(
        environment, _ENV_SAFE_PROMPTS["other"],
    )
    base = _strip_existing_framing_clause(base)
    rewritten = (
        f"{base}, {composition_slot_variation(idx)}, "
        f"{_WELL_LIT_REROLL_CLAUSE}, {_FULL_BLEED_REROLL_CLAUSE}."
    )
    return preserve_character_descriptor_lines(beat, rewritten)


def _generation_model_key_for_healing(beat: dict) -> str:
    """Return a real, generation-capable model key for a heal/hard-retry call.

    ``beat["selected_model"]`` is the literal string ``"reuse"`` for a beat
    whose cache/ image was reused rather than generated
    (``image_router.select_route()``'s reuse route never computes a
    ``model_key`` at all — there is nothing to generate). That sentinel is
    not a key in ``MODEL_CAPABILITIES``; passing it straight through to
    ``generate_beat_image()`` raises ``KeyError`` the moment a reused image
    later turns out to be pixel-defective and needs healing. Fall back to
    the default generation model whenever ``selected_model`` isn't itself a
    real, routable model key.
    """
    model_key = beat.get("selected_model")
    return model_key if model_key in MODEL_CAPABILITIES else _DEFAULT_MODEL_KEY


def _ensure_beat_image_healthy(
    beat: dict,
    path: str,
    content_id: str,
    *,
    width: int,
    height: int,
) -> str:
    """Unified image health gate — detect → fix → retry, neighbor-fill last.

    Replaces the former separate dark/letterbox/size gates (which each made
    one attempt and fell straight to neighbor duplication — a fallback the
    operator explicitly dislikes). Escalation ladder, bounded at TWO extra
    generations per defective beat:

      1. corrective-clause reroll — the beat's own prompt plus the clause
         matched to the detected defect (well-lit / full-bleed; a size
         defect keeps the prompt unchanged), with a fresh cache key — the
         identical prompt+size would hash straight back to the cached bad
         artifact;
      2. deterministic prompt REWRITE (``_build_defect_rewrite_prompt``) —
         a different image request, not the same prompt re-rolled.

    Every regenerated image is re-checked against ALL defect classes, not
    just the one that triggered healing (closes the former cross-check gap
    where e.g. a dark-reroll's replacement was never letterbox-checked).
    Only when both attempts fail does the beat hand off to neighbor-fill
    (``""`` return) — the rare terminal fallback; something must still fill
    the beat, or the render defers on missing media.

    Returns:
        A healthy local path, or ``""`` to signal neighbor-fill hand-off.
    """
    media_path = Path(settings.media_path)
    idx = beat.get("beat_order", beat.get("section_order", 0))

    def _resolved(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else media_path / pp

    defect = _detect_image_defect(_resolved(path), width=width, height=height)
    if defect is None:
        return path
    code = defect[0]
    logger.warning(
        "BEAT_IMAGE_DEFECT content=%s beat=%s code=%s media_url=%s — healing",
        content_id, idx, code, path,
    )

    base_prompt = str(beat.get("flux_prompt", "") or "")
    if code == "near_black_image":
        attempt1_prompt = _append_well_lit_clause(base_prompt)
    elif code == "letterboxed_image":
        attempt1_prompt = _append_full_bleed_clause(base_prompt)
    else:
        attempt1_prompt = base_prompt

    environment = beat.get("environment", "other")
    for attempt, prompt in (
        (1, attempt1_prompt),
        (2, _build_defect_rewrite_prompt(beat, idx)),
    ):
        new_path = generate_beat_image(
            prompt, idx, content_id,
            environment=environment,
            cache_key_extra=f"heal{attempt}:{code}:{idx}",
            model_key=_generation_model_key_for_healing(beat),
            width=width, height=height,
            reference_image_urls=tuple(beat.get("character_reference_images") or ()),
        )
        if not new_path:
            logger.warning(
                "BEAT_IMAGE_HEAL_ATTEMPT_FAILED content=%s beat=%s attempt=%d "
                "code=%s — generation returned nothing",
                content_id, idx, attempt, code,
            )
            continue
        remaining = _detect_image_defect(
            _resolved(new_path), width=width, height=height,
        )
        if remaining is None:
            beat["flux_prompt"] = prompt
            beat["generation_path"] = f"healed_attempt{attempt}"
            logger.warning(
                "BEAT_IMAGE_HEALED content=%s beat=%s attempt=%d code=%s new=%s",
                content_id, idx, attempt, code, new_path,
            )
            return new_path
        code = remaining[0]
        logger.warning(
            "BEAT_IMAGE_HEAL_ATTEMPT_STILL_DEFECTIVE content=%s beat=%s "
            "attempt=%d remaining_code=%s",
            content_id, idx, attempt, code,
        )

    logger.error(
        "BEAT_IMAGE_HEAL_EXHAUSTED content=%s beat=%s code=%s "
        "— handing off to neighbor-fill (terminal fallback)",
        content_id, idx, code,
    )
    return ""


def _append_full_bleed_clause(prompt: str) -> str:
    base = str(prompt or "").rstrip(". ")
    return f"{base}, {_FULL_BLEED_REROLL_CLAUSE}." if base else f"{_FULL_BLEED_REROLL_CLAUSE}."


_NEIGHBOR_SOURCE_COMPROMISED_PATHS = frozenset(
    {"neighbor_fill", "hard_retry", "healed_attempt1", "healed_attempt2"}
)


def _is_clean_neighbor_source(beat: dict) -> bool:
    """True when a "have" beat is safe to donate as a neighbor-fill source.

    Fix batch item 6 (code_report/prompt_mutation_pipeline_audit.md): the
    prior positional-only search could copy from a beat that is itself a
    compromise — a fallback-timed beat whose own script_text is
    interpolated/uncertain, a beat that only produced an image after a
    hard retry or the defect-healing ladder, or (chaining the problem) a
    beat that is itself already showing a THIRD beat's borrowed image. A
    "clean" source is one whose own content and image can be trusted at
    face value: real Whisper-anchored timing, and a first-try image.
    """
    if beat.get("script_text_missing"):
        return False
    if beat.get("generation_path") in _NEIGHBOR_SOURCE_COMPROMISED_PATHS:
        return False
    return True


def fill_failed_beats_from_neighbors(beats: list[dict], content_id: str) -> int:
    """Fill beats without a local image by reusing the nearest neighbour's image.

    Subtitles-only rendering (audit G-0/G-8): the ``__text_card__`` sentinel
    and the text-card fallback are removed — a beat whose generation hard-failed
    reuses the closest beat's already-generated image instead (earlier beat
    preferred on distance ties, matching how a held frame naturally extends).
    A legacy sentinel value is treated as "no image" and filled the same way.

    Fix batch item 6: among beats with a local image, a "clean" one (real
    Whisper-anchored timing, first-try image — see
    ``_is_clean_neighbor_source()``) is preferred over the nearest one
    positionally, so a fallback/compromise beat is never propagated as the
    source for another beat's fallback. Falls back to the plain nearest-
    positional search when no clean candidate exists at all — this never
    blocks the pipeline; it only changes WHICH neighbor gets picked
    (CLAUDE.md §11.4's never-block policy is otherwise unchanged).

    If NO beat in the list has a local image, nothing can be filled: media_urls
    stay empty and the content is stopped downstream by Agent 5's
    missing-media blocker (fail loud, never render black or text-only frames).

    Returns:
        Number of beats filled from a neighbour.
    """
    have = [
        i for i, b in enumerate(beats)
        if (b.get("media_url") or "").startswith("cache/")
    ]
    missing = [
        i for i, b in enumerate(beats)
        if not (b.get("media_url") or "").startswith("cache/")
    ]
    if not missing:
        return 0
    if not have:
        logger.error(
            "BEAT_IMAGE_NEIGHBOR_REUSE_IMPOSSIBLE content=%s missing=%d/%d "
            "— no beat has a local image to reuse; Agent 5's missing-media "
            "blocker owns this failure",
            content_id, len(missing), len(beats),
        )
        return 0

    clean_have = [i for i in have if _is_clean_neighbor_source(beats[i])]

    filled = 0
    for i in missing:
        candidates = clean_have if clean_have else have
        source = min(candidates, key=lambda j: (abs(j - i), j > i))
        beats[i]["media_url"] = beats[source]["media_url"]
        beats[i]["media_type"] = beats[source].get("media_type", "image")
        # Fix batch item 4 (code_report/prompt_mutation_pipeline_audit.md
        # Tier 0b): this beat's media_url now shows a DIFFERENT beat's
        # image — its own flux_prompt/visual_intent no longer describe
        # what media_url actually points at. generation_path="neighbor_fill"
        # is the provenance signal a future audit needs to know this
        # without re-deriving it from logs.
        beats[i]["generation_path"] = "neighbor_fill"
        filled += 1
        logger.warning(
            "BEAT_IMAGE_NEIGHBOR_REUSED content=%s beat=%s source_beat=%s media_url=%s",
            content_id,
            beats[i].get("beat_order", i),
            beats[source].get("beat_order", source),
            beats[i]["media_url"],
        )
    return filled


def generate_all_beat_images(
    beats: list[dict], content_id: str,
    width: int = _DEFAULT_WIDTH, height: int = _DEFAULT_HEIGHT,
) -> list[dict]:
    """Generate Flux images for all beats sequentially (1 worker, 0.5s inter-beat sleep).

    Mutates each beat in-place:
      - Success: sets ``beat["media_url"]`` to a local cache path, ``beat["media_type"] = "image"``
      - Hard failure: one extra environment-safe retry with a fresh cache key,
        then ``fill_failed_beats_from_neighbors()`` reuses the nearest
        neighbouring beat's image. Never a text card, never on-screen text
        (subtitles-only rendering, audit G-0/G-8).
      - Pixel defect (near-black / letterbox / off-aspect):
        ``_ensure_beat_image_healthy()`` heals with up to two regeneration
        attempts (corrective clause, then a deterministic prompt rewrite);
        only after both fail does the beat fall through to neighbor-fill.

    Args:
        beats:      Storyboard beat dicts with a ``flux_prompt`` field.
        content_id: Content UUID string for logging.
        width:      Image width — landscape 1920 (default) for the parent
                    path; the Solo Short visual pass (output_mode
                    "shorts_only", see code_report/output_mode_shorts_only_
                    and_youtube_long_only_roadmap.md) passes 1080 for
                    portrait, mirroring generate_pending_beat_images()'s
                    existing child-remap portrait generation.
        height:     Image height — landscape 1080 (default) or 1920 (Solo
                    Short portrait).
    Returns:
        The same list with each beat's ``media_url`` set.
    """
    if not beats:
        return beats

    logger.info(
        "Flux generation start: content=%s beats=%d workers=1",
        content_id, len(beats),
    )

    # Shared across all beats in this call only (caller-scoped, never
    # persisted) — bounds Pro-tier usage per content per CLAUDE.md's
    # routing-conservatism contract. Safe to share across the thread pool
    # below because max_workers=1 (beats are generated one at a time).
    tier_counts: dict[str, int] = {}
    pixel_ledger: list[dict] = []
    def _generate_one(beat: dict) -> dict:
        idx = beat.get("beat_order", beat.get("section_order", 0))
        path = generate_beat_image_with_routing(
            beat, content_id, tier_counts, width=width, height=height,
        )
        if path:
            beat["generation_path"] = "primary"
        if not path:
            # Fix batch item 3 (code_report/prompt_mutation_pipeline_audit.md
            # Tier 3a): retry the beat's own ORIGINAL prompt with a fresh
            # cache key, not an empty string. Passing "" collapsed every
            # cascade tier (full/shortened/safe) onto the identical
            # env_safe_prompts[environment] text — generate_beat_image()'s
            # own dedup (`seen_prompts`) then skipped the 2nd/3rd tiers as
            # duplicates, so this always produced the same generic,
            # story-blind image the routed call's OWN safe tier had likely
            # already tried and failed at. The routed call above already
            # exhausted its 3-tier cascade under a DIFFERENT cache key; a
            # fresh cache key alone (not a different prompt) is enough to
            # rule out a corrupted cached artifact, so retrying the real
            # prompt gives this beat a genuine, story-relevant image on a
            # second attempt instead of jumping straight to the generic
            # fallback — neighbor-fill remains the exit if this also fails.
            logger.warning(
                "BEAT_IMAGE_HARD_RETRY content=%s beat=%s — retrying original "
                "prompt with fresh cache key",
                content_id, idx,
            )
            path = generate_beat_image(
                beat.get("flux_prompt", "") or "", idx, content_id,
                environment=beat.get("environment", "other"),
                cache_key_extra=f"hard_retry:{idx}",
                model_key=_generation_model_key_for_healing(beat),
                width=width, height=height,
                reference_image_urls=tuple(beat.get("character_reference_images") or ()),
            )
            if path:
                beat["generation_path"] = "hard_retry"
        if path:
            path = _dedupe_generated_image_once(
                beat, path, content_id, tier_counts, pixel_ledger,
                width=width, height=height,
            )
            path = _ensure_beat_image_healthy(
                beat, path, content_id,
                width=width, height=height,
            )
            if path:
                beat["media_url"]  = path
                beat["media_type"] = "image"

        time.sleep(_INTER_BEAT_SLEEP_SEC)
        return beat

    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = {pool.submit(_generate_one, beat): beat for beat in beats}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                beat = futures[future]
                logger.error(
                    "Flux beat=%s unexpected error: %s — neighbour reuse will fill this beat",
                    beat.get("beat_order", "?"), exc,
                )

    neighbor_reused = fill_failed_beats_from_neighbors(beats, content_id)

    succeeded = sum(
        1 for b in beats
        if (b.get("media_url") or "").startswith("cache/")
    )
    still_missing = len(beats) - succeeded
    logger.warning(
        "Flux generation complete: content=%s beats=%d succeeded=%d "
        "neighbor_reused=%d still_missing=%d",
        content_id, len(beats), succeeded, neighbor_reused, still_missing,
    )
    if tier_counts:
        logger.info(
            "IMAGE_ROUTE_TIER_COUNTS content=%s tier_counts=%s", content_id, tier_counts,
        )
    return beats
