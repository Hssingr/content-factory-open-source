from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from app.agents.agent4_visuals.subagents import storyboard


def _beat(order: int, *, hint: str | None = None, visual: str | None = None) -> dict:
    return {
        "beat_order": order,
        "start_hint": hint or f"unique narrative moment {order}",
        "end_hint": hint or f"unique narrative ending {order}",
        "visual_intent": visual or f"distinct physical action {order}",
        "flux_prompt": visual or f"distinct camera composition {order}",
        "visual_type": "b-roll", "visual_category": "person",
        "environment": "indoor_office", "effect": "cut",
        "color_grade": "neutral", "transition_to_next": "cut",
        "motif": "person", "beat_intensity": "medium",
        "suggested_duration_sec": 2.5,
    }


def _response(beats: list[dict]):
    return (
        {"overall_style": "test", "beats": beats},
        {"output_tokens": 10},
        {"input_tokens": 10, "elapsed_ms": 1, "attempt_count": 1, "was_truncated": False},
    )


def _run_density(fake_batch):
    words = [f"word{i}" for i in range(120)]
    identity = lambda value, *args, **kwargs: value
    hint_stats = {"total_hints": 0, "valid_hints": 0, "invalid_hints": 0}
    with (
        patch.object(storyboard, "generate_storyboard_batch", side_effect=fake_batch),
        patch.object(storyboard, "_BEAT_SHORTFALL_TOPUP_FLOOR", 0),
        patch.object(storyboard, "_harden_hints", side_effect=lambda beats, *_a, **_k: (beats, hint_stats)),
        patch.object(storyboard, "map_storyboard_beats_to_timestamps", side_effect=identity),
        patch.object(storyboard, "_extend_real_anchors_to_sentence_end", side_effect=identity),
        patch.object(storyboard, "_apply_visual_hold_cap", side_effect=identity),
        patch.object(storyboard, "_consolidate_dense_beat_runs", side_effect=identity),
        patch.object(storyboard, "_split_long_fallback_beats", side_effect=identity),
        patch.object(storyboard, "_apply_terminal_beat_min_hold", side_effect=identity),
    ):
        return storyboard.split_into_beats(
            voice_script="[SECTION 1]\n" + " ".join(words),
            duration_ms=84_024,
            channel=SimpleNamespace(niche="test", tone="test"),
            script_format="tiktok_short",
            whisper_transcript=[{"word": "word0", "start": 0.0, "end": 0.1}],
            allow_legacy_fallback=True,
            is_short_episode=True,
        )


def test_density_count_formula_for_live_failure_shape():
    assert storyboard._storyboard_density_counts(
        84_024, target_hold_seconds=2.5, hard_max_hold_ms=4_000,
    ) == (34, 22)


def test_target_density_is_recovered_after_initial_under_delivery():
    initial_counter = 0

    def fake_batch(**kwargs):
        nonlocal initial_counter
        if kwargs["segment_label"] == "[DENSITY RECOVERY]":
            return _response([_beat(100 + i) for i in range(kwargs["target_beat_count"])])
        offset = initial_counter * 10
        initial_counter += 1
        return _response([_beat(offset + i) for i in range(10)])

    result = _run_density(fake_batch)
    assert result is not None
    assert len(result) == 34


def test_duplicate_heavy_first_recovery_retries_with_new_compositions():
    calls = 0

    def fake_batch(**kwargs):
        nonlocal calls
        calls += 1
        if kwargs["segment_label"] != "[DENSITY RECOVERY]":
            return _response([_beat(calls * 10 + i) for i in range(10)])
        recovery_round = sum(
            "Existing moments to avoid" in str(kwargs.get("continuation_framing", ""))
            for _ in [0]
        )
        if calls == 3:
            return _response([_beat(i, hint="unique narrative moment 10 unique narrative ending 10", visual="distinct physical action 10") for i in range(14)])
        return _response([_beat(200 + i) for i in range(14)])

    result = _run_density(fake_batch)
    assert result is not None
    assert len(result) == 34
    assert calls >= 4


def test_minimum_density_is_never_returned_when_recovery_stays_duplicate():
    duplicate = _beat(0, hint="same narrative moment", visual="same static composition")

    def fake_batch(**kwargs):
        return _response([dict(duplicate) for _ in range(10)])

    assert _run_density(fake_batch) is None


def test_relaxed_duplicate_threshold_and_distinct_composition_rules():
    delivered = [_beat(0, hint="alpha beta gamma delta", visual="front portrait static")]
    overlap_candidate = _beat(1, hint="alpha beta gamma epsilon", visual="front portrait static")
    kept, dropped = storyboard._filter_duplicate_topup_beats(
        [overlap_candidate], delivered, "en",
    )
    assert kept == [] and dropped == 1
    kept, dropped = storyboard._filter_duplicate_topup_beats(
        [overlap_candidate], delivered, "en",
        hint_overlap=storyboard._TOPUP_RELAXED_DUPLICATE_HINT_OVERLAP,
    )
    assert kept == [overlap_candidate] and dropped == 0

    new_composition = _beat(2, hint="alpha beta gamma delta", visual="overhead running action")
    kept, dropped = storyboard._filter_duplicate_topup_beats(
        [new_composition], delivered, "en",
    )
    assert kept == [new_composition] and dropped == 0


def test_density_invariant_allows_only_small_timing_tolerance():
    stats = storyboard._MicroMergeStats(
        before=21, after=21, discarded=0, discard_ratio=0.0,
        zero_width_corrected=0,
    )
    assert storyboard._passes_micro_merge_invariants(
        stats, 84_024, max_hold_ms=4_000, language="en",
    )
    assert not storyboard._passes_micro_merge_invariants(
        stats, 84_101, max_hold_ms=4_000, language="en",
    )
