"""Runtime proof for split-group composition rotation — live-canary fix,
prisoners/forgery counterfeiting review
(code_report/short_form_review_feedback_gap_analysis.md finding 2).

Root cause: `_split_long_fallback_beats()` (storyboard.py) splits one
over-cap fallback beat into several sub-beats, one per distinct narrated
action. For a continuous physical process (printing, then inspecting, then
stacking money) the sub-beats can still share one visual subject even
though their `flux_prompt` wording differs enough to survive the generic
Jaccard/near-duplicate check (`storyboard_validator._NEAR_DUPLICATE_JACCARD_THRESHOLD`).
`force_split_group_composition_variation()` closes this gap by
unconditionally varying composition across every beat sharing a
`split_group_id`, independent of whether the generic check happened to fire.

No live external API calls (CLAUDE.md §19.1) — both functions under test
are pure, deterministic, no AI call, no I/O.
"""

import unittest

from app.agents.agent4_visuals.subagents.storyboard_validator import (
    composition_slot_variation,
    force_split_group_composition_variation,
)


def _beat(order: int, *, split_group_id: str = "", flux_prompt: str = "", media_url: str = "") -> dict:
    return {
        "beat_order": order,
        "section_order": order,
        "flux_prompt": flux_prompt or f"flux prompt {order}",
        "media_url": media_url,
        "split_group_id": split_group_id,
    }


class ForceSplitGroupCompositionVariationTest(unittest.TestCase):
    def test_beats_sharing_a_split_group_get_varied_except_the_first(self):
        beats = [
            _beat(0),
            _beat(1, split_group_id="split_5", flux_prompt="printing plates loaded"),
            _beat(2, split_group_id="split_5", flux_prompt="notes being inspected"),
            _beat(3, split_group_id="split_5", flux_prompt="notes being stacked"),
            _beat(4),
        ]
        repaired, repairs = force_split_group_composition_variation(beats)

        # First sub-beat of the group keeps its own natural framing.
        self.assertEqual(repaired[1]["flux_prompt"], "printing plates loaded")
        # The remaining two group members are varied.
        self.assertNotEqual(repaired[2]["flux_prompt"], "notes being inspected")
        self.assertNotEqual(repaired[3]["flux_prompt"], "notes being stacked")
        self.assertTrue(repaired[2]["flux_prompt"].startswith("notes being inspected, "))
        self.assertTrue(repaired[3]["flux_prompt"].startswith("notes being stacked, "))
        # Beats outside the group are completely untouched.
        self.assertEqual(repaired[0]["flux_prompt"], "flux prompt 0")
        self.assertEqual(repaired[4]["flux_prompt"], "flux prompt 4")
        # Two repairs recorded, for beat_order 2 and 3.
        self.assertEqual({r["beat_order"] for r in repairs}, {2, 3})
        for r in repairs:
            self.assertEqual(r["check"], "split_group_composition")

    def test_the_two_varied_beats_get_distinct_compositions(self):
        beats = [
            _beat(0, split_group_id="split_1", flux_prompt="a"),
            _beat(1, split_group_id="split_1", flux_prompt="b"),
            _beat(2, split_group_id="split_1", flux_prompt="c"),
        ]
        repaired, repairs = force_split_group_composition_variation(beats)
        variations = [r["variation"] for r in repairs]
        self.assertEqual(len(variations), len(set(variations)))
        # Matches the shared rotation table, starting at occurrence 0 for
        # this group (the first VARIED beat, i.e. group position 1).
        self.assertEqual(variations[0], composition_slot_variation(0))
        self.assertEqual(variations[1], composition_slot_variation(1))

    def test_single_member_group_is_never_varied(self):
        beats = [_beat(0, split_group_id="split_9", flux_prompt="only one")]
        repaired, repairs = force_split_group_composition_variation(beats)
        self.assertEqual(repairs, [])
        self.assertEqual(repaired[0]["flux_prompt"], "only one")

    def test_no_split_group_ids_is_a_pure_no_op(self):
        beats = [_beat(0), _beat(1), _beat(2)]
        repaired, repairs = force_split_group_composition_variation(beats)
        self.assertIs(repaired, beats)
        self.assertEqual(repairs, [])

    def test_already_varied_orders_are_skipped_not_double_appended(self):
        beats = [
            _beat(0, split_group_id="split_2", flux_prompt="first"),
            _beat(1, split_group_id="split_2", flux_prompt="second"),
        ]
        repaired, repairs = force_split_group_composition_variation(
            beats, already_varied_orders=frozenset({1}),
        )
        # beat_order=1 was already handled by the generic duplicate repair —
        # must not receive a second, stacked variation suffix here.
        self.assertEqual(repaired[1]["flux_prompt"], "second")
        self.assertEqual(repairs, [])

    def test_resolved_beats_are_skipped_unless_include_resolved(self):
        beats = [
            _beat(0, split_group_id="split_3", flux_prompt="a"),
            _beat(1, split_group_id="split_3", flux_prompt="b", media_url="cache/xyz.jpg"),
        ]
        repaired, repairs = force_split_group_composition_variation(beats)
        self.assertEqual(repaired[1]["flux_prompt"], "b")  # untouched — already has an image
        self.assertEqual(repairs, [])

        repaired2, repairs2 = force_split_group_composition_variation(beats, include_resolved=True)
        self.assertNotEqual(repaired2[1]["flux_prompt"], "b")
        self.assertEqual(len(repairs2), 1)

    def test_input_beats_are_never_mutated(self):
        original = _beat(1, split_group_id="split_4", flux_prompt="untouched")
        beats = [_beat(0, split_group_id="split_4", flux_prompt="a"), original, _beat(2, split_group_id="split_4", flux_prompt="c")]
        force_split_group_composition_variation(beats)
        self.assertEqual(original["flux_prompt"], "untouched")

    def test_varied_beat_with_a_preexisting_framing_clause_never_states_two(self):
        # 214377ac audit finding 6b: this call site had the identical
        # blind-append bug repair_duplicate_flux_prompts() had — appending a
        # new composition variation without stripping a conflicting one the
        # sub-beat's own prompt already carried.
        beats = [
            _beat(0, split_group_id="split_6",
                  flux_prompt="notes being printed, wide shot framing, eye-level angle"),
            _beat(1, split_group_id="split_6",
                  flux_prompt="notes being inspected, medium shot framing, "
                              "low-angle upward view"),
        ]
        repaired, repairs = force_split_group_composition_variation(beats)
        varied_prompt = repaired[1]["flux_prompt"]
        self.assertNotIn("medium shot framing", varied_prompt)
        self.assertNotIn("low-angle upward view", varied_prompt)
        self.assertIn(repairs[0]["variation"], varied_prompt)


if __name__ == "__main__":
    unittest.main()
