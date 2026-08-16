"""Runtime proof for the signature_accessory event-derivation guard
(214377ac audit finding 2 / Gate A).

Head-noun matching, not the original plan's subset-string test (which fails
on the real case: "white porcelain sink" is not a substring/subset of
"carries a sink" — different phrasing). Verified via Gate A against the real
persisted blueprint for run 214377ac-20f2-4af6-a88f-a50d8312dbd6 before being
wired into `_inject_character_descriptors()`; the fixture below reproduces
that exact real data as a permanent regression guard, so this proof does not
depend on a live DB connection.
"""

from __future__ import annotations

import unittest

from app.agents.agent4_visuals.services.visual_orchestrator import (
    _accessory_head_noun,
    _blank_event_derived_accessories,
    _head_noun_recurs,
)

# Reproduces the real, persisted blueprint fields for content
# 214377ac-20f2-4af6-a88f-a50d8312dbd6 exactly (hook / major_turns /
# character_descriptors), confirmed directly against the database at
# Gate A time.
REAL_214377AC_BLUEPRINT = {
    "hook": (
        "A man carries a sink through a lobby, hours later half the staff "
        "loses badge access."
    ),
    "major_turns": [
        "Musk tries to back out of the $44 billion deal over bot accounts, "
        "only to be forced into court and reverse course",
        "Mass layoffs gut half the company overnight, with employees "
        "learning they're fired when their laptops stop working",
        "The new $7.99 verification badge lets impostors impersonate Eli "
        "Lilly and others, tanking a real stock price and forcing Musk to "
        "pause the program",
        "Advertisers flee as content moderation collapses, prompting Musk "
        "to publicly beg brands not to see it as a 'hellscape'",
        "The bird logo is unbolted and Twitter is renamed X, as Musk "
        "installs a new CEO while keeping ultimate control",
    ],
    "character_descriptors": [
        {"name": "Elon Musk", "signature_accessory": "white porcelain sink"},
        {"name": "Parag Agrawal", "signature_accessory": "wire-rimmed glasses"},
        {"name": "Linda Yaccarino", "signature_accessory": "corporate lanyard badge"},
    ],
}


class AccessoryHeadNounTest(unittest.TestCase):
    def test_last_content_token_lowercased(self) -> None:
        self.assertEqual(_accessory_head_noun("white porcelain sink"), "sink")
        self.assertEqual(_accessory_head_noun("wire-rimmed glasses"), "glasses")
        self.assertEqual(_accessory_head_noun("Corporate Lanyard Badge"), "badge")

    def test_empty_accessory_yields_empty_head_noun(self) -> None:
        self.assertEqual(_accessory_head_noun(""), "")
        self.assertEqual(_accessory_head_noun(None), "")


class HeadNounRecursTest(unittest.TestCase):
    def test_plural_tolerant_case_insensitive_word_boundary_match(self) -> None:
        self.assertTrue(_head_noun_recurs("sink", "A man carries a Sink through the lobby"))
        self.assertTrue(_head_noun_recurs("badge", "employees lose their badges overnight"))
        self.assertFalse(_head_noun_recurs("sink", "a sinking feeling in the room"))  # word boundary
        self.assertFalse(_head_noun_recurs("", "anything"))


class BlankEventDerivedAccessoriesTest(unittest.TestCase):
    def test_real_214377ac_data_blanks_only_the_sink(self) -> None:
        result = _blank_event_derived_accessories(REAL_214377AC_BLUEPRINT)
        by_name = {c["name"]: c["signature_accessory"] for c in result["character_descriptors"]}
        self.assertEqual(by_name["Elon Musk"], "")
        self.assertEqual(by_name["Parag Agrawal"], "wire-rimmed glasses")
        self.assertEqual(by_name["Linda Yaccarino"], "corporate lanyard badge")

    def test_yaccarino_badge_is_kept_despite_homonym_recurrence(self) -> None:
        # The "badge" in major_turns[2] is the $7.99 verification badge (a
        # product feature), not her lanyard — a coincidental homonym match,
        # not proof the SAME object recurred. The guard still keeps it
        # (the safe failure direction), documented in _head_noun_recurs().
        result = _blank_event_derived_accessories(REAL_214377AC_BLUEPRINT)
        yaccarino = next(
            c for c in result["character_descriptors"] if c["name"] == "Linda Yaccarino"
        )
        self.assertEqual(yaccarino["signature_accessory"], "corporate lanyard badge")

    def test_accessory_absent_from_hook_entirely_is_kept(self) -> None:
        result = _blank_event_derived_accessories(REAL_214377AC_BLUEPRINT)
        agrawal = next(
            c for c in result["character_descriptors"] if c["name"] == "Parag Agrawal"
        )
        self.assertEqual(agrawal["signature_accessory"], "wire-rimmed glasses")

    def test_no_characters_is_a_pure_no_op(self) -> None:
        blueprint = {"hook": "a sink appears", "major_turns": [], "character_descriptors": []}
        self.assertIs(_blank_event_derived_accessories(blueprint), blueprint)

    def test_falsy_blueprint_is_a_pure_no_op(self) -> None:
        self.assertIsNone(_blank_event_derived_accessories(None))
        self.assertEqual(_blank_event_derived_accessories({}), {})

    def test_no_blanking_needed_returns_the_same_object(self) -> None:
        blueprint = {
            "hook": "nothing relevant here",
            "major_turns": [],
            "character_descriptors": [
                {"name": "Ada Lovelace", "signature_accessory": "ink-stained gloves"},
            ],
        }
        self.assertIs(_blank_event_derived_accessories(blueprint), blueprint)

    def test_input_blueprint_is_never_mutated(self) -> None:
        original_descriptor = REAL_214377AC_BLUEPRINT["character_descriptors"][0]
        original_accessory = original_descriptor["signature_accessory"]
        _blank_event_derived_accessories(REAL_214377AC_BLUEPRINT)
        self.assertEqual(original_descriptor["signature_accessory"], original_accessory)


if __name__ == "__main__":
    unittest.main()
