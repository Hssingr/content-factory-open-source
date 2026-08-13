"""Runtime proof for the sentence-boundary extension fix — live-canary,
content 464d920b-d149-4be4-921e-ee380cfd49d5 (a real Solo Short render,
independently cross-checked against a fresh ChatGPT review).

Root cause: `_resolve_boundaries()` never uses a beat's own `end_hint` to
compute `audio_end_ms` — only `start_hint` matches ever become anchors, and
a real anchor's end is simply wherever the NEXT beat's (possibly
interpolated) start lands. When that next beat is an unmatched fallback,
its start is a proportional, suggested-duration-weighted guess with no
awareness of whether the CURRENT beat's own sentence has actually finished.

`_extend_real_anchors_to_sentence_end()` fixes this deterministically, no AI
call: probes the real Whisper words already playing during a real-anchor
beat's own span, locates that probe in the real (punctuated) voice_script,
and — when the sentence continues past the probe and the next beat is an
unmatched fallback — extends the beat's end to the sentence's real end in
the Whisper transcript, bounded to `_SENTENCE_EXTENSION_MAX_MS`.

No live external API calls anywhere (CLAUDE.md §19.1).
"""

import unittest

from app.agents.agent4_visuals.subagents.storyboard import (
    _SENTENCE_EXTENSION_MAX_MS,
    _ends_sentence,
    _extend_real_anchors_to_sentence_end,
    _first_flat_index_at_or_after,
)


def _section(order: int, start: int, end: int, *, missing: bool = False) -> dict:
    return {
        "beat_order": order,
        "audio_start_ms": start,
        "audio_end_ms": end,
        "script_text_missing": missing,
    }


def _whisper_words(triples: list[tuple[str, int, int]]) -> list[dict]:
    return [{"word": w, "start": s / 1000, "end": e / 1000} for w, s, e in triples]


class EndsSentenceTest(unittest.TestCase):
    def test_terminal_punctuation_variants(self):
        self.assertTrue(_ends_sentence("sight."))
        self.assertTrue(_ends_sentence("sight!"))
        self.assertTrue(_ends_sentence("sight?"))
        self.assertTrue(_ends_sentence('sight."'))
        self.assertTrue(_ends_sentence("sight.'"))

    def test_non_terminal_words(self):
        self.assertFalse(_ends_sentence("sight"))
        self.assertFalse(_ends_sentence("sight,"))
        self.assertFalse(_ends_sentence("Mr"))


class FirstFlatIndexAtOrAfterTest(unittest.TestCase):
    def test_finds_first_index_at_or_after(self):
        flat = [("a", "a", 0, 100), ("b", "b", 100, 200), ("c", "c", 200, 300)]
        self.assertEqual(_first_flat_index_at_or_after(flat, 150), 2)
        self.assertEqual(_first_flat_index_at_or_after(flat, 0), 0)
        self.assertEqual(_first_flat_index_at_or_after(flat, 1000), 3)


class ExtendRealAnchorsToSentenceEndSyntheticTest(unittest.TestCase):
    """Synthetic, minimal reproductions of the defect shape."""

    def _sentence_pairs(self):
        words = ["He", "opened", "the", "door", "and", "stepped", "inside",
                  "quietly", "Then", "he", "stopped"]
        pairs = []
        t = 0
        for w in words:
            pairs.append((w, t, t + 300))
            t += 300
        return pairs

    def test_extends_a_real_anchor_that_ends_mid_sentence(self):
        voice_script = "He opened the door and stepped inside quietly. Then he stopped."
        pairs = self._sentence_pairs()
        wt = _whisper_words(pairs)
        door_end = pairs[3][2]  # "door" ends mid-sentence
        quietly_end = pairs[7][2]  # "quietly." — real sentence end
        # beat 1 has plenty of room (4000ms wide) so the full extension
        # completes without engaging the min-remaining-span clamp — that
        # clamp gets its own dedicated tests below.
        sections = [
            _section(0, 0, door_end, missing=False),
            _section(1, door_end, 4000, missing=True),
        ]
        extended = _extend_real_anchors_to_sentence_end(sections, voice_script, wt, "en")
        self.assertEqual(extended[0]["audio_end_ms"], quietly_end)
        self.assertEqual(extended[1]["audio_start_ms"], quietly_end)
        self.assertGreater(extended[0]["audio_end_ms"], extended[0]["audio_start_ms"])
        self.assertGreater(extended[1]["audio_end_ms"], extended[1]["audio_start_ms"])
        self.assertAlmostEqual(
            extended[0]["duration_sec"], (quietly_end - 0) / 1000, places=3,
        )

    def test_extension_is_clamped_to_preserve_a_minimum_next_beat_span(self):
        # Live-canary fix (content 90f2cbcd-74a9-401e-a17f-f75c1113253d): a
        # real production run showed an unclamped extension push the next
        # (fallback) beat's start PAST its own already-fixed end, inverting
        # it ("Section 22: end <= start (81784 <= 82540)") and failing the
        # entire render. beat 1's own original span here (2000ms) is
        # narrower than the natural extension would need (1200ms, from
        # door_end=1200 to quietly_end=2400) once the 1500ms floor
        # (`_HOLD_CAP_MIN_REMAINING_SPAN_MS`) is reserved — the extension
        # must stop short of the full sentence end rather than invert beat 1.
        voice_script = "He opened the door and stepped inside quietly. Then he stopped."
        pairs = self._sentence_pairs()
        wt = _whisper_words(pairs)
        door_end = pairs[3][2]  # 1200
        sections = [
            _section(0, 0, door_end, missing=False),
            _section(1, door_end, door_end + 2000, missing=True),  # narrow: 3200
        ]
        extended = _extend_real_anchors_to_sentence_end(sections, voice_script, wt, "en")
        self.assertEqual(extended[0]["audio_end_ms"], extended[1]["audio_start_ms"])
        self.assertGreater(extended[0]["audio_end_ms"], extended[0]["audio_start_ms"])
        self.assertGreater(extended[1]["audio_end_ms"], extended[1]["audio_start_ms"])
        # Beat 1 must keep exactly the 1500ms floor, never less — an exact
        # assertion (not just ">= 1000") so a future accidental revert of
        # the floor constant itself would be caught here.
        self.assertEqual(
            extended[1]["audio_end_ms"] - extended[1]["audio_start_ms"], 1500,
        )
        # The clamp must have actually engaged (extension stopped short of
        # the full natural sentence end at 2400).
        self.assertLess(extended[0]["audio_end_ms"], 2400)
        self.assertEqual(extended[0]["audio_end_ms"], 1700)

    def test_no_extension_when_next_beat_has_no_room_at_all(self):
        # beat 1's own original span (300ms) is already below the 1500ms
        # floor — there is no room to extend into it at all, so beat 0 must
        # be left completely unchanged.
        voice_script = "He opened the door and stepped inside quietly. Then he stopped."
        pairs = self._sentence_pairs()
        wt = _whisper_words(pairs)
        door_end = pairs[3][2]
        sections = [
            _section(0, 0, door_end, missing=False),
            _section(1, door_end, door_end + 300, missing=True),
        ]
        extended = _extend_real_anchors_to_sentence_end(sections, voice_script, wt, "en")
        self.assertEqual(extended[0]["audio_end_ms"], door_end)
        self.assertEqual(extended[1]["audio_start_ms"], door_end)
        self.assertGreater(extended[1]["audio_end_ms"], extended[1]["audio_start_ms"])

    def test_no_extension_when_already_at_sentence_boundary(self):
        voice_script = "He opened the door and stepped inside quietly. Then he stopped."
        pairs = self._sentence_pairs()
        wt = _whisper_words(pairs)
        quietly_end = pairs[7][2]
        sections = [
            _section(0, 0, quietly_end, missing=False),
            _section(1, quietly_end, 3300, missing=True),
        ]
        extended = _extend_real_anchors_to_sentence_end(sections, voice_script, wt, "en")
        self.assertEqual(extended[0]["audio_end_ms"], quietly_end)
        self.assertEqual(extended[1]["audio_start_ms"], quietly_end)

    def test_no_extension_when_next_beat_is_also_a_real_anchor(self):
        voice_script = "He opened the door and stepped inside quietly. Then he stopped."
        pairs = self._sentence_pairs()
        wt = _whisper_words(pairs)
        door_end = pairs[3][2]
        sections = [
            _section(0, 0, door_end, missing=False),
            _section(1, door_end, 3300, missing=False),
        ]
        extended = _extend_real_anchors_to_sentence_end(sections, voice_script, wt, "en")
        self.assertEqual(extended[0]["audio_end_ms"], door_end)
        self.assertEqual(extended[1]["audio_start_ms"], door_end)

    def test_no_extension_when_current_beat_is_itself_a_fallback(self):
        voice_script = "He opened the door and stepped inside quietly. Then he stopped."
        pairs = self._sentence_pairs()
        wt = _whisper_words(pairs)
        door_end = pairs[3][2]
        sections = [
            _section(0, 0, door_end, missing=True),
            _section(1, door_end, 3300, missing=True),
        ]
        extended = _extend_real_anchors_to_sentence_end(sections, voice_script, wt, "en")
        self.assertEqual(extended[0]["audio_end_ms"], door_end)
        self.assertEqual(extended[1]["audio_start_ms"], door_end)

    def test_bounded_by_max_extension_ms(self):
        # A sentence that continues far past the cap must not be extended.
        words = ["He", "opened", "the", "door"] + [f"word{i}" for i in range(30)] + ["stopped."]
        voice_script = " ".join(words)
        pairs = []
        t = 0
        for w in words:
            pairs.append((w, t, t + 300))
            t += 300
        wt = _whisper_words(pairs)
        door_end = pairs[3][2]
        sections = [
            _section(0, 0, door_end, missing=False),
            _section(1, door_end, pairs[-1][2] + 300, missing=True),
        ]
        extended = _extend_real_anchors_to_sentence_end(
            sections, voice_script, wt, "en", max_extension_ms=_SENTENCE_EXTENSION_MAX_MS,
        )
        # Either no extension, or one bounded to within max_extension_ms —
        # never all the way out to "stopped." (over 9 seconds away).
        self.assertLessEqual(
            extended[0]["audio_end_ms"] - door_end, _SENTENCE_EXTENSION_MAX_MS,
        )

    def test_no_op_with_fewer_than_two_sections(self):
        sections = [_section(0, 0, 1000, missing=False)]
        extended = _extend_real_anchors_to_sentence_end(sections, "He opened the door.", [], "en")
        self.assertEqual(extended, sections)

    def test_does_not_mutate_input_sections(self):
        voice_script = "He opened the door and stepped inside quietly. Then he stopped."
        pairs = self._sentence_pairs()
        wt = _whisper_words(pairs)
        door_end = pairs[3][2]
        sections = [
            _section(0, 0, door_end, missing=False),
            _section(1, door_end, 3300, missing=True),
        ]
        original_end = sections[0]["audio_end_ms"]
        _extend_real_anchors_to_sentence_end(sections, voice_script, wt, "en")
        self.assertEqual(sections[0]["audio_end_ms"], original_end)


class RealContent464d920bRegressionTest(unittest.TestCase):
    """Real voice_script text and real Whisper word timings (taken directly
    from the persisted AudioFile row) for content
    464d920b-d149-4be4-921e-ee380cfd49d5, reproducing both live-canary
    defects this fix addresses.
    """

    def test_orange_sight_sentence_no_longer_cut_short(self):
        # Real excerpt of the persisted voice_script.
        voice_script = (
            "His brother Langley refused doctors, feeding him roughly a hundred "
            "oranges a week, convinced it would restore his sight. Langley hoarded "
            "everything: newspapers, furniture, even a dismantled car."
        )
        # Real Whisper word timings (ms) for this exact span.
        whisper_pairs = [
            ("His", 26240, 26540), ("brother", 26540, 26800), ("Langley", 26800, 27280),
            ("refused", 27280, 27920), ("doctors", 27920, 28520),
            ("feeding", 29140, 29140), ("him", 29140, 29420), ("roughly", 29420, 29740),
            ("a", 29740, 30340), ("hundred", 30340, 30340), ("oranges", 30340, 30740),
            ("a", 30740, 31340), ("week", 31340, 31340),
            ("convinced", 32100, 32100), ("it", 32100, 32340), ("would", 32340, 32660),
            ("restore", 32660, 32920), ("his", 32920, 33440), ("sight", 33440, 33540),
            ("Langley", 34780, 34780), ("hoarded", 34780, 35200), ("everything", 35180, 35940),
        ]
        wt = _whisper_words(whisper_pairs)

        # The real persisted beats: beat 6 (real anchor, the "Langley's
        # determined face" reaction shot) ends at 33100ms — before "sight"
        # (which the real transcript shows ending at 33540ms) has finished.
        # Beat 7 (a fallback with no anchor of its own) starts immediately.
        sections = [
            _section(6, 32100, 33100, missing=False),
            _section(7, 33100, 35100, missing=True),
        ]
        extended = _extend_real_anchors_to_sentence_end(sections, voice_script, wt, "en")

        # Beat 6 now holds until "sight" really finishes; beat 7 starts there.
        self.assertEqual(extended[0]["audio_end_ms"], 33540)
        self.assertEqual(extended[1]["audio_start_ms"], 33540)
        self.assertGreater(extended[1]["audio_end_ms"], extended[1]["audio_start_ms"])

    def test_buried_body_sentence_no_longer_cut_short(self):
        # Real excerpt: the "body buried under newspapers" discovery sentence.
        voice_script = (
            "Then, ten feet from where Homer died, they find a body buried under "
            "fallen newspapers and junk. It's Langley, killed by his own tripwire "
            "while crawling to feed his brother."
        )
        whisper_pairs = [
            ("10", 62280, 62560), ("feet", 62560, 62780), ("from", 62780, 63040),
            ("where", 63040, 63400), ("Homer", 63400, 63460), ("died", 63460, 63900),
            ("they", 64340, 64480), ("find", 64480, 64700), ("a", 64700, 64880),
            ("body", 64880, 65180), ("buried", 65180, 65620), ("under", 65620, 65980),
            ("fallen", 65980, 66360), ("newspapers", 66360, 66980), ("and", 66980, 67360),
            ("junk", 67360, 67580), ("It's", 68120, 68440), ("Langley", 68440, 68700),
        ]
        wt = _whisper_words(whisper_pairs)

        # The real persisted beats: beat 16 (real anchor, the correct
        # "body uncovered under newspapers" image) ends at 65348ms — while
        # "buried under fallen newspapers and junk" doesn't finish until
        # 67580ms. Beat 17 (a fallback showing an unrelated flashback moment
        # — Langley setting the trap, a different point in the story) starts
        # immediately, landing squarely inside the still-ongoing "body
        # discovery" narration — independently flagged by a fresh ChatGPT
        # review as an over-edited sequence. Beat 17's own real end (67348)
        # is itself only 2000ms past its start — narrower than the full
        # natural extension (2232ms) would need once the 1500ms floor
        # (`_HOLD_CAP_MIN_REMAINING_SPAN_MS`) is reserved, so this same real
        # content was ALSO a live inversion risk (the exact class of bug
        # that failed content 90f2cbcd) — the min-remaining-span clamp
        # correctly stops the extension short instead.
        sections = [
            _section(16, 64340, 65348, missing=False),
            _section(17, 65348, 67348, missing=True),
        ]
        extended = _extend_real_anchors_to_sentence_end(sections, voice_script, wt, "en")

        # Beat 16 extends as far as it safely can — up to 1500ms before
        # beat 17's own real end (67348 - 1500 = 65848) — rather than all
        # the way to the full sentence end (67580), which would have
        # inverted beat 17.
        self.assertEqual(extended[0]["audio_end_ms"], 65848)
        self.assertEqual(extended[1]["audio_start_ms"], 65848)
        self.assertEqual(
            extended[1]["audio_end_ms"] - extended[1]["audio_start_ms"], 1500,
        )
        self.assertGreater(extended[1]["audio_end_ms"], extended[1]["audio_start_ms"])


if __name__ == "__main__":
    unittest.main()
