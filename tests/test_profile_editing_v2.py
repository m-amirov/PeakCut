import unittest

from studio import editing_profile, narrative_pacing as pacing, signature_captions as old
from studio import signature_captions_v2 as sig


def options(**kwargs):
    return {"profile_editing_policy": editing_profile.PACING_POLICY,
            "product_profile": "cinematic-story-v3", "edit_mode": "cinematic_story",
            "duration_mode": "adaptive", **kwargs}


def measure(text, size):
    return len(text) * size * 0.62


def cues(parts):
    return {"status": "lexical_proxy", "patterns": ["turn_reaction"],
            "cues": ["turn"]}


def fixture():
    return [
        {"id": "a", "dialogue_units": [{"id": "u", "text": "На самом деле", "complete": True, "start": 1, "end": 2}]},
        {"id": "gap", "block_type": "visual_interlude", "source_start": 2, "source_end": 5,
         "safe_interlude_evidence": {"status": "measured"}},
        {"id": "b", "dialogue_units": [{"id": "v", "text": "Не может быть!", "complete": True, "start": 5, "end": 6}]},
    ]


def variant(end, start=2):
    return {"variant_id": "gap:1", "block_id": "gap", "eligible": True, "variant_kind": "visual_interlude",
            "source_intervals": [{"source_in": start, "source_out": end,
                                  "dialogue_boundary_evidence": {"status": "measured"}}]}


def foreground(ass):
    return [row for row in ass.splitlines() if row.startswith("Dialogue: 1,")]


class V2Tests(unittest.TestCase):
    def test_pacing_prefers_bounded_attached_pause(self):
        blocks = fixture()
        context = pacing.build_context(blocks, options(), cues, 1.1)
        evaluate = lambda v: pacing.preference(v, blocks[1], context, lambda *args: True)
        useful = evaluate(variant(2.88))
        self.assertEqual(useful["profile"], "reaction_dialogue")
        self.assertEqual(useful["output_seconds"], 0.8)
        self.assertGreater(useful["score"], evaluate(variant(4.99))["score"])
        self.assertGreater(useful["score"], evaluate(variant(3.88, 3))["score"])
        self.assertEqual(useful["artistic_acceptance"], "NOT_RUN")

    def test_never_rewards_unproven_or_required_speech(self):
        blocks = fixture()
        context = pacing.build_context(blocks, options(), cues)
        self.assertIsNone(pacing.preference(variant(2.8), blocks[1], context, lambda *args: False))
        self.assertIsNone(pacing.preference({**variant(2.8), "required_dialogue_unit_ids": ["u"]},
                                           blocks[1], context, lambda *args: True))
        self.assertIsNone(pacing.preference(variant(5.1), blocks[1], context, lambda *args: True))

    def test_legacy_and_fixed_disabled(self):
        for opt in (options(profile_editing_policy="auto_v1"), options(duration_mode="fixed"),
                    options(edit_mode="action_edit")):
            self.assertEqual(pacing.build_context(fixture(), opt, cues), {})

    def test_actual_report_has_only_selected_variants(self):
        blocks = fixture()
        ctx = pacing.build_context(blocks, options(), cues)
        v = variant(2.8)
        v["narrative_pacing"] = pacing.preference(v, blocks[1], ctx, lambda *args: True)
        plan = {"semantic_timeline": {"source_intervals": [{"variant_id": v["variant_id"]}]},
                "semantic_block_capacity_variants": [{"block_id": "gap", "variants": [v]}],
                "segments": [{"semantic_block_id": "gap", "timeline_in": 3, "timeline_out": 3.7}]}
        report = pacing.report(plan)
        self.assertEqual(report["scored_variant_count"], 1)
        self.assertEqual(report["selected_pause_variants"][0]["actual_output_seconds_for_block"], 0.7)

    def test_v2_animation_and_v1_unchanged(self):
        words = [{"w": "Ответ", "s": .101, "e": .5}, {"w": "нет", "s": .7, "e": .9}]
        ass = sig.build_ass(words, 2, measure)
        rows = foreground(ass)
        self.assertIn("Montserrat ExtraBold", ass)
        self.assertIn("\\move(", rows[0])
        self.assertIn("\\t(0,100,", rows[0])
        self.assertEqual(rows[0].split(",")[1], "0:00:00.11")
        self.assertEqual(rows[1].split(",")[1], "0:00:00.70")
        self.assertIn("Noto Sans", old.build_ass(words, 2, measure))
        self.assertNotIn("\\move(", old.build_ass(words, 2, measure))

    def test_short_word_and_simultaneous_boundary_not_lost(self):
        words = [{"w": "да", "s": .1, "e": .13}] + [
            {"w": "слово", "s": .5, "e": .8} for _ in range(6)]
        rows = foreground(sig.build_ass(words, 2, measure))
        self.assertEqual(len(rows), len(words))
        self.assertIn("\\pos(", rows[0])
        self.assertNotIn("\\move(", rows[0])
        self.assertTrue(all(row.split(",")[1] == "0:00:00.50" for row in rows[1:]))

    def test_long_word_and_profanity_preserved(self):
        words = [{"w": "сверхдлинноеслово" * 8, "s": .1, "e": .7},
                 {"w": "блядь", "s": .8, "e": 1}]
        rows = foreground(sig.build_ass(words, 2, measure))
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0].endswith(words[0]["w"].upper()))
        self.assertTrue(rows[1].endswith("БЛЯДЬ"))


if __name__ == "__main__":
    unittest.main()
