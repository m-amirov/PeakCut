import unittest
from copy import deepcopy

from studio import editing_profile as profile


def selected_plan():
    return {"segments": [{"required_dialogue_unit_ids": ["a", "b"]},
                         {"required_dialogue_unit_ids": ["a"]}],
            "semantic_dialogue_units": [
                {"id": "b", "complete": True, "text": "Ответ", "start": 20, "end": 22},
                {"id": "a", "complete": True, "text": "Вопрос", "start": 10, "end": 12},
                {"id": "a", "complete": True, "text": "Дубликат", "start": 10, "end": 12},
                {"id": "unused", "complete": True, "text": "Постороннее", "start": 30, "end": 32},
            ]}


def opts(**extra):
    return {"profile_editing_policy": "auto_v1", "product_profile": "cinematic-story-v3",
            "edit_mode": "cinematic_story", "duration_mode": "adaptive", **extra}


def evidence(*patterns):
    return lambda words: {"status": "lexical_proxy", "patterns": list(patterns)}


class EditingProfileTests(unittest.TestCase):
    def test_only_selected_complete_units_in_source_order(self):
        plan = selected_plan()
        original = deepcopy(plan)
        received = []
        def assess(words):
            received.extend(words)
            return {"status": "lexical_proxy", "patterns": ["question_reveal"]}
        p = profile.build_profile(plan, opts(), assess)
        self.assertEqual(received, ["Вопрос", "Ответ"])
        self.assertEqual(p["source_unit_ids"], ["a", "b"])
        self.assertEqual(plan, original)
        self.assertEqual(p["name"], "reveal_dialogue")

    def test_reaction_proxy_does_not_claim_comedy(self):
        p = profile.build_profile(selected_plan(), opts(), evidence("turn_reaction"))
        self.assertEqual(p["name"], "reaction_dialogue")
        self.assertEqual(p["origin"], "weak_local_dialogue_proxy")
        self.assertEqual(p["artistic_acceptance"], "NOT_RUN")

    def test_neutral_without_ordered_evidence(self):
        for f in (evidence(), lambda words: {"status": "insufficient_text", "patterns": ["question_reveal"]}):
            self.assertEqual(profile.build_profile(selected_plan(), opts(), f)["name"], "neutral")
        self.assertEqual(profile.build_profile({}, opts(), evidence("turn_reaction"))["name"], "neutral")

    def test_user_preset_is_style_not_semantic_classification(self):
        for preset, name in (("emotional", "emotional"), ("phonk_aura", "aura")):
            options = opts(visual_preset=preset, music_volume_db=-8, caption_size=104)
            old = deepcopy(options)
            p = profile.build_profile(selected_plan(), options, evidence("question_reveal"))
            self.assertEqual((p["name"], p["origin"]), (name, "user_visual_preset"))
            self.assertEqual(options, old)

    def test_legacy_and_other_modes_unchanged(self):
        for options in (opts(profile_editing_policy="legacy"), opts(duration_mode="fixed"),
                        opts(product_profile=""), opts(edit_mode="action_edit")):
            self.assertIsNone(profile.build_profile(selected_plan(), options, evidence("turn_reaction")))
        self.assertIsNone(profile.build_profile({"active_speaker_vertical_required": True}, opts(), evidence()))

    def test_effective_caption_and_music_policy(self):
        plan = selected_plan()
        plan["editing_profile"] = profile.build_profile(plan, opts(), evidence("turn_reaction"))
        self.assertEqual(profile.caption_grouping(plan), {"ru_group_words": 3, "ru_group_chars": 24})
        self.assertEqual(profile.music_fades(plan), (0.2, 0.35))
        words = [{"w": "Танжарин"}, {"w": "другой"}]
        self.assertEqual(profile.caption_highlights(words, plan), [])
        self.assertEqual(profile.caption_highlights(words, {}), ["Танжарин", "другой"])
        self.assertEqual(profile.music_fades({}), (0.35, 0.5))
        self.assertEqual(profile.caption_grouping({}), {})

    def test_unknown_persisted_version_does_not_apply(self):
        p = {"editing_profile": {"version": "future", "name": "aura"}}
        self.assertEqual(profile.caption_grouping(p), {})
        self.assertEqual(profile.music_fades(p), (0.35, 0.5))

    def test_invalid_or_incomplete_units_are_not_evidence(self):
        p = selected_plan()
        p["semantic_dialogue_units"][0]["end"] = float("nan")
        p["semantic_dialogue_units"][1]["complete"] = False
        p["semantic_dialogue_units"][2]["complete"] = False
        self.assertEqual(profile.selected_dialogue(p), [])
        self.assertEqual(profile.build_profile(p, opts(), evidence("turn_reaction"))["name"], "neutral")


if __name__ == "__main__":
    unittest.main()
