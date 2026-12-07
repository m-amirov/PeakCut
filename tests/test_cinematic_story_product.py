"""Public single-profile contract; no provider calls or real media needed."""
import unittest
from studio import cinematic, cinematic_finishing


class StoryProductTests(unittest.TestCase):
    def test_fixed_profile_and_explicit_budget(self):
        o = cinematic.normalize_options(cinematic.story_product_options({
            "edit_mode": "action_edit", "audio_mode": "music_only",
            "caption_language": "en", "audio_language": "en", "music_source": "upload",
            "music_track_id": "trk-test", "caption_mode": "off", "mirror_video": False,
            "ai_mode": "disabled", "planning_mode": "semantic_director",
            "director_budget_permission": False, "smart_reframe": False,
            "visual_preset": "dark_cinematic", "caption_color": "#12ab34",
        }))
        self.assertEqual(o["edit_mode"], "cinematic_story")
        self.assertEqual(o["planning_mode"], "stage6c5")
        self.assertEqual(o["music_source"], "library")
        self.assertEqual(o["music_track_id"], "trk-test")
        self.assertEqual(o["audio_mode"], "dialogue_music")
        self.assertEqual(o["caption_mode"], "all_dialogue")
        self.assertEqual(o["audio_language"], "ru")
        self.assertEqual(o["caption_language"], "ru")
        self.assertEqual(o["edit_focus"], "auto")
        self.assertEqual(o["narrative_context_policy"], "allow_dialogue_context")
        self.assertEqual(o["ducking_depth_db"], 6)
        self.assertEqual(o["music_volume_db"], -5.5)
        self.assertEqual(o["ai_mode"], "enabled")
        self.assertTrue(o["mirror_video"])
        self.assertTrue(o["smart_reframe"])
        self.assertFalse(o["director_budget_permission"])
        self.assertEqual(o["caption_color"], "12AB34")
        self.assertTrue(o["effect_film_grain"])
        self.assertEqual(cinematic.normalize_options(o), o)

    def test_legacy_options_unchanged(self):
        o = cinematic.normalize_options({"edit_mode": "action_edit", "audio_mode": "music_only",
                                         "keep_original_dialogue": False})
        self.assertEqual(o["edit_mode"], "action_edit")
        self.assertFalse(o["mirror_video"])

    def test_russian_metadata_is_required(self):
        o = cinematic.normalize_options(cinematic.story_product_options({}))
        streams = [{"audio_ordinal": 0, "language": "eng"},
                   {"audio_ordinal": 1, "language": "rus"}]
        self.assertEqual(cinematic._selected_audio_stream({"audio_streams": streams}, o)["audio_ordinal"], 1)
        with self.assertRaises(ValueError):
            cinematic._selected_audio_stream({"audio_streams": streams[:1]}, o)

    def test_presets_have_distinct_render_grades_or_effects(self):
        grades = set()
        for preset in cinematic.STORY_PRODUCT_PRESETS:
            o = cinematic.normalize_options(cinematic.story_product_options({"visual_preset": preset}))
            grades.add((cinematic_finishing.visual_grade(o), tuple(o["effect_toggles"].items())))
        self.assertEqual(len(grades), len(cinematic.STORY_PRODUCT_PRESETS))


if __name__ == "__main__":
    unittest.main()
