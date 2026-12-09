"""Check actual planner, caption and music call paths (no media/provider work)."""
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import cinematic, editing_profile, render


class EditingProfileIntegrationTests(unittest.TestCase):
    def test_new_and_saved_options_have_distinct_policy(self):
        new = cinematic.normalize_options(cinematic.story_product_options({}))
        self.assertEqual(new["profile_editing_policy"], editing_profile.AUTO_POLICY)
        old = dict(new)
        del old["profile_editing_policy"]
        self.assertEqual(cinematic.normalize_options(old)["profile_editing_policy"], editing_profile.LEGACY_POLICY)

    def test_planner_binds_only_final_selected_units(self):
        options = cinematic.normalize_options(cinematic.story_product_options({}))
        plan = {"segments": [{"required_dialogue_unit_ids": ["a", "b"]}],
                "semantic_dialogue_units": [
                    {"id": "a", "complete": True, "start": 1, "end": 2, "text": "Почему?"},
                    {"id": "b", "complete": True, "start": 3, "end": 4, "text": "Вот почему."},
                    {"id": "other", "complete": True, "start": 5, "end": 6, "text": "Не может быть!"}]}
        with patch.object(cinematic, "_make_semantic_plan", return_value=plan):
            result = cinematic.make_plan(Path("unused.mp4"), {"duration": 120}, [], options,
                                         None, None, "", [], events=[{"id": "e"}])
        self.assertEqual(result["editing_profile"]["name"], "reveal_dialogue")
        self.assertEqual(result["editing_profile"]["source_unit_ids"], ["a", "b"])

    def test_music_filter_uses_saved_profile_without_changing_gain(self):
        opts = {"audio_mode": "dialogue_music", "audio_ducking": False, "music_volume_db": -8}
        plan = {"editing_profile": {"version": editing_profile.VERSION, "name": "emotional"}}
        graph = cinematic._music_filter(plan, opts, 0, 40)
        self.assertIn("afade=t=in:st=0:d=0.550", graph)
        self.assertIn("afade=t=out:st=39.200:d=0.800", graph)
        self.assertIn("volume=-8.00dB", graph)
        self.assertIn("afade=t=in:st=0:d=0.350", cinematic._music_filter({}, opts, 0, 40))

    def test_russian_caption_grouping_uses_saved_profile(self):
        style = cinematic._caption_style({"caption_language": "ru"})
        plan = {"editing_profile": {"version": editing_profile.VERSION, "name": "reaction_dialogue"}}
        with patch.object(render._Font, "get"), patch.object(render, "_groups", return_value=[]) as groups:
            render.build_ass([], 0, 40, "", style, [], 300, 1510,
                             show_hook=False, script="ru", **editing_profile.caption_grouping(plan))
            groups.assert_called_once_with([], 3, max_chars=24)
            groups.reset_mock()
            render.build_ass([], 0, 40, "", style, [], 300, 1510, show_hook=False, script="ru")
            groups.assert_called_once_with([], 5, max_chars=28)


if __name__ == "__main__":
    unittest.main()
