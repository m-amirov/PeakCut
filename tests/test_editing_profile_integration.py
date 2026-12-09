"""Check actual planner, caption and music call paths (no media/provider work)."""
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import cinematic, editing_profile, render, signature_captions, signature_captions_v2, signature_captions_v21


class EditingProfileIntegrationTests(unittest.TestCase):
    def test_new_and_saved_options_have_distinct_policy(self):
        new = cinematic.normalize_options(cinematic.story_product_options({}))
        self.assertEqual(new["profile_editing_policy"], editing_profile.PACING_POLICY)
        old = dict(new)
        del old["profile_editing_policy"]
        self.assertEqual(cinematic.normalize_options(old)["profile_editing_policy"], editing_profile.LEGACY_POLICY)
        self.assertEqual(new["caption_render_policy"], signature_captions_v21.VERSION)
        self.assertEqual(cinematic.normalize_options({**new, "caption_render_policy": signature_captions_v2.VERSION})["caption_render_policy"], signature_captions_v2.VERSION)
        del old["caption_render_policy"]
        self.assertEqual(cinematic.normalize_options(old)["caption_render_policy"], signature_captions.LEGACY)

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
        self.assertEqual(result["caption_render_policy"], signature_captions_v21.VERSION)
        self.assertIn("narrative_pacing", result)

    def test_music_filter_uses_saved_profile_without_changing_gain(self):
        opts = {"audio_mode": "dialogue_music", "audio_ducking": False, "music_volume_db": -8}
        plan = {"editing_profile": {"version": editing_profile.VERSION, "name": "emotional"}}
        graph = cinematic._music_filter(plan, opts, 0, 40)
        self.assertIn("afade=t=in:st=0:d=0.550", graph)
        self.assertIn("afade=t=out:st=39.200:d=0.800", graph)
        self.assertIn("volume=-8.00dB", graph)
        self.assertIn("afade=t=in:st=0:d=0.350", cinematic._music_filter({}, opts, 0, 40))

    def test_caption_policy_is_independent_of_editorial_profile(self):
        opts = cinematic.normalize_options(cinematic.story_product_options({}))
        words = [{"w": "Слово", "s": 0.1, "e": 0.4}]
        base_plan = {"total_duration": 40, "caption_render_policy": signature_captions_v21.VERSION}
        with patch.object(render, "install_fonts"), patch.object(render._Font, "get") as font:
            font.return_value.hook_width.side_effect = lambda text, size: len(text) * size * 0.65
            a = cinematic._build_story_caption_ass(words, {**base_plan, "editing_profile": {"name": "reaction_dialogue"}}, opts)
            b = cinematic._build_story_caption_ass(words, {**base_plan, "editing_profile": {"name": "emotional"}}, opts)
            self.assertEqual(a, b)
            self.assertIn("СЛОВО", a)
            self.assertIn("Montserrat Black", a)
            for module in (signature_captions, signature_captions_v2):
                previous = {**base_plan, "caption_render_policy": module.VERSION}
                self.assertEqual(cinematic._build_story_caption_ass(words, previous, opts),
                                 module.build_ass(words, 40, font.return_value.hook_width))
            self.assertEqual(cinematic._caption_render_metadata(base_plan, opts)["position"], "signature")
            with patch.object(render, "build_ass", return_value="legacy") as legacy:
                self.assertEqual(cinematic._build_story_caption_ass(words, {"total_duration": 40}, opts), "legacy")
                legacy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
