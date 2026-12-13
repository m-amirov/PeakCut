"""Check actual planner, caption and music call paths (no media/provider work)."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
import hashlib
import json
from unittest.mock import patch

from studio import cinematic, editing_profile, render, signature_captions, signature_captions_v2, signature_captions_v21, signature_captions_v3, signature_captions_v4


class EditingProfileIntegrationTests(unittest.TestCase):
    def test_new_and_saved_options_have_distinct_policy(self):
        new = cinematic.normalize_options(cinematic.story_product_options({}))
        self.assertEqual(new["profile_editing_policy"], editing_profile.PACING_POLICY)
        old = dict(new)
        del old["profile_editing_policy"]
        self.assertEqual(cinematic.normalize_options(old)["profile_editing_policy"], editing_profile.LEGACY_POLICY)
        self.assertEqual(new["caption_render_policy"], signature_captions_v4.VERSION)
        self.assertEqual(cinematic.normalize_options({**new, "caption_render_policy": signature_captions_v2.VERSION})["caption_render_policy"], signature_captions_v21.VERSION)
        self.assertEqual(cinematic.normalize_options({**new, "caption_render_policy": signature_captions_v3.LEGACY_VERSION})["caption_render_policy"], signature_captions_v3.VERSION)
        del old["caption_render_policy"]
        self.assertEqual(cinematic.normalize_options(old)["caption_render_policy"], signature_captions_v3.VERSION)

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
        self.assertEqual(result["caption_render_policy"], signature_captions_v4.VERSION)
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
            with patch.object(render, "build_ass", side_effect=AssertionError("legacy Story render")):
                self.assertIn("Oswald", cinematic._build_story_caption_ass(words, {"total_duration": 40}, opts))

    def test_direct_render_stage_ignores_cached_ass_and_forged_current_marker(self):
        opts = cinematic.normalize_options(cinematic.story_product_options({}))
        words = [{"w": "Нет", "s": .1, "e": .4}, {"w": "ответ", "s": .5, "e": .9}]
        for policy in (None, "legacy", signature_captions.VERSION, signature_captions_v2.VERSION, signature_captions_v21.VERSION, signature_captions_v3.VERSION, signature_captions_v3.LEGACY_VERSION):
            with self.subTest(policy=policy), TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "old"
                target = root / "new"
                source.mkdir()
                target.mkdir()
                old_ass = source / "captions.ass"
                old_ass.write_text("OLD ASS", encoding="utf-8")
                (source / "captions-timeline.json").write_text(json.dumps({
                    "render_policy": signature_captions_v21.VERSION,
                    "words": [{"w": "WRONG", "s": 0, "e": 1}],
                }), encoding="utf-8")
                (target / "captions.ass").write_text("STALE DESTINATION", encoding="utf-8")
                (target / "captions-timeline.json").write_text("{}", encoding="utf-8")
                saved = {"total_duration": 40, "caption_render_policy": policy,
                         "retained_dialogue_timeline": {"words": deepcopy(words), "phrases": [], "audio_windows": []}}
                snapshot = deepcopy(saved)
                local_plan = dict(saved)
                with patch.object(render, "install_fonts"), patch.object(render._Font, "get") as font, \
                     patch.object(render, "build_ass", side_effect=AssertionError("legacy Story render")):
                    font.return_value.hook_width.side_effect = lambda text, size: len(text) * size * .65
                    ass, timeline = cinematic._stage_current_render_captions(local_plan, opts, old_ass, target / "result.mp4")
                data = json.loads(timeline.read_text(encoding="utf-8"))
                payload = ass.read_bytes()
                expected_policy = (signature_captions_v4.VERSION if policy is None else
                                   signature_captions_v3.VERSION if policy in (signature_captions_v3.VERSION, signature_captions_v3.LEGACY_VERSION)
                                   else signature_captions_v21.VERSION)
                expected_font = b"Oswald" if expected_policy in (signature_captions_v3.VERSION, signature_captions_v4.VERSION) else b"Montserrat Black"
                self.assertIn(expected_font, payload)
                self.assertNotIn(b"OLD ASS", payload)
                self.assertNotIn(b"WRONG", payload)
                self.assertEqual(data["render_policy"], expected_policy)
                self.assertEqual(data["ass_sha256"], hashlib.sha256(payload).hexdigest())
                self.assertEqual(local_plan["captions"]["position"], "signature")
                self.assertEqual(old_ass.read_text(encoding="utf-8"), "OLD ASS")
                self.assertEqual(saved, snapshot)



if __name__ == "__main__":
    unittest.main()
