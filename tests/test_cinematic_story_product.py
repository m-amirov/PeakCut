"""Public single-profile contract; no provider calls or real media needed."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from fastapi import HTTPException
from studio import cinematic, cinematic_api, cinematic_finishing


class StoryProductTests(unittest.TestCase):
    def test_payoff_policy_compatibility_and_same_music_filter(self):
        from studio import music_payoff
        current = cinematic.normalize_options(cinematic.story_product_options({}))
        self.assertEqual(current["sound_design_policy"], music_payoff.VERSION)
        old = dict(current)
        old.pop("sound_design_policy")
        self.assertEqual(cinematic.normalize_options(old)["sound_design_policy"], music_payoff.LEGACY)
        plan = {"product_profile": "cinematic-story-v3", "_music_payoff_design": {
            "gain_points": [[0, -2], [20, -2], [30, 0], [40, 0]]}}
        gain = music_payoff.volume_filter(plan["_music_payoff_design"])
        self.assertIn(gain, cinematic._music_filter(plan, current, 0, 40))
        self.assertNotIn(gain, cinematic._music_filter(plan, {**current, "sound_design_policy": "legacy"}, 0, 40))

    def test_initial_trajectory_reduction_keeps_unsampled_excursion(self):
        rows = [{"time": i / 6, "center_x": .3, "center_y": .5,
                 "box": {"x": .26, "y": .4, "w": .08, "h": .2}} for i in range(30)]
        compact = cinematic._trajectory_for_render(rows, maximum=24)
        omitted = next(i for i, row in enumerate(rows) if row not in compact)
        rows[omitted] = {**rows[omitted], "center_x": .75, "box": {"x": .71, "y": .4, "w": .08, "h": .2}}
        self.assertEqual(cinematic._story_render_trajectory(rows, 1920, 1080), rows)
        self.assertLess(len(cinematic._story_render_trajectory(
            [{**row, "center_x": .3, "box": {"x": .26, "y": .4, "w": .08, "h": .2}} for row in rows],
            1920, 1080)), len(rows))

    def test_story_trajectory_uses_extended_safe_bound_when_compact_path_is_unsafe(self):
        rows = [{"time": i / 6, "center_x": .5, "center_y": .5,
                 "box": {"x": .42, "y": .4, "w": .05, "h": .1}} for i in range(103)]
        rows[50] = {"time": 50 / 6, "center_x": .3, "center_y": .5,
                    "box": {"x": .25, "y": .4, "w": .05, "h": .1}}
        rendered = cinematic._story_render_trajectory(rows, 1920, 1080)
        self.assertEqual(len(rendered), 90)
        self.assertTrue(cinematic._reduced_trajectory_is_safe(rows, rendered, 1920, 1080))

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

    def test_story_caption_policy_is_explicit_and_legacy_options_stay_censored(self):
        new_story = cinematic.normalize_options(cinematic.story_product_options({}))
        self.assertEqual(new_story["caption_display_policy"], "story_preserve_profanity")
        word = [{"w": "пиздец", "s": 0.0, "e": 0.5}]
        self.assertEqual(cinematic._clean_caption_display_words(word, new_story)[0]["w"], "пиздец")
        legacy = cinematic.normalize_options({
            "product_profile": cinematic.STORY_PRODUCT_PROFILE,
            "duration": 45,
            "music_track_id": "trk-legacy",
        })
        self.assertEqual(legacy["caption_display_policy"], "legacy_censored")
        self.assertEqual(cinematic._clean_caption_display_words(word, legacy)[0]["w"], "кошмар")

    def test_visual_policy_is_explicit_and_saved_jobs_are_compatible(self):
        from studio import visual_editing, visual_finishing
        new = cinematic.normalize_options(cinematic.story_product_options({"effect_micro_zoom": False}))
        self.assertEqual(new["visual_editing_policy"], visual_finishing.POLICY)
        previous = cinematic.normalize_options(cinematic.story_product_options({"visual_editing_policy": visual_editing.VERSION}))
        self.assertEqual(previous["visual_editing_policy"], visual_editing.VERSION)
        self.assertFalse(new["effect_micro_zoom"])
        self.assertEqual(cinematic.normalize_options(new), new)
        saved = cinematic.normalize_options({"product_profile": cinematic.STORY_PRODUCT_PROFILE,
                                              "duration_mode": "adaptive"})
        self.assertEqual(saved["visual_editing_policy"], visual_editing.LEGACY)
        self.assertEqual(cinematic.normalize_options(saved), saved)
        disabled = cinematic.normalize_options(cinematic.story_product_options({"visual_preset": "off"}))
        self.assertEqual(disabled["visual_preset"], "off")
        self.assertFalse(disabled["effect_micro_zoom"])

    def test_climax_montage_opt_in_survives_story_normalization(self):
        options = cinematic.normalize_options(cinematic.story_product_options({
            "climax_montage_enabled": True,
        }))
        self.assertTrue(options["climax_montage_enabled"])
        self.assertTrue(cinematic.normalize_options(options)["climax_montage_enabled"])

    def test_explicit_audio_controls_and_batch_contract_are_preserved(self):
        o = cinematic.normalize_options(cinematic.story_product_options({
            "music_volume_db": -2.75, "ducking_depth_db": 8,
            "batch_count": 3, "batch_index": 1, "batch_total": 3,
        }))
        self.assertEqual(o["music_volume_db"], -2.75)
        self.assertEqual(o["ducking_depth_db"], 8.0)
        self.assertEqual((o["batch_count"], o["batch_index"], o["batch_total"]), (3, 1, 3))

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

    def test_story_metadata_does_not_use_character_edit_fallback(self):
        metadata = cinematic_finishing.production_export_metadata({}, {
            "edit_mode": "cinematic_story", "product_profile": cinematic.STORY_PRODUCT_PROFILE,
        })
        self.assertEqual(metadata["title"], "PeakCut — Cinematic Story")
        self.assertNotIn("Narrative Character", metadata["title"])
        self.assertNotIn("centered on Character", metadata["description"])

    def test_public_upload_normalizes_legacy_modes_and_retains_consent(self):
        with TemporaryDirectory() as tmp:
            incoming = Path(tmp) / "incoming.mkv"
            incoming.write_bytes(b"fixture")
            from types import SimpleNamespace
            with patch.object(cinematic_api, "_cinematic_upload", return_value=incoming), \
                 patch.object(cinematic_api.ctx, "uid", return_value="u_local"), \
                 patch.object(cinematic, "create_job", return_value={"id": "test"}) as create:
                cinematic_api.cinematic_upload_video(SimpleNamespace(filename="film.mkv"),
                    '{"edit_mode":"action_edit","audio_mode":"music_only","music_track_id":"trk-x","director_budget_permission":true}')
                options = cinematic.normalize_options(create.call_args.args[3])
                self.assertEqual(options["edit_mode"], "cinematic_story")
                self.assertEqual(options["audio_mode"], "dialogue_music")
                self.assertTrue(options["director_budget_permission"])
                self.assertEqual(options["director_budget_usd"], 0.20)
            self.assertFalse(incoming.exists())

    def test_public_upload_creates_independent_children_with_one_shared_budget(self):
        with TemporaryDirectory() as tmp:
            incoming = Path(tmp) / "incoming.mkv"
            incoming.write_bytes(b"fixture")
            from types import SimpleNamespace
            created = []

            def fake_create(_uid, _source, _filename, options):
                created.append(options)
                return {"id": f"child-{len(created)}"}

            with patch.object(cinematic_api, "_cinematic_upload", return_value=incoming), \
                 patch.object(cinematic_api.ctx, "uid", return_value="u_local"), \
                 patch.object(cinematic_api.config, "user_dir", return_value=Path(tmp) / "user"), \
                 patch.object(cinematic, "create_job", side_effect=fake_create), \
                 patch.object(cinematic, "get_job", return_value=None):
                response = cinematic_api.cinematic_upload_video(
                    SimpleNamespace(filename="film.mkv"),
                    '{"batch_count":3,"director_budget_usd":1.25,"ai_mode":"enabled"}')
            self.assertEqual(response["status"], "queued")
            self.assertEqual(response["created_count"], 3)
            self.assertEqual(len(created), 3)
            self.assertEqual({row["director_budget_usd"] for row in created}, {1.25})
            self.assertEqual({row["batch_shared_ledger_path"] for row in created}, {created[0]["batch_shared_ledger_path"]})
            self.assertEqual([row["batch_index"] for row in created], [0, 1, 2])
            self.assertEqual([row["batch_total"] for row in created], [3, 3, 3])

    def test_music_preview_cannot_use_removed_public_modes(self):
        with patch.object(cinematic, "choose_music", return_value=(None, "", [])) as choose:
            response = cinematic_api.cinematic_music_preview({
                "music_source": "upload", "music_upload_id": "tmp-old",
                "audio_mode": "music_only", "audio_language": "en",
                "caption_mode": "off", "caption_language": "en",
            })
        self.assertEqual(response["status"], "music_required")
        options = choose.call_args.args[0]
        self.assertEqual(options["product_profile"], cinematic.STORY_PRODUCT_PROFILE)
        self.assertEqual(options["music_source"], "library")
        self.assertEqual(options["audio_mode"], "dialogue_music")
        self.assertEqual(options["audio_language"], "ru")
        self.assertEqual(options["caption_mode"], "all_dialogue")
        self.assertEqual(options["caption_language"], "ru")

    def test_historical_edit_cannot_reenter_removed_public_mode(self):
        with patch.object(cinematic_api, "cinematic_or_404", return_value={"options": {"edit_mode": "action_edit"}}), \
             patch.object(cinematic, "rebuild") as rebuild:
            with self.assertRaises(HTTPException) as err:
                cinematic_api.cinematic_rebuild("cin-old")
            self.assertEqual(err.exception.status_code, 409)
            rebuild.assert_not_called()

    def test_missing_events_cannot_fall_back_to_legacy_shot_planner(self):
        options = cinematic.normalize_options(cinematic.story_product_options({"duration": 45}))
        with self.assertRaises(cinematic.InsufficientSuitableFootage):
            cinematic.make_plan(Path("film.mkv"), {"duration": 100}, [], options, None, None, "", [], events=[])

    def test_presets_have_distinct_render_grades_or_effects(self):
        grades = set()
        for preset in cinematic.STORY_PRODUCT_PRESETS:
            o = cinematic.normalize_options(cinematic.story_product_options({"visual_preset": preset}))
            grades.add((cinematic_finishing.visual_grade(o), tuple(o["effect_toggles"].items())))
        self.assertEqual(len(grades), len(cinematic.STORY_PRODUCT_PRESETS))

    def test_saved_recovery_arc_is_rejected_when_complete_speech_exceeds_speed_target(self):
        unit = {"id": "u-1", "start": 0.0, "end": 6.0, "complete": True}
        arc = [{"id": "event-1", "_story_units": [unit]}]
        self.assertTrue(cinematic._story_saved_arc_fits_target(arc, 6.0))
        self.assertFalse(cinematic._story_saved_arc_fits_target(arc, 5.0))


if __name__ == "__main__":
    unittest.main()
