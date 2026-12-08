import unittest

from studio import light_uniquization as light


class LightUniquizationTests(unittest.TestCase):
    def plan(self, index=0):
        return {"segments": [{"source_id": f"shot-{index}", "source_in": index,
                              "source_out": index + 2, "timeline_in": 0,
                              "timeline_out": 2}]}

    def test_profile_is_repeatable_and_bounded(self):
        profiles = []
        for index in range(64):
            profile = light.profile_for_plan(self.plan(index))
            self.assertEqual(profile, light.profile_for_plan(self.plan(index)))
            self.assertTrue(0.95 <= profile["contrast"] <= 1.05)
            self.assertTrue(0.95 <= profile["saturation"] <= 1.05)
            self.assertTrue(0.97 <= profile["gamma"] <= 1.03)
            self.assertTrue(-1.5 <= profile["audio_gain_db"] <= -1.0)
            profiles.append(profile)
        self.assertEqual({row["mirror"] for row in profiles}, {True, False})
        self.assertGreater(len({row["contrast"] for row in profiles}), 1)

    def test_existing_mirror_requirement_is_preserved(self):
        profile = light.profile_for_plan(self.plan(), force_mirror=True)
        self.assertTrue(profile["mirror"])
        self.assertEqual(light.video_filter(profile).count("hflip"), 1)

    def test_no_mirror_has_only_grade(self):
        profile = light.profile_for_plan(self.plan())
        profile["mirror"] = False
        self.assertTrue(light.video_filter(profile).startswith("eq="))
        self.assertNotIn("hflip", light.video_filter(profile))
        self.assertTrue(light.audio_filter(profile).startswith("volume=-"))

    def test_story_speed_is_deterministic_and_speech_friendly(self):
        blocks = [{"id": "dialogue", "source_start": 10.0, "source_end": 14.0,
                   "source_intervals": [{"start": 10.0, "end": 14.0}],
                   "dialogue_units": [{"id": "u1", "complete": True, "start": 10.0, "end": 13.0}]}]
        speed = light.choose_story_speed(blocks, batch_index=2)
        self.assertEqual(speed, light.choose_story_speed(blocks, batch_index=2))
        self.assertGreaterEqual(speed, light.MIN_PLAYBACK_SPEED)
        self.assertLessEqual(speed, light.MAX_PLAYBACK_SPEED)
        self.assertLessEqual(speed, 1.15)

    def test_profile_records_planned_speed_without_changing_subtitle_geometry(self):
        plan = self.plan()
        plan["segments"][0]["playback_speed"] = 1.12
        profile = light.profile_for_plan(plan, force_mirror=True)
        self.assertEqual(profile["playback_speed"], 1.12)
        self.assertEqual(profile["playback_speed_status"], "AUTO_PLANNED")


if __name__ == "__main__":
    unittest.main()
