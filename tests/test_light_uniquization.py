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


if __name__ == "__main__":
    unittest.main()
