import copy
import unittest

from studio import speech_quality as q


class RetainedSpeechQualityTests(unittest.TestCase):
    def test_windows_cover_retained_runs_and_context_without_reanalysis(self):
        clip={"shots":[{"start_frame":300,"end_frame":600},
                       {"start_frame":600,"end_frame":1020},
                       {"start_frame":1500,"end_frame":1680}]}
        words=[{"w":"да","s":19.0,"e":19.3},{"w":"нет","s":20.0,"e":20.3}]
        rows=q.plan_windows(clip,words,100.)
        self.assertEqual(rows[0]["start"],10.)
        self.assertEqual(rows[-1]["end"],56.)
        self.assertTrue(all(w["end"]-w["start"]<=12.001 for w in rows))
        self.assertAlmostEqual(sum(w["end"]-w["start"] for w in rows),30.)
        self.assertTrue(all(w["contexts"][1]["start"]<=w["contexts"][0]["start"] for w in rows))
        self.assertFalse(any(w["start"]<50 and w["end"]>34 for w in rows))

    def test_same_model_agreement_is_not_listening_and_no_rewrite(self):
        canonical=[{"w":"красть","s":1.0,"e":1.3,"word_id":"a"}]
        alt=[{"w":"красить","s":1.0,"e":1.4}]
        before=copy.deepcopy(canonical)
        row=q.compare_window(canonical,alt,alt)
        self.assertEqual(row["status"],"CONSISTENT_ALTERNATIVE_REVIEW_REQUIRED")
        self.assertEqual(row["pass_1_differences"][0]["canonical"][0]["word_id"],"a")
        self.assertEqual(row["listening_status"],"NOT_RUN")
        self.assertEqual(row["automatic_rewrites"],0)
        self.assertEqual(canonical,before)

    def test_unknown_markers_conflicts_and_missing_words_are_visible(self):
        canonical=[{"w":"<unk>","s":1.0,"e":1.2,"word_id":"x"},
                   {"w":"да","s":1.4,"e":1.6,"word_id":"y","conflicting_alternatives":["нет"]}]
        row=q.compare_window(canonical,[],[{"w":"да","s":1.4,"e":1.6}])
        self.assertEqual(row["status"],"DISAGREEMENT_REVIEW_REQUIRED")
        self.assertEqual(len(row["flags"]),2)
        self.assertEqual(row["pass_1_differences"][0]["kind"],"delete")

    def test_same_words_do_not_prove_accuracy_and_time_shift_is_flagged(self):
        row={"w":"Ещё!","s":1.0,"e":1.3}
        other={"w":"еще","s":1.0,"e":1.3}
        self.assertEqual(q.compare_window([row],[other],[other])["status"],"AGREEMENT_NOT_VERIFIED")
        shifted={**other,"s":1.7,"e":1.9}
        self.assertEqual(q.compare_window([row],[shifted],[other])["pass_1_differences"][0]["kind"],
                         "time_disagreement")


if __name__=="__main__":
    unittest.main()
