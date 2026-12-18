import unittest

from studio import direct_subject_association as a


class SubjectAssociationTests(unittest.TestCase):
    def fixture(self):
        def box(x):
            return {"x":x,"y":.3,"w":.1,"h":.3}
        samples=[{"source_frame":100,"faces":[{"id":0,"box":box(.3)},{"id":1,"box":box(.7)}]},
                 {"source_frame":106,"faces":[{"id":0,"box":box(.7)},{"id":1,"box":box(.32)}]}]
        vectors={100:{0:[1.,0.],1:[0.,1.]},106:{0:[0.,1.],1:[1.,0.]}}
        anchors=[{"source_frame":100,"face_id":0}]
        return samples,vectors,anchors

    def test_associates_measured_target_when_detection_order_changes(self):
        s,v,k=self.fixture()
        result=a.associate(s,v,k)
        self.assertEqual(result["status"],"ASSOCIATION_PROPOSAL_REVIEW_REQUIRED")
        self.assertEqual([r["face_id"] for r in result["decisions"]],[0,1])
        self.assertEqual(result["identity_tracking"],"NOT_PROVEN")

    def test_ambiguity_and_missing_features_fail_closed(self):
        s,v,k=self.fixture()
        v[106][0]=[1.,0.]
        self.assertEqual(a.associate(s,v,k)["reason"],"association_ambiguous_or_low_similarity")
        del v[106][0]
        self.assertEqual(a.associate(s,v,k)["reason"],"association_feature_unavailable")
        s[1]["faces"]=[]
        self.assertEqual(a.associate(s,v,k)["reason"],"association_missing_detection")

    def test_target_jump_and_inconsistent_anchors_block(self):
        s,v,k=self.fixture()
        s[1]["faces"][1]["box"]["x"]=.9
        self.assertEqual(a.associate(s,v,k)["reason"],"association_discontinuous_target")
        k.append({"source_frame":106,"face_id":0})
        self.assertEqual(a.associate(s,v,k)["reason"],"association_anchor_disagreement")


if __name__=="__main__":
    unittest.main()
