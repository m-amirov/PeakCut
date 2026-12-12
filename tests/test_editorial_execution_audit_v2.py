import sys, tempfile, json, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.audit_editorial_execution_v2 import audit_variant, compare, union_duration

class ExecutionTests(unittest.TestCase):
    def fixture(self,root,segments,meta=None):
        root.mkdir(); (root/'edit-plan.json').write_text(json.dumps({'source_sha256':'abc','segments':segments,'total_duration':sum(s['source_out']-s['source_in'] for s in segments)}))
        (root/'editorial-candidate.json').write_text(json.dumps({'selected_source_intervals':[{'unit_id':'u','event_id':'e','start':1,'end':3}], 'hook_unit_id':'u','visual_narrative':meta or {}}))
        return audit_variant(root)
    def test_metadata_not_edit(self):
        with tempfile.TemporaryDirectory() as d:
            s=[dict(source_id='s',event_id='e',source_in=1,source_out=3)]
            a=self.fixture(Path(d)/'a',s); b=self.fixture(Path(d)/'b',s,{'text':'new'})
            r=compare(a,b);self.assertTrue(r['ordered_edit_identical']);self.assertTrue(r['metadata_changed']);self.assertFalse(r['decoded_video_verified'])
    def test_partial_unit_not_covered(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.fixture(Path(d)/'a',[dict(source_id='s',event_id='e',source_in=1,source_out=2)])
            self.assertFalse(a['unit_coverage'][0]['covered_within_one_frame'])
    def test_union_no_double_count(self):self.assertEqual(union_duration([(1,3),(2,4)]),3)
    def test_missing_plan(self):
        with tempfile.TemporaryDirectory() as d:self.assertEqual(audit_variant(Path(d))['status'],'NOT_MEASURED')
if __name__=='__main__':unittest.main()
