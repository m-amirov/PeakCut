"""Native wiring checks (require full PeakCut checkout and dependencies)."""
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from studio import cinematic, cinematic_ai

class NativeEditorialV22Tests(unittest.TestCase):
    def test_default_and_explicit_opt_in(self):
        self.assertIs(cinematic.normalize_options({})['editorial_direction_v22_enabled'],False)
        self.assertIs(cinematic.normalize_options({'editorial_direction_v22_enabled':True})['editorial_direction_v22_enabled'],True)
        self.assertIs(cinematic.normalize_options({'editorial_direction_v22_enabled':'true'})['editorial_direction_v22_enabled'],False)
        value=cinematic.story_product_options({'editorial_direction_v22_enabled':True})
        self.assertIs(cinematic.normalize_options(value)['editorial_direction_v22_enabled'],True)
    def test_disabled_no_native_work(self):
        with patch.object(cinematic,'_ask_ai_with_budget') as ask:
            self.assertIsNone(cinematic._maybe_prepare_editorial_v22({},None,{}, {},{},[],[]));ask.assert_not_called()
    def test_request_artifact_is_separate_from_primary_director(self):
        self.assertEqual(cinematic_ai._artifact_path({'dir':'job'},'Cinematic Editorial Direction V2.2').name,'ai-request-editorial-v22.json')
        self.assertEqual(cinematic_ai._artifact_path({'dir':'job'},'Cinematic final semantic plan').name,'ai-request-director.json')
    def test_preflight_artifact_is_written_without_reservation(self):
        with tempfile.TemporaryDirectory() as td:
            job={'dir':td,'source_sha256':'a'*64}
            artifact_path=Path(td)/'candidate.request.json'
            cinematic_ai.write_preflight_artifact(
                job, purpose='Cinematic Editorial Direction V2.2', model='fixture-model',
                prompt='{}', schema={'type':'object'}, images=[(b'image','image/jpeg')],
                output_token_limit=256, max_input_tokens=100, structured_mode='json_object',
                estimate={'status':'AVAILABLE','max_expected_usd':0.01}, budget_usd=0.1,
                source_sha256='a'*64, artifact_path=artifact_path)
            path=artifact_path
            self.assertTrue(path.is_file())
            artifact=json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(artifact['status'],'PREFLIGHT_ONLY')
            self.assertFalse(artifact['paid_call_made'])
            self.assertNotIn('reservation_id',artifact)
    def test_worker_and_native_object_path_are_connected(self):
        # Structural regression; the actual native render is a separate test gate.
        worker=inspect.getsource(cinematic._run_job)
        self.assertIn('_maybe_prepare_editorial_v22(job, source, source_info, plan, options, scenes, events',worker)
        native=inspect.getsource(cinematic._prepare_executable_editorial_video)
        self.assertIn('decode_object_interval',native);self.assertIn('_reduced_trajectory_is_safe',native)

if __name__=='__main__':unittest.main()
