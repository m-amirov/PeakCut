"""Run after installing the patch into PeakCut; requires its native modules."""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from studio import cinematic, editorial_direction_v21 as ed
from test_editorial_direction_v21 import attached, plan, SCENES, COUNTS, SHA
from tools import replay_editorial_direction_v21 as replay

INFO={'width':1920,'height':1080,'duration':120.,'sample_aspect_ratio':'1:1'}
BOX={'x':.4,'y':.2,'w':.15,'h':.25}


def observations():
    return [{'time':t,'box':dict(BOX),'center_x':.475,'center_y':.5,'confidence':.95} for t in (61.1,61.5,61.9)]


def detected():
    rows=observations()
    return (.475,.5),'sampled test track',rows,{'source_letterbox_detected':False,'render_trajectory':rows,
           'subject_framing_v2':{'status':'SAMPLED_PATH_PROVEN','coverage':1.,'observed_points':rows,
                                'scene_paths':[{'status':'PROVEN'}],'scene_unresolved_count':0}}


class NativeAdapterTests(unittest.TestCase):
    def run_prepare(self,p,*,script=True,scenes=None,detector=None):
        with patch.object(ed,'file_sha',return_value=SHA), patch.object(cinematic,'_sample_segment_crop',return_value=detector or detected()) as sample:
            prepared,trace=cinematic._prepare_executable_editorial_video(Path('source.mkv'),p,{'smart_reframe':True},
                                 INFO,COUNTS,SCENES if scenes is None else scenes,script)
        return prepared,trace,sample

    def test_legacy_no_sampling(self):
        prepared,trace,sample=self.run_prepare(plan())
        self.assertEqual(prepared,{});self.assertIsNone(trace);sample.assert_not_called()

    def test_source_bound_reaction_uses_native_sampler(self):
        p=attached();before=copy.deepcopy(p)
        prepared,trace,sample=self.run_prepare(p)
        self.assertEqual(p,before);self.assertEqual(prepared[0]['status'],'PREPARED')
        self.assertEqual(prepared[0]['source_start'],61.);self.assertEqual(prepared[0]['source_end'],62.)
        self.assertEqual(prepared[0]['output_frame_start'],100)
        self.assertEqual(prepared[0]['output_frame_end_exclusive'],130)
        self.assertEqual(prepared[0]['output_time_start'],round(100/ed.FPS,6))
        self.assertTrue(sample.call_args.kwargs['subject_aware'])
        self.assertEqual(sample.call_args.kwargs['reference_box'],BOX)
        self.assertEqual(trace['status'],'GRAPH_NOT_BUILT')

    def test_inline_uses_proven_static_not_blind_crop(self):
        prepared,trace,_=self.run_prepare(attached(),script=False)
        self.assertEqual(prepared[0]['rendered_trajectory'],[])
        self.assertEqual(prepared[0]['composition_scope'],'source_box_vs_actual_base_crop_not_decoded_pixels')

    def test_unresolved_keeps_original_picture(self):
        prepared,trace,_=self.run_prepare(attached(),detector=(None,'no face',[],{}))
        self.assertEqual(prepared,{})
        self.assertEqual(trace['commands'][0]['status'],'NOT_APPLIED')

    def test_changed_scene_not_accepted(self):
        scenes=copy.deepcopy(SCENES);scenes[2]['end']=79.
        with self.assertRaisesRegex(ValueError,'stale_editorial_scene_boundaries'):
            self.run_prepare(attached(),scenes=scenes)

    def test_story_quality_gate_accepts_only_native_v21_splice(self):
        p=attached()
        trace={'version':ed.VERSION,'commands':[{
            'segment_index':0,'start_frame':100,'frame_count':30,
            'output_segment_frames':450,'status':'GRAPH_APPLIED'}]}
        graph='[v0]split=2[edpre0][edpost0];[edpre0]trim=end_frame=100[edhead0]'
        self.assertTrue(cinematic._editorial_v21_filter_graph_allowed(p,graph,trace))
        self.assertFalse(cinematic._editorial_v21_filter_graph_allowed(
            plan(),graph,trace))
        self.assertEqual(cinematic._editorial_v21_expected_hflip_count(p,trace),3)

    def test_trace_writer_can_replace_post_render_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'editorial-execution-v21.json'
            replay.write(path,{'status':'GRAPH_NOT_BUILT'})
            replay.write(path,{'status':'GRAPH_APPLIED'},replace=True)
            self.assertEqual(replay.read(path)['status'],'GRAPH_APPLIED')


if __name__=='__main__':unittest.main(verbosity=2)
