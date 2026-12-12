"""Bounded editorial director contract; no real provider or film required."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from studio import editorial_direction_v21 as ed
from studio import editorial_direction_v22 as v


def fixture(sha='a'*64):
    segments=[{'source_id':'s1','event_id':'e1','source_in':10.,'source_out':25.,'timeline_in':0.,'timeline_out':15.,'playback_speed':1.,'transition':{'duration':0}},
              {'source_id':'s2','event_id':'e2','source_in':50.,'source_out':65.,'timeline_in':15.,'timeline_out':30.,'playback_speed':1.,'transition':{'duration':0}}]
    plan={'edit_mode':'cinematic_story','source_sha256':sha,'source_duration':100.,'total_duration':30.,'semantic_timeline':{'total_frames':900},
          'segments':segments,'retained_dialogue_timeline':{'words':[{'s':float(i),'e':i+.55,'w':f'word{i}'} for i in range(1,30)]}}
    scenes=[{'id':'s1','start':10.,'end':25.},{'id':'s2','start':50.,'end':65.},
            {'id':'alt1','start':26.,'end':29.},{'id':'alt2','start':66.,'end':69.},
            {'id':'near','start':7.,'end':9.},{'id':'excluded','start':70.,'end':73.,'excluded':True}]
    events=[{'id':'e1','shot_ids':['s1','alt1']},{'id':'e2','shot_ids':['s2','alt2','excluded']}]
    return plan,scenes,events,[450,450]


def textured_image(shift=0, duplicate=False):
    import numpy as np
    from PIL import Image
    rng=np.random.default_rng(42)
    arr=np.zeros((180,320,3),dtype=np.uint8)+20
    tex=rng.integers(30,245,(32,32,3),dtype=np.uint8)
    arr[70:102,60+shift:92+shift]=tex
    if duplicate:arr[70:102,220:252]=tex
    return Image.fromarray(arr)


class EditorialDirectorTests(unittest.TestCase):
    def setUp(self):self.plan,self.scenes,self.events,self.counts=fixture()
    def proposals(self,**kw):return v.propose(self.plan,self.scenes,self.events,self.counts,**kw)
    def request(self,nonspeech=()):
        return v.make_request(self.plan,self.proposals(nonspeech=nonspeech),'unused',sample=lambda *a:textured_image())
    def decision(self,req,role='action_or_object'):
        p=next(p for p in req['scope']['packets'] if p['source_event_relation']=='same_event' and p['kind']=='visual_choice')
        return {'scope_fingerprint':req['fingerprint'],'decisions':[{'id':p['id'],'role':role,'dialogue_id':p['allowed_dialogue_ids'][0],
                'subject_box':{'x':60/320,'y':70/180,'w':32/320,'h':32/180},'mouth_activity':'no_speaking_mouth','continuity':'same_event',
                'reason':'Object illustrates the retained statement.','visual_evidence':'Visible textured object in all five samples.'}]}
    def compile(self,req,response,detect=lambda im:[]):
        return v.compile_response(self.plan,self.scenes,self.counts,100.,req,response,width=1920,height=1080,detect_faces=detect)
    def test_proposals_bounded_diverse_and_never_approved(self):
        p=self.proposals();self.assertTrue(p);self.assertLessEqual(len(p),v.MAX_PROPOSALS)
        self.assertEqual({x['segment_index'] for x in p},{0,1})
        for row in p:
            self.assertEqual(row['evidence']['status'],'REVIEW_REQUIRED');self.assertTrue(row['allowed_dialogue_ids'])
            self.assertGreaterEqual(row['output_start'],2);self.assertNotEqual(row['source_scene_id'],'excluded')
    def test_no_repeat_batch_exclusion(self):
        p=self.proposals(excluded=[{'source_start':26.,'source_end':29.}]);self.assertFalse(any(x['source_scene_id']=='alt1' for x in p))
    def test_crossfade_skips(self):
        self.plan['segments'][1]['transition']['duration']=.1;self.assertEqual(self.proposals(),[])
    def test_playback_speed_is_out_of_scope(self):
        self.plan['segments'][0]['playback_speed']=1.1
        self.assertEqual(v.supported(self.plan,self.counts),'playback_speed_out_of_scope')
        self.assertEqual(self.proposals(),[])
    def test_empty_dialogue_skips(self):
        self.plan['retained_dialogue_timeline']['words']=[];self.assertEqual(self.proposals(),[])
    def test_source_word_overrides_negative_vad(self):
        p=self.proposals(nonspeech=[{'start':0.,'end':100.}],source_words=[{'s':26.,'e':29.,'w':'speaking'}]);a=next(x for x in p if x['source_scene_id']=='alt1');self.assertFalse(a['source_nonspeech_proven']);self.assertTrue(a['source_speech_overlap'])
    def test_image_packet_binds_actual_samples(self):
        calls=[];req=v.make_request(self.plan,self.proposals(),'unused',sample=lambda _,t:(calls.append(t) or textured_image()))
        self.assertEqual(len(calls),7*len(req['images']));self.assertEqual(ed.digest(req['scope']),req['fingerprint'])
        self.assertEqual(hashlib.sha256(req['images'][0][0]).hexdigest(),req['scope']['packets'][0]['image_sha256'])
    def test_valid_object_response_compiles_native_direction(self):
        req=self.request();d,r=self.compile(req,self.decision(req));self.assertIsNotNone(d);self.assertEqual(r['approved'],1)
        self.assertEqual(d['commands'][0]['kind'],'semantic_insert');self.assertEqual(d['commands'][0]['evidence']['origin'],'authorized_director_source_review')
        self.assertEqual(d['audio_contract_sha256'],ed.audio_contract(self.plan));self.assertNotIn('editorial_direction_v21',self.plan)
    def test_unknown_id(self):
        req=self.request();r=self.decision(req);r['decisions'][0]['id']='invented'
        with self.assertRaisesRegex(ValueError,'unknown_or_duplicate'):self.compile(req,r)
    def test_stale_scope(self):
        req=self.request();r=self.decision(req);r['scope_fingerprint']='fake'
        with self.assertRaisesRegex(ValueError,'scope_mismatch'):self.compile(req,r)
    def test_stale_audio_contract(self):
        req=self.request();r=self.decision(req);self.plan['music_offset']=2
        with self.assertRaisesRegex(ValueError,'stale_editorial_request'):self.compile(req,r)
    def test_tampered_image(self):
        req=self.request();r=self.decision(req);req['images'][0]=(b'other','image/jpeg')
        with self.assertRaisesRegex(ValueError,'stale_editorial_image_packet'):self.compile(req,r)
    def test_wrong_dialogue_link(self):
        req=self.request();r=self.decision(req);r['decisions'][0]['dialogue_id']='wrong';d,r=self.compile(req,r);self.assertIsNone(d);self.assertEqual(r['rejected'][0]['reason'],'dialogue_link_not_in_window')
    def test_speaking_or_uncertain_rejected(self):
        req=self.request();r=self.decision(req);r['decisions'][0]['mouth_activity']='speaking_or_uncertain';d,r=self.compile(req,r);self.assertIsNone(d)
    def test_object_with_detected_face_rejected(self):
        req=self.request();r=self.decision(req);d,r=self.compile(req,r,lambda im:[{'x':.1,'y':.2,'w':.1,'h':.2}]);self.assertIsNone(d);self.assertEqual(r['rejected'][0]['reason'],'object_contains_detected_face')
    def test_reaction_without_verified_vad_rejected(self):
        req=self.request();r=self.decision(req,'listener_reaction');box=r['decisions'][0]['subject_box'];d,r=self.compile(req,r,lambda im:[box]);self.assertIsNone(d);self.assertEqual(r['rejected'][0]['reason'],'source_nonspeech_not_proven')
    def test_reaction_with_verified_vad_and_box(self):
        req=self.request([{'start':0.,'end':100.}]);r=self.decision(req,'listener_reaction');box=r['decisions'][0]['subject_box'];d,r=self.compile(req,r,lambda im:[box]);self.assertEqual(d['commands'][0]['kind'],'reaction')
    def test_empty_decision_valid(self):
        req=self.request();d,r=self.compile(req,{'scope_fingerprint':req['fingerprint'],'decisions':[]});self.assertIsNone(d);self.assertEqual(r['status'],'NO_SAFE_EDIT')
    def test_object_motion_tracking(self):
        b={'x':60/320,'y':70/180,'w':32/320,'h':32/180}
        track=v.object_track([textured_image(i*12) for i in range(5)],b)
        self.assertAlmostEqual(track[-1]['x'],108/320,places=3)
        p=v.object_camera_path(track,1920,1080,[0,.25,.5,.75,1.]);self.assertEqual(len(p),5)
        self.assertTrue(all(0<=r['center_x']<=1 for r in p))
    def test_template_ambiguous_rejected(self):
        b={'x':60/320,'y':70/180,'w':32/320,'h':32/180}
        with self.assertRaisesRegex(ValueError,'ambiguous'):v.object_track([textured_image(duplicate=True)]*5,b)
    def test_object_scale_change_is_rejected_conservatively(self):
        import numpy as np
        from PIL import Image
        base=np.asarray(textured_image()); patch=base[70:102,60:92]
        changed=[Image.fromarray(base)]
        scaled=np.zeros_like(base)+20
        scaled[66:106,56:96]=np.asarray(Image.fromarray(patch).resize((40,40),Image.Resampling.NEAREST))
        changed.extend(Image.fromarray(scaled) for _ in range(4))
        with self.assertRaisesRegex(ValueError,'object_tracking_lost'):
            v.object_track(changed,{'x':60/320,'y':70/180,'w':32/320,'h':32/180})
    def test_object_fast_motion_is_rejected_before_camera_path(self):
        with self.assertRaisesRegex(ValueError,'object_track_discontinuity'):
            v.object_track([textured_image(i) for i in (0,100,150,160,170)],
                           {'x':60/320,'y':70/180,'w':32/320,'h':32/180})
    def test_object_occlusion_and_orientation_change_are_not_proven(self):
        import numpy as np
        from PIL import Image
        base=np.asarray(textured_image()); patch=base[70:102,60:92]
        occluded=[]; rotated=[]
        for index in range(5):
            a=base.copy()
            if index==2:a[70:102,60:92]=80
            occluded.append(Image.fromarray(a))
            b=base.copy()
            if index==2:b[70:102,60:92]=np.asarray(Image.fromarray(patch).rotate(45,fillcolor=20))
            rotated.append(Image.fromarray(b))
        for rows in (occluded,rotated):
            with self.assertRaisesRegex(ValueError,'object_tracking_lost'):
                v.object_track(rows,{'x':60/320,'y':70/180,'w':32/320,'h':32/180})
    def test_object_seed_outside_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'invalid_source_face_box'):
            v.object_track([textured_image()]*5,{'x':.98,'y':.70,'w':.10,'h':.18})
    def test_tracking_loss_is_not_silence_or_containment(self):
        import numpy as np
        from PIL import Image
        blank=Image.fromarray(np.zeros((180,320,3),dtype=np.uint8)+20)
        with self.assertRaisesRegex(ValueError,'object_tracking_lost'):
            v.object_track([textured_image(),textured_image(),blank,blank,blank],
                           {'x':60/320,'y':70/180,'w':32/320,'h':32/180})
    @unittest.skipUnless(__import__('shutil').which('ffmpeg'),'FFmpeg required')
    def test_ffmpeg_actual_interval_object_motion(self):
        import subprocess
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'object.mkv'
            images=[textured_image(i*4).resize((640,360),Image.Resampling.NEAREST) for i in range(30)]
            subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                '-s','640x360','-r','30','-i','-','-c:v','ffv1','-pix_fmt','bgr0',str(path)],
                input=b''.join(im.tobytes() for im in images),check=True,timeout=30)
            decoded=v.decode_object_interval(path,0.,30,640,360)
            self.assertEqual(len(decoded),30)
            track=v.object_track(decoded,{'x':60/320,'y':70/180,'w':32/320,'h':32/180})
            self.assertAlmostEqual(track[-1]['x'],176/320,places=3)
            path=v.object_camera_path(track,640,360,[i/30 for i in range(30)])
            self.assertGreater(path[-1]['center_x']-path[0]['center_x'],.2)
            # The measured static crop is physically insufficient; dynamic
            # corridor must contain each measured box.
            span=360*9/16/640
            for row in path:
                left=max(0,min(1-span,row['center_x']-span/2)); b=row['box']
                self.assertGreaterEqual(b['x']+1e-6,left)
                self.assertLessEqual(b['x']+b['w'],left+span+1e-6)
    def test_vad_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'vad.json';meta={'source_sha256':'a'*64,'audio_track_id':'track'}
            p.write_text(json.dumps({'status':'complete','metadata':meta,'intervals':[{'start':1,'end':2,'state':'silence','neural_vad_evidence':{'status':'negative'},'asr_evidence':{'word_count':0},'conflicts':[]},{'start':3,'end':4,'state':'uncertain'}]}))
            ref={'metadata':meta,'map_sha256':ed.file_sha(p)}
            self.assertEqual(v.verified_nonspeech(p,ref,'a'*64,'track'),[{'start':1,'end':2}]);self.assertEqual(v.verified_nonspeech(p,ref,'b'*64,'track'),[])
            self.assertEqual(v.verified_nonspeech(p,ref,'a'*64,'wrong'),[])
    def runtime(self,options,ask=None,preflight=None,recovery=False):
        with tempfile.TemporaryDirectory() as td:
            source=Path(td)/'source';source.write_bytes(b'fixture');sha=ed.file_sha(source);plan,scenes,events,counts=fixture(sha)
            ask=ask or Mock(side_effect=AssertionError('unexpected provider call'))
            preflight=preflight or Mock(return_value=(True,{'max_expected_cost_usd':.001}))
            base={'editorial_direction_v22_enabled':True,'smart_reframe':True,'ai_mode':'enabled','director_budget_permission':True,'ai_budget_usd':.1,'director_budget_usd':.1,'director_model':'fixture-model'}
            direction,report=v.run_direction({'source_sha256':sha,'recovery_local_only':recovery},{**base,**options},plan,scenes,events,counts,source,{'duration':100.,'width':1920,'height':1080},nonspeech=[],source_words=[],detect_faces=lambda im:[],source_bars=None,preflight=preflight,ask=ask,sample=lambda *a:textured_image())
            return direction,report,ask
    def test_disabled_no_provider(self):
        d,r,a=self.runtime({'editorial_direction_v22_enabled':False});self.assertEqual(r['status'],'DISABLED');a.assert_not_called()
    def test_missing_permission_no_provider(self):
        d,r,a=self.runtime({'director_budget_permission':False});self.assertEqual(r['status'],'READY_FOR_AUTHORIZED_MULTIMODAL_VALIDATION');a.assert_not_called()
    def test_no_budget_no_provider(self):
        d,r,a=self.runtime({'ai_budget_usd':None});self.assertEqual(r['status'],'READY_FOR_AUTHORIZED_MULTIMODAL_VALIDATION');a.assert_not_called()
    def test_recovery_no_provider(self):
        d,r,a=self.runtime({},recovery=True);self.assertEqual(r['status'],'NO_CALL_RECOVERY_OR_CACHE_MODE');a.assert_not_called()
    def test_preflight_block_no_provider(self):
        d,r,a=self.runtime({},preflight=Mock(return_value=(False,{})));self.assertEqual(r['status'],'BUDGET_OR_TRANSPORT_BLOCKED');a.assert_not_called()
    def test_provider_failure_falls_back(self):
        a=Mock(side_effect=RuntimeError('test provider failure'));d,r,_=self.runtime({},ask=a);self.assertIsNone(d);self.assertEqual(r['status'],'OPTIONAL_DIRECTION_FAILED');a.assert_called_once()
    def test_mock_director_end_to_end(self):
        def answer(preview):
            # Exact scope JSON is the final line, after the fixed instructions.
            scope=json.loads(preview['prompt'].split('\n')[-1]);p=next(x for x in scope['packets'] if x['source_event_relation']=='same_event')
            return {'scope_fingerprint':scope['scope_fingerprint'],'decisions':[{'id':p['id'],'role':'action_or_object','dialogue_id':p['allowed_dialogue_ids'][0], 'subject_box':{'x':60/320,'y':70/180,'w':32/320,'h':32/180},'mouth_activity':'no_speaking_mouth','continuity':'same_event','reason':'Object illustrates dialogue','visual_evidence':'Object is visible'}]}, {'mock':True}
        a=Mock(side_effect=answer);d,r,_=self.runtime({},ask=a);self.assertIsNotNone(d);self.assertEqual(r['status'],'DIRECTION_PREPARED');a.assert_called_once()

if __name__=='__main__':unittest.main()
