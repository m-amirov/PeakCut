"""Run in the actual PeakCut checkout, not the standalone prototype package."""
import sys, unittest, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from studio import cinematic, cinematic_contract, cinematic_stage6c, subject_framing_v2


def detection(x,w=.18,appearance=None):
    return {'x':x,'y':.25,'w':w,'h':.25,'confidence':.95,'appearance':appearance or [1.,0.]}

class IntegrationTests(unittest.TestCase):
    def test_tracker_second_best_available(self):
        # Second detection prefers the first track, but it is already used;
        # an eligible second track exists, so no artificial third track.
        frames=[{'time':0.,'detections':[detection(.2),detection(.36,appearance=[.7,.7])]},
                {'time':.2,'detections':[detection(.2),detection(.24)]}]
        tracks=cinematic_stage6c.assign_subject_tracks(frames)
        self.assertEqual(len(tracks),2)
        self.assertEqual(sorted(t['observation_count'] for t in tracks),[2,2])

    def test_sampler_keeps_moving_reaction_subject(self):
        # Reuse actual sampling/track/crop contracts; fake only frame decode
        # and detector observations, not the selector or path.
        subject=[detection(.10+i*.025,w=.10) for i in range(12)]
        other=detection(.80,w=.10,appearance=[0.,1.])
        seg={'source_id':'shot','source_in':0.,'source_out':2.,'visual_subject_role':'listener_reaction'}
        def extract(cmd,**kwargs):
            pattern=cmd[-1]
            for i in range(12):Path(pattern.replace('%03d',f'{i+1:03d}')).touch()
        with tempfile.TemporaryDirectory() as tmp, patch.object(cinematic.config,'TMP_DIR',Path(tmp)), \
             patch.object(cinematic.media,'run',side_effect=extract), \
             patch('cv2.imread',return_value=np.full((360,640,3),90,np.uint8)), \
             patch.object(cinematic,'_source_has_cinematic_bars',return_value=False), \
             patch.object(cinematic,'_detect_face_boxes',side_effect=[[a,other] for a in subject]):
            center,reason,path,details=cinematic._sample_segment_crop(Path('fixture.mp4'),seg,
                {'width':640,'height':360,'sample_aspect_ratio':'1:1'},reference_box=subject[0],subject_aware=True)
        self.assertIsNotNone(center,reason)
        self.assertEqual(details['subject_framing_v2']['status'],'SAMPLED_PATH_PROVEN')
        self.assertEqual(len(path),12)
        self.assertTrue(cinematic_contract.trajectory_crop_safe(path,640,360))
        self.assertGreater(path[-1]['center_x']-path[0]['center_x'],.10)

    def test_second_shot_reacquires_face_when_old_speaker_anchor_does_not_match(self):
        left=detection(.1,w=.10); right=detection(.78,w=.10,appearance=[0.,1.])
        seg={'source_id':'two-shots','source_in':0.,'source_out':2.,
             'visual_subject_role':'speaking_subject','visual_subject_evidence':{'status':'CONFIRMED'}}
        def extract(cmd,**kwargs):
            for i in range(12):Path(cmd[-1].replace('%03d',f'{i+1:03d}')).touch()
        with tempfile.TemporaryDirectory() as tmp, patch.object(cinematic.config,'TMP_DIR',Path(tmp)), \
             patch.object(cinematic.media,'run',side_effect=extract), \
             patch('cv2.imread',return_value=np.full((360,640,3),90,np.uint8)), \
             patch.object(cinematic,'_source_has_cinematic_bars',return_value=False), \
             patch.object(cinematic,'_detect_face_boxes',side_effect=[[left]]*6+[[right]]*6):
            center,reason,path,details=cinematic._sample_segment_crop(Path('fixture.mp4'),seg,
                {'width':640,'height':360,'sample_aspect_ratio':'1:1'},reference_box=left,subject_aware=True,
                scene_boundaries=[{'id':'a','start':0.,'end':1.},{'id':'b','start':1.,'end':2.}])
        self.assertIsNotNone(center,reason)
        framing=details['subject_framing_v2']
        self.assertEqual(framing['status'],'SAMPLED_PATH_PROVEN_PARTIAL')
        self.assertEqual(framing['identity_credit'],'NOT_CONFIRMED')
        self.assertTrue(any(point.get('cut_before') and point['time']==1. for point in path))
        audit=subject_framing_v2.audit_applied_path(framing['observed_points'],path,center,640,360)
        self.assertEqual(audit['clipped_samples'],0)

    def test_confirmed_speaker_does_not_fallback_to_unrelated_bystander(self):
        stale=detection(.10,w=.10)
        bystander=detection(.70,w=.24,appearance=[0.,1.])
        seg={'source_id':'one-shot','source_in':0.,'source_out':2.,
             'visual_subject_role':'speaking_subject',
             'visual_subject_evidence':{'status':'CONFIRMED'}}
        def extract(cmd,**kwargs):
            for i in range(12):Path(cmd[-1].replace('%03d',f'{i+1:03d}')).touch()
        with tempfile.TemporaryDirectory() as tmp, patch.object(cinematic.config,'TMP_DIR',Path(tmp)), \
             patch.object(cinematic.media,'run',side_effect=extract), \
             patch('cv2.imread',return_value=np.full((360,640,3),90,np.uint8)), \
             patch.object(cinematic,'_source_has_cinematic_bars',return_value=False), \
             patch.object(cinematic,'_detect_face_boxes',side_effect=[[bystander]]*12):
            center,reason,path,details=cinematic._sample_segment_crop(
                Path('fixture.mp4'),seg,{'width':640,'height':360,'sample_aspect_ratio':'1:1'},
                reference_box=stale,subject_aware=True,
                scene_boundaries=[{'id':'one','start':0.,'end':2.}])
        self.assertIsNone(center)
        self.assertEqual(details['subject_framing_v2']['identity_credit'],'NOT_CONFIRMED')
        self.assertEqual(details['subject_framing_v2']['reason'],
                         'confirmed_speaker_not_reacquired_from_current_evidence')

    def test_unbound_listener_reference_does_not_fallback_to_random_face(self):
        reference=detection(.10,w=.10)
        poster_or_bystander=detection(.70,w=.24,appearance=[0.,1.])
        seg={'source_id':'one-shot','source_in':0.,'source_out':2.,
             'visual_subject_role':'listener_reaction'}
        def extract(cmd,**kwargs):
            for i in range(12):Path(cmd[-1].replace('%03d',f'{i+1:03d}')).touch()
        with tempfile.TemporaryDirectory() as tmp, patch.object(cinematic.config,'TMP_DIR',Path(tmp)), \
             patch.object(cinematic.media,'run',side_effect=extract), \
             patch('cv2.imread',return_value=np.full((360,640,3),90,np.uint8)), \
             patch.object(cinematic,'_source_has_cinematic_bars',return_value=False), \
             patch.object(cinematic,'_detect_face_boxes',side_effect=[[poster_or_bystander]]*12):
            center,reason,path,details=cinematic._sample_segment_crop(
                Path('fixture.mp4'),seg,{'width':640,'height':360,'sample_aspect_ratio':'1:1'},
                reference_box=reference,subject_aware=True,
                scene_boundaries=[{'id':'one','start':0.,'end':2.}])
        self.assertIsNone(center)
        self.assertEqual(details['subject_framing_v2']['identity_credit'],'NOT_CONFIRMED')
        self.assertEqual(details['subject_framing_v2']['reason'],
                         'confirmed_speaker_not_reacquired_from_current_evidence')

    def test_sampled_transition_never_becomes_fake_source_cut(self):
        left=detection(.10,w=.10)
        right=detection(.78,w=.10,appearance=[0.,1.])
        seg={'source_id':'merged-scene','source_in':0.,'source_out':2.,
             'visual_subject_role':'listener_reaction'}
        def extract(cmd,**kwargs):
            for i in range(12):Path(cmd[-1].replace('%03d',f'{i+1:03d}')).touch()
        frames=[np.zeros((360,640,3),np.uint8)]*6+[np.full((360,640,3),255,np.uint8)]*6
        with tempfile.TemporaryDirectory() as tmp, patch.object(cinematic.config,'TMP_DIR',Path(tmp)), \
             patch.object(cinematic.media,'run',side_effect=extract), \
             patch('cv2.imread',side_effect=frames), \
             patch.object(cinematic,'_source_has_cinematic_bars',return_value=False), \
             patch.object(cinematic,'_detect_face_boxes',side_effect=[[left]]*6+[[right]]*6):
            center,reason,path,details=cinematic._sample_segment_crop(
                Path('fixture.mp4'),seg,{'width':640,'height':360,'sample_aspect_ratio':'1:1'},
                subject_aware=True,
                scene_boundaries=[{'id':'merged','start':0.,'end':2.}])
        self.assertIsNone(center)
        self.assertEqual(details['source_cut_policy'],'authoritative_scene_boundaries_only')
        self.assertEqual(details['sampled_transition_scene_count'],1)
        self.assertNotIn('::cut-', ''.join(path and str(point) for point in path))

    def test_known_source_cut_between_samples_is_not_rejected_as_unknown(self):
        left=detection(.10,w=.10)
        right=detection(.78,w=.10,appearance=[0.,1.])
        seg={'source_id':'two-shots','source_in':0.,'source_out':2.,
             'visual_subject_role':'listener_reaction'}
        def extract(cmd,**kwargs):
            for i in range(12):Path(cmd[-1].replace('%03d',f'{i+1:03d}')).touch()
        frames=[np.zeros((360,640,3),np.uint8)]*6+[np.full((360,640,3),255,np.uint8)]*6
        with tempfile.TemporaryDirectory() as tmp, patch.object(cinematic.config,'TMP_DIR',Path(tmp)), \
             patch.object(cinematic.media,'run',side_effect=extract), \
             patch('cv2.imread',side_effect=frames), \
             patch.object(cinematic,'_source_has_cinematic_bars',return_value=False), \
             patch.object(cinematic,'_detect_face_boxes',side_effect=[[left]]*6+[[right]]*6):
            center,reason,path,details=cinematic._sample_segment_crop(
                Path('fixture.mp4'),seg,{'width':640,'height':360,'sample_aspect_ratio':'1:1'},
                reference_box=left,subject_aware=True,
                scene_boundaries=[{'id':'a','start':0.,'end':.90},{'id':'b','start':.90,'end':2.}])
        self.assertIsNotNone(center,reason)
        self.assertEqual(details['sampled_transition_scene_count'],0)
        self.assertEqual(details['subject_framing_v2']['status'],'SAMPLED_PATH_PROVEN')
        self.assertEqual(len(details['subject_framing_v3']['transition_evidence']['explained']),1)
        self.assertTrue(any(point.get('cut_before') and point['time']==.90 for point in path))

    def test_visual_subject_recovery_bridges_motion_without_new_identity_credit(self):
        # Actual source-frame sampling, tracker and LK recovery. Only media
        # extraction and face detection are fixtures. The missing detections
        # must not be added to observed face evidence.
        import cv2
        rng = np.random.default_rng(42)
        texture = rng.integers(40, 230, (70, 50), dtype=np.uint8)
        frames, detections = [], []
        for i in range(7):
            image = np.zeros((240, 320), np.uint8)
            x, y = 55+5*i, 65
            image[y:y+70, x:x+50] = texture
            frames.append(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
            detections.append([{"x": x/320, "y": y/240, "w": 50/320, "h": 40/240,
                                "confidence": .95, "appearance": [1., 0.]}] if i in (0,6) else [])
        seg = {"source_id": "motion", "source_in": 0., "source_out": 1.167,
               "visual_subject_role": "listener_reaction"}
        def extract(cmd, **kwargs):
            for i in range(7):
                Path(cmd[-1].replace("%03d", f"{i+1:03d}")).touch()
        with tempfile.TemporaryDirectory() as tmp, patch.object(cinematic.config, "TMP_DIR", Path(tmp)), \
             patch.object(cinematic.media, "run", side_effect=extract), \
             patch("cv2.imread", side_effect=frames), \
             patch.object(cinematic, "_source_has_cinematic_bars", return_value=False), \
             patch.object(cinematic, "_detect_face_boxes", side_effect=detections):
            center, reason, path, details = cinematic._sample_segment_crop(
                Path("fixture.mp4"), seg, {"width": 320, "height": 240, "sample_aspect_ratio": "1:1"},
                reference_box=detections[0][0], subject_aware=True,
                scene_boundaries=[{"id": "motion", "start": 0., "end": 1.167}])
        self.assertIsNotNone(center, reason)
        self.assertEqual(details["visual_subject_v1"]["status"], "REGION_CONTINUITY_APPLIED")
        self.assertEqual(len(details["visual_subject_v1"]["recovered_points"]), 5)
        decision = details["subject_framing_v2"]
        self.assertEqual(decision["status"], "SAMPLED_PATH_PROVEN_PARTIAL")
        self.assertEqual(decision["identity_credit"], "NOT_CONFIRMED")
        self.assertEqual(len(decision["observed_points"]), 2)
        self.assertTrue(cinematic_contract.trajectory_crop_safe(path, 320, 240))

    def test_body_recovery_is_used_without_promoting_face_evidence(self):
        import cv2
        rng = np.random.default_rng(42)
        texture = rng.integers(30, 220, (132, 54), dtype=np.uint8)
        frames, detections, bodies = [], [], []
        for i in range(10):
            gray = np.zeros((200, 320), np.uint8)
            x, y = 30 + 2*i, 32
            gray[y:y+132, x:x+54] = texture
            frames.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
            detections.append([{"x": (x+17)/320, "y": (y+8)/200, "w":20/320, "h":24/200,
                                "confidence":.95,"appearance":[1.,0.]}] if i == 0 else [])
            bodies.append({"box":{"x":x/320,"y":y/200,"w":54/320,"h":132/200},"score":1.})
        seg = {"source_id":"body-shot","source_in":0.,"source_out":1.667,
               "visual_subject_role":"listener_reaction"}
        def extract(cmd, **kwargs):
            for i in range(10): Path(cmd[-1].replace("%03d", f"{i+1:03d}")).touch()
        class Detector:
            def __init__(self, path): self.index = 0
            def __call__(self, gray, bgr=None):
                out = [bodies[self.index]]; self.index += 1; return out
            def report(self): return {"backend":"fixture","live_person_proof":"NOT_MEASURED"}
        with tempfile.TemporaryDirectory() as tmp, patch.object(cinematic.config, "TMP_DIR", Path(tmp)), \
             patch.object(cinematic.media, "run", side_effect=extract), \
             patch("cv2.imread", side_effect=frames), \
             patch.object(cinematic, "_source_has_cinematic_bars", return_value=False), \
             patch.object(cinematic, "_detect_face_boxes", side_effect=detections), \
             patch.object(cinematic.visual_person_detector, "LocalPersonDetector", Detector):
            center, reason, path, details = cinematic._sample_segment_crop(
                Path("fixture.mp4"), seg, {"width":320,"height":200,"sample_aspect_ratio":"1:1"},
                reference_box=detections[0][0], subject_aware=True,
                scene_boundaries=[{"id":"body-shot","start":0.,"end":1.667}])
        self.assertIsNotNone(center, reason)
        region=details["visual_subject_v1"]
        self.assertEqual(region["status"],"REGION_CONTINUITY_APPLIED",region)
        self.assertEqual(len(region["recovered_points"]),9)
        self.assertTrue(all(p["region_evidence"]=="body_detection_continuity" for p in region["recovered_points"]))
        self.assertEqual(details["subject_framing_v2"]["status"],"SAMPLED_PATH_PROVEN_PARTIAL")
        self.assertEqual(details["subject_framing_v2"]["identity_credit"],"NOT_CONFIRMED")
        self.assertEqual(len(details["subject_framing_v2"]["observed_points"]),1)

    def test_caption_mapping_uses_applied_crop_and_mirror(self):
        plan={'segments':[{'source_in':0.,'source_out':2.,'timeline_in':0.,'timeline_out':2.,
                           'crop':{'center_x':.2,'center_y':.5}}]}
        face={'time':.5,'box':{'x':.65,'y':.2,'w':.10,'h':.25}}
        crop={'center_x':.72,'center_y':.5,'rendered_trajectory':[],
              'subject_framing_v2':{'observed_points':[face]}}
        args=(plan,[{'index':0,'start':0.,'end':1.}],{'width':1920,'height':1080})
        normal=cinematic._signature_v4_existing_samples(*args,applied_crops=[crop])[0][0][0]
        mirror=cinematic._signature_v4_existing_samples(*args,applied_crops=[crop],mirror=True)[0][0][0]
        self.assertAlmostEqual(mirror['x'],1-normal['x']-normal['w'])
        self.assertGreater(normal['w'],0.)

    def test_actual_contract_accepts_motion(self):
        ps=[{'time':i/6,'box':detection(.1+i*.025,w=.10),'confidence':.95} for i in range(30)]
        path,_=subject_framing_v2.camera_path(ps,1920,1080)
        self.assertTrue(cinematic_contract.trajectory_crop_safe(path,1920,1080))
        reduced=cinematic._story_render_trajectory(path,1920,1080)
        self.assertTrue(cinematic._reduced_trajectory_is_safe(path,reduced,1920,1080))
        self.assertIn('crop=1080:1920:',cinematic_contract.crop_filter_trajectory(reduced))

    def test_tracker_does_not_merge_distant_faces_without_identity_continuity(self):
        left=detection(.20); left.update(identity_descriptor=[1.,0.], face_embedding=[1.,0.])
        right=detection(.70); right.update(identity_descriptor=[0.,1.], face_embedding=[0.,1.])
        right_later=detection(.70); right_later.update(identity_descriptor=[0.,1.], face_embedding=[0.,1.])
        tracks=cinematic_stage6c.assign_subject_tracks([
            {'time':0.,'detections':[left,right]},
            {'time':.2,'detections':[right_later]},
        ])
        self.assertEqual(len(tracks),2)
        self.assertEqual(sorted(t['observation_count'] for t in tracks),[1,2])
        persistent=max(tracks,key=lambda row:row['observation_count'])
        self.assertGreater(persistent['observations'][-1]['box']['x'],.65)

if __name__=='__main__':unittest.main()
