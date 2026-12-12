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
