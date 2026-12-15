import unittest
import cv2
import numpy as np
from studio import visual_body_v1 as body


class BodyEvidenceTests(unittest.TestCase):
    def fixture(self, n=19):
        rng=np.random.default_rng(42)
        texture=rng.integers(30,220,(132,54),dtype=np.uint8)
        frames={}; detections={}; faces=[]
        times=[round(i/6,3) for i in range(n)]
        for i,t in enumerate(times):
            x,y=30+2*i,32
            frame=np.zeros((200,320),np.uint8)
            frame[y:y+132,x:x+54]=texture
            # Distinct candidate, dissimilar torso.
            frame[32:164,240:294]=100
            frames[t]=frame
            detections[id(frame)]=[{'box':dict(x=x/320,y=y/200,w=54/320,h=132/200),'score':1.}]
            faces.append({'time':t,'box':dict(x=(x+17)/320,y=(y+8)/200,w=20/320,h=24/200)})
        return frames,detections,faces,times

    def test_long_bridge_requires_independent_body_evidence(self):
        frames,detections,faces,times=self.fixture()
        report=body.recover(frames,[faces[0],faces[-1]],times,0.,3.,detect=lambda im:detections[id(im)])
        self.assertEqual(report['status'],'BODY_REGION_CONTINUITY_RECOVERED',report)
        self.assertEqual(len(report['recovered_points']),17)
        self.assertEqual(report['identity_credit'],'NONE')
        self.assertEqual(report['live_person_proof'],'NOT_MEASURED')
        self.assertEqual(report['detector_calls'],19)

    def test_single_anchor_edge_is_bounded(self):
        frames,detections,faces,times=self.fixture()
        report=body.recover(frames,[faces[0]],times,0.,3.,detect=lambda im:detections[id(im)])
        self.assertEqual(len(report['recovered_points']),12)
        self.assertLessEqual(max(p['time'] for p in report['recovered_points']),2.)

    def test_ambiguous_body_rejected(self):
        frames,detections,faces,times=self.fixture()
        ambiguous=dict(detections[id(frames[times[0]])][0]['box'])
        ambiguous['x']+=.01
        detections[id(frames[times[0]])].append({'box':ambiguous})
        report=body.recover(frames,[faces[0],faces[-1]],times,0.,3.,detect=lambda im:detections[id(im)])
        self.assertFalse(report['recovered_points'])

    def test_missing_body_not_filled(self):
        frames,detections,faces,times=self.fixture()
        detections[id(frames[times[8]])]=[]
        report=body.recover(frames,[faces[0],faces[-1]],times,0.,3.,detect=lambda im:detections[id(im)])
        self.assertFalse(report['recovered_points'])

    def test_unbound_face_blocks_switch(self):
        frames,detections,faces,times=self.fixture()
        report=body.recover(frames,[faces[0],faces[-1]],times,0.,3.,detect=lambda im:detections[id(im)],face_observations={times[8]:[faces[8]['box']]})
        self.assertFalse(report['recovered_points'])

    def test_budget_and_cancel(self):
        frames,detections,faces,times=self.fixture()
        report=body.recover(frames,[faces[0],faces[-1]],times,0.,3.,detect=lambda im:detections[id(im)],budget={'remaining':4})
        self.assertEqual(report['detector_calls'],4)
        self.assertFalse(report['recovered_points'])
        report=body.recover(frames,[faces[0]],times,0.,3.,detect=lambda im:detections[id(im)],cancel=lambda:True)
        self.assertEqual(report['status'],'CANCELLED')
        self.assertFalse(report['recovered_points'])

    def test_real_hog_blank_is_not_person(self):
        self.assertEqual(body.detect_people(np.zeros((270,480),np.uint8)),[])

    def test_patch_match_wrong_region_and_mirror(self):
        frames,_,faces,times=self.fixture()
        gray=frames[times[0]]; point=body.attach_patch(faces[0],gray)
        rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        b=point['box']; patch=point['source_patch']
        self.assertEqual(body.match_patch(rgb,b,patch)['status'],'SAMPLED_REGION_MATCH')
        self.assertEqual(body.match_patch(np.zeros_like(rgb),b,patch)['status'],'SAMPLED_NOT_CONFIRMED')
        flipped={**b,'x':1-b['x']-b['w']}
        self.assertEqual(body.match_patch(rgb[:,::-1].copy(),flipped,patch,mirror=True)['status'],'SAMPLED_REGION_MATCH')

    def test_real_ffmpeg_crop_and_mirror(self):
        import subprocess
        import tempfile
        from pathlib import Path
        rng=np.random.default_rng(42)
        gray=np.zeros((256,320),np.uint8)
        texture=cv2.resize(rng.integers(30,220,(12,10),dtype=np.uint8),(48,64),interpolation=cv2.INTER_LINEAR)
        gray[64:128,130:178]=texture
        source_box={'x':130/320,'y':64/256,'w':48/320,'h':64/256}
        patch=body.attach_patch({'box':source_box},gray)['source_patch']
        expected={'x':1-(178-88)/144,'y':64/256,'w':48/144,'h':64/256}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); png=root/'source.png'
            cv2.imwrite(str(png),gray)
            for offset,status in ((88,'SAMPLED_REGION_MATCH'),(0,'SAMPLED_NOT_CONFIRMED')):
                output=root/f'crop-{offset}.mp4'
                subprocess.run(['ffmpeg','-y','-v','error','-loop','1','-framerate','30','-i',str(png),
                                '-t','1','-vf',f'crop=144:256:{offset}:0,hflip,scale=540:960',
                                '-c:v','libx264','-threads','2','-pix_fmt','yuv420p',str(output)],check=True)
                decoded=subprocess.run(['ffmpeg','-v','error','-threads','2','-i',str(output),
                                        '-vf',r'select=eq(n\,12),format=rgb24','-frames:v','1',
                                        '-f','rawvideo','-threads','1','pipe:1'],capture_output=True,check=True)
                rgb=np.frombuffer(decoded.stdout,dtype=np.uint8).reshape(960,540,3)
                self.assertEqual(body.match_patch(rgb,expected,patch,mirror=True)['status'],status)

    def test_decoded_check_reports_actual_wrong_frame(self):
        frames,_,faces,times=self.fixture()
        p=body.attach_patch(faces[3],frames[times[3]])
        crop={'center_x':.5,'center_y':.5,'visual_subject_v1':{'recovered_points':[p]}}
        segment={'timeline_in':0.,'timeline_out':1.,'source_in':0.}
        rgb=cv2.cvtColor(frames[times[3]],cv2.COLOR_GRAY2RGB)
        kwargs=dict(mirror=False,interpolate=lambda rows,t,fallback:fallback,project=lambda b,*a,**k:b)
        result=body.verify_decoded('fixture',[segment],[crop],320,200,30,30,read_frames=lambda path,idx:{n:rgb for n in idx},**kwargs)
        self.assertEqual(result['checked_frames'],1)
        self.assertEqual(crop['visual_subject_v1']['decoded_region_verification']['status'],'SAMPLED_REGION_MATCH')
        body.verify_decoded('fixture',[segment],[crop],320,200,30,30,read_frames=lambda path,idx:{n:np.zeros_like(rgb) for n in idx},**kwargs)
        self.assertEqual(crop['visual_subject_v1']['decoded_region_verification']['status'],'SAMPLED_NOT_CONFIRMED')


if __name__=='__main__': unittest.main()
