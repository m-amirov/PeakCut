from __future__ import annotations

import copy
import hashlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import editorial_direction_v21 as ed

SHA = 'a'*64
SCENES = [{'id':'a','start':0.,'end':20.}, {'id':'b','start':30.,'end':50.},
          {'id':'c','start':60.,'end':80.}, {'id':'d','start':90.,'end':110.}]
COUNTS = [450,450]


def plan():
    return {'edit_mode':'cinematic_story', 'source_duration':120., 'source_sha256':SHA,
            'total_duration':30., 'semantic_timeline':{'total_frames':900},
            'retained_dialogue_timeline':{'words':[{'w':'test','start':0.,'end':1.}]},
            'segments':[{'source_id':'a','source_in':1.,'source_out':16.,'timeline_in':0.,'timeline_out':15.,'playback_speed':1.,'transition':{'duration':0.}},
                        {'source_id':'b','source_in':34.,'source_out':49.,'timeline_in':15.,'timeline_out':30.,'playback_speed':1.,'transition':{'duration':0.}}]}


def approve(row):
    row['evidence']={'status':'APPROVED','origin':'human_source_review','dialogue_safe':True,'source_sha256':SHA,
                     'reason':'Test source-reviewed reaction','reference':'fixture','continuity':'same_event',
                     'operation_sha256':ed.operation_digest(row)}
    return row


def command(**changes):
    return approve({'id':'r1','kind':'reaction','segment_index':0,'start_frame':100,'frame_count':30,
                    'source_scene_id':'c','source_start':61.,'visual_subject_role':'listener_reaction',
                    'face_box':{'x':.4,'y':.2,'w':.15,'h':.25}, **changes})


def attached(p=None, rows=None):
    p = plan() if p is None else p
    p['editorial_direction_v21']=ed.compile_direction(p, SCENES, [command()] if rows is None else rows, COUNTS, 120.)
    return p


class ContractTests(unittest.TestCase):
    def test_compile_immutable_audio(self):
        p=plan(); before=copy.deepcopy(p); fingerprint=ed.audio_contract(p)
        compiled=ed.compile_direction(p,SCENES,[command()],COUNTS,120.)
        self.assertEqual(p,before); p['editorial_direction_v21']=compiled
        self.assertEqual(ed.audio_contract(p),fingerprint)
        self.assertEqual(ed.validate_direction(p,COUNTS,120.,SHA,SCENES)[0]['source_end'],62.)

    def test_legacy_untouched(self):
        self.assertEqual(ed.validate_direction(plan(),None,None,None,None),[])

    def test_source_hash_mismatch(self):
        with self.assertRaisesRegex(ValueError,'source_mismatch'):
            ed.validate_direction(attached(),COUNTS,120.,'b'*64,SCENES)

    def test_scene_cache_stale(self):
        changed=copy.deepcopy(SCENES); changed[2]['end']=79.
        with self.assertRaisesRegex(ValueError,'scene_boundaries'):
            ed.validate_direction(attached(),COUNTS,120.,SHA,changed)

    def test_stale_timeline(self):
        p=attached(); p['retained_dialogue_timeline']['words'][0]['w']='changed'
        with self.assertRaisesRegex(ValueError,'stale_editorial_direction'):
            ed.validate_direction(p,COUNTS,120.,SHA,SCENES)

    def test_stale_command_approval(self):
        r=command(); r['source_start']=62.
        with self.assertRaisesRegex(ValueError,'stale_operation_evidence'):
            attached(rows=[r])

    def test_unapproved(self):
        r=command(); r['evidence']['status']='REVIEW_REQUIRED'
        with self.assertRaisesRegex(ValueError,'missing_editorial_approval'):
            attached(rows=[r])

    def test_dialogue_safety_required(self):
        r=command();r['evidence']['dialogue_safe']=False
        with self.assertRaisesRegex(ValueError,'dialogue_or_source_evidence_missing'):
            attached(rows=[r])

    def test_unknown_scene(self):
        with self.assertRaisesRegex(ValueError,'unknown_source_scene'):
            attached(rows=[command(source_scene_id='missing')])

    def test_excluded_scene(self):
        scenes=copy.deepcopy(SCENES);scenes[2]["excluded"]=True
        with self.assertRaisesRegex(ValueError,"excluded_source_scene"):
            ed.compile_direction(plan(),scenes,[command()],COUNTS,120.)

    def test_out_of_bounds(self):
        with self.assertRaisesRegex(ValueError,'outside_scene'):
            attached(rows=[command(source_start=79.5)])

    def test_repeated_video(self):
        with self.assertRaisesRegex(ValueError,'repeats_retained'):
            attached(rows=[command(source_scene_id='a',source_start=2.)])

    def test_two_commands_same_parent(self):
        with self.assertRaisesRegex(ValueError,'duplicate_parent'):
            attached(rows=[command(),command(id='r2',source_scene_id='d',source_start=91.)])

    def test_two_commands_same_source(self):
        with self.assertRaisesRegex(ValueError,'repeats_other'):
            attached(rows=[command(),command(id='r2',segment_index=1)])

    def test_output_frame_bounds(self):
        with self.assertRaisesRegex(ValueError,'output_frame_window'):
            attached(rows=[command(start_frame=440)])

    def test_crossfade_rejected(self):
        p=plan();p['segments'][1]['transition']['duration']=.2
        with self.assertRaisesRegex(ValueError,'crossfade_timeline'):
            attached(p)

    def test_native_clock(self):
        with self.assertRaisesRegex(ValueError,'frame_clock_mismatch'):
            ed.compile_direction(plan(),SCENES,[command()],[449,450],120.)

    def test_valid_j_cut(self):
        p=attached(rows=[command(kind='j_cut',segment_index=1,start_frame=0,source_scene_id='a',source_start=16.)])
        self.assertEqual(ed.validate_direction(p,COUNTS,120.,SHA,SCENES)[0]['kind'],'j_cut')

    def test_valid_l_cut(self):
        p=attached(rows=[command(kind='l_cut',start_frame=420,source_scene_id='b',source_start=33.)])
        self.assertEqual(ed.validate_direction(p,COUNTS,120.,SHA,SCENES)[0]['kind'],'l_cut')

    def test_j_cut_wrong_side(self):
        with self.assertRaisesRegex(ValueError,'invalid_j_cut_binding'):
            attached(rows=[command(kind='j_cut',segment_index=1,start_frame=1,source_scene_id='a',source_start=16.)])

    def test_l_cut_not_adjacent(self):
        with self.assertRaisesRegex(ValueError,'not_adjacent'):
            attached(rows=[command(kind='l_cut',start_frame=420,source_scene_id='b',source_start=31.)])

    def test_object_insert(self):
        r=command(kind='semantic_insert',visual_subject_role='action_or_object',face_box=None,crop_center=[.3,.5])
        self.assertEqual(ed.validate_direction(attached(rows=[r]),COUNTS,120.,SHA,SCENES)[0]['crop_center'],[.3,.5])

    def test_proposal_not_approval(self):
        rows=ed.propose_adjacent_cuts(plan(),SCENES,COUNTS)
        self.assertEqual({r['kind'] for r in rows},{'j_cut','l_cut'})
        self.assertTrue(all(r['evidence']['status']=='REVIEW_REQUIRED' for r in rows))

    def test_native_fractional_frame_clock(self):
        p=plan(); p['total_duration']=30.04; p['semantic_timeline']['total_frames']=902
        counts=[451,451]
        p['editorial_direction_v21']=ed.compile_direction(p,SCENES,[command()],counts,120.)
        self.assertEqual(len(ed.validate_direction(p,counts,120.,SHA,SCENES)),1)

    def test_visual_retrieval_not_semantic_approval(self):
        p=plan();p['segments'][0]['event_id']='e1';p['segments'][1]['event_id']='e2'
        scenes=copy.deepcopy(SCENES);scenes[2]['face_box']={'x':.4,'y':.2,'w':.15,'h':.25}
        rows=ed.propose_visual_candidates(p,scenes,[{'id':'e1','shot_ids':['a','c']},{'id':'e2','shot_ids':['b','d']}],COUNTS)
        self.assertEqual(len(rows),2);self.assertEqual({r['kind'] for r in rows},{'reaction','semantic_insert'})
        self.assertTrue(all(r['evidence']['status']=='REVIEW_REQUIRED' for r in rows))
        self.assertTrue(all(r['retrieval_evidence']['semantic_relation']=='NOT_CONFIRMED' for r in rows))

    def test_invalid_face_box(self):
        with self.assertRaisesRegex(ValueError,'invalid_source_face_box'):
            attached(rows=[command(face_box={'x':.9,'y':.2,'w':.2,'h':.2})])


@unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg unavailable')
class PixelTests(unittest.TestCase):
    """Real FFmpeg graph: verify frame positions and unchanged decoded PCM.

    Deliberately use small lossless synthetic clips; no claim about film or
    native Smart Reframe integration follows from this test.
    """
    def run_case(self,start,count):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp); base=tmp/'base.mkv'; out=tmp/'out.mkv'
            args=['ffmpeg','-v','error','-y','-f','lavfi','-i','color=red:s=64x96:r=30:d=3',
                  '-f','lavfi','-i','sine=frequency=440:sample_rate=48000:duration=3']
            subprocess.run(args+['-map','0:v','-map','1:a','-c:v','ffv1','-c:a','pcm_s16le',str(base)],check=True,timeout=30)
            pieces,label=ed.splice_graph(0,90,start,count,'edalt0')
            graph=';'.join(['[0:v]settb=1/30,setpts=N[v0]',
                            f'[1:v]trim=end_frame={count},settb=1/30,setpts=N[edalt0]',*pieces])
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(base),'-f','lavfi','-i','color=blue:s=64x96:r=30:d=3',
                            '-filter_complex',graph,'-map',f'[{label}]','-map','0:a:0','-c:v','ffv1','-c:a','pcm_s16le',str(out)],check=True,timeout=30)
            def pcm(p):
                return subprocess.check_output(['ffmpeg','-v','error','-i',str(p),'-map','0:a:0','-f','s16le','-c:a','pcm_s16le','-'],timeout=30)
            self.assertEqual(hashlib.sha256(pcm(base)).digest(),hashlib.sha256(pcm(out)).digest())
            raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(out),'-vf','scale=2:2,format=rgb24','-f','rawvideo','-'],timeout=30)
            self.assertEqual(len(raw),90*12)
            blue=[i for i in range(90) if raw[i*12+2]>raw[i*12]]
            self.assertEqual(blue,list(range(start,start+count)))

    def test_middle_reaction(self):self.run_case(30,24)
    def test_j_cut_head(self):self.run_case(0,24)
    def test_l_cut_tail(self):self.run_case(66,24)
    def test_full_parent_replacement(self):self.run_case(0,90)

    def test_j_l_cut_against_independent_dialogue_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            sources=[]
            for i,(color,tone) in enumerate([('red',440),('blue',660)]):
                path=tmp/f'in{i}.mkv';sources.append(path)
                subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i',f'color={color}:s=64x96:r=30:d=2',
                                '-f','lavfi','-i',f'sine=frequency={tone}:sample_rate=48000:duration=2',
                                '-map','0:v','-map','1:a','-c:v','ffv1','-c:a','pcm_s16le',str(path)],check=True,timeout=30)
            # Native parent video: 45 frames each; audio: 1.5 s each. The
            # alternate video input is an unused 12-frame handle, no audio.
            args=['ffmpeg','-v','error','-y','-i',str(sources[0]),'-i',str(sources[1])]
            base_filters=['[0:v]trim=end_frame=45,settb=1/30,setpts=N[v0]',
                          '[1:v]trim=end_frame=45,settb=1/30,setpts=N[v1]',
                          '[0:a]atrim=duration=1.5,asetpts=N/SR/TB[a0]',
                          '[1:a]atrim=duration=1.5,asetpts=N/SR/TB[a1]',
                          '[a0][a1]concat=n=2:v=0:a=1[aout]']
            def run(graph,path,extra=None):
                subprocess.run(args+(extra or [])+['-filter_complex',';'.join(graph),'-map','[vout]','-map','[aout]',
                               '-c:v','ffv1','-c:a','pcm_s16le',str(path)],check=True,timeout=30)
            base=tmp/'baseline.mkv';run(base_filters+['[v0][v1]concat=n=2:v=1:a=0[vout]'],base)
            def pcm(p):return subprocess.check_output(['ffmpeg','-v','error','-i',str(p),'-map','0:a:0','-c:a','pcm_s16le','-f','s16le','-'],timeout=30)
            original=pcm(base)
            self.assertEqual(len(original),3*48000*2)
            for kind,parent,start,expected,color in [('j',1,0,57,'red'),('l',0,33,33,'blue')]:
                pieces,label=ed.splice_graph(parent,45,start,12,'edalt')
                final=tmp/f'{kind}.mkv';labels=['v0','v1'];labels[parent]=label
                run(base_filters+['[2:v]trim=end_frame=12,settb=1/30,setpts=N[edalt]',*pieces,
                                  f'[{labels[0]}][{labels[1]}]concat=n=2:v=1:a=0[vout]'],final,
                    ['-f','lavfi','-i',f'color={color}:s=64x96:r=30:d=1'])
                self.assertEqual(pcm(final),original)
                raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(final),'-vf','scale=2:2,format=rgb24','-f','rawvideo','-'],timeout=30)
                self.assertEqual(len(raw),90*12)
                first_blue=next(i for i in range(90) if raw[i*12+2]>raw[i*12])
                self.assertEqual(first_blue,expected)



if __name__=='__main__':unittest.main(verbosity=2)
