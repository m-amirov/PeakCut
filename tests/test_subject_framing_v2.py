import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from studio import subject_framing_v2 as v

def p(t,x,w=.10):return {'time':t,'box':{'x':x,'y':.25,'w':w,'h':.25},'confidence':.95}
def tr(name,ps):return {'id':name,'observations':ps}
T=[i/5 for i in range(10)]

def select(tracks,ref=None,anchors=None,confirmed=False,role='listener_reaction'):
    return v.choose_track(tracks,role=role,confirmed=confirmed,reference_box=ref,anchor_points=anchors,sample_times=T,start=0,end=2)

class FramingTests(unittest.TestCase):
    def test_composition_safety_corrects_measured_off_center_subject(self):
        observations = [p(0.1, .72), p(.5, .75), p(.9, .74)]
        result = v.composition_safety(observations, [], (.5, .5), 1920, 1080)
        self.assertEqual(result["action"], "STATIC_CORRECTION")
        self.assertEqual(result["before"]["status"], "SAMPLED_FACE_CLIPPED")
        self.assertEqual(result["after"]["status"], "SAMPLED_FACE_CONTAINED")
        self.assertGreater(result["center"][0], .65)
        kept = v.composition_safety(observations, [], result["center"], 1920, 1080)
        self.assertEqual(kept["action"], "KEEP")

    def test_composition_safety_does_not_invent_fullscreen_proof(self):
        missing = v.composition_safety([], [], (.5, .5), 1920, 1080)
        self.assertEqual(missing["action"], "UNRESOLVED")
        wide = v.composition_safety([p(.1, .2, .5)], [], (.5, .5), 1920, 1080)
        self.assertEqual(wide["action"], "UNRESOLVED")
        self.assertEqual(wide["reason"], "no_proven_fullscreen_static_crop")
        self.assertNotIn("center", wide)

    def test_motion_outside_static_seed(self):
        ps=[p(t,.1+i*.06) for i,t in enumerate(T)]
        r=select([tr('left',ps),tr('other',[p(t,.82) for t in T])],ps[0]['box'])
        self.assertEqual(r['selected_track_id'],'left'); self.assertEqual(r['status'],'TRACK_SELECTED')
        self.assertEqual(len(r['observed_points']),10)
    def test_time_local_speaker_over_static_wrong_face(self):
        a=[p(t,.68) for t in T]; b=[p(t,.1) for t in T]
        r=select([tr('wrong',b),tr('right',a)],b[0]['box'],a,True,'speaking_subject')
        self.assertEqual(r['selected_track_id'],'right')
    def test_no_identity_invention(self):
        r=select([tr('wrong',[p(t,.7) for t in T])],p(0,.1)['box'],confirmed=True,role='speaking_subject')
        self.assertEqual(r['status'],'UNRESOLVED');self.assertIsNone(r['selected_track_id'])
    def test_ambiguous_reference(self):
        a=[p(t,.30) for t in T]; b=[p(t,.30) for t in T]
        self.assertEqual(select([tr('a',a),tr('b',b)],a[0]['box'])['reason'],'ambiguous_reference_match')
    def test_no_face_intent(self):
        self.assertEqual(select([tr('a',[p(t,.4) for t in T])],role='action_or_object')['reason'],'no_face_intent_or_samples')
    def test_occlusion_large_gap(self):
        a=[p(t,.3) for t in T if t<.6 or t>1.2]
        self.assertEqual(select([tr('a',a)],a[0]['box'])['reason'],'insufficient_temporal_coverage')
    def test_short_loss_reacquisition(self):
        a=[p(t,.3) for t in T if t!=.8]
        self.assertEqual(select([tr('a',a)],a[0]['box'])['status'],'TRACK_SELECTED')
    def test_stable_camera(self):
        ps=[p(t,.3+(.01 if i%2 else 0)) for i,t in enumerate(T)]
        rows,_=v.camera_path(ps,1920,1080)
        self.assertEqual(len(set(r['center_x'] for r in rows)),1)
    def test_moving_containment(self):
        ps=[p(t,.1+i*.07) for i,t in enumerate(T)]; rows,_=v.camera_path(ps,1920,1080)
        self.assertEqual(v.audit_applied_path(ps,rows,(.5,.5),1920,1080)['status'],'SAMPLED_FACE_CONTAINED')
    def test_static_crop_clips(self):
        ps=[p(t,.78) for t in T]; a=v.audit_applied_path(ps,[],(.5,.5),1920,1080)
        self.assertEqual(a['clipped_samples'],10)
    def test_actual_reduced_trajectory_not_original(self):
        ps=[p(0,.1),p(1,.8),p(2,.1)]; rows,_=v.camera_path(ps,1920,1080)
        self.assertEqual(v.audit_applied_path(ps,[rows[0],rows[-1]],(.5,.5),1920,1080)['clipped_samples'],1)
    def test_too_wide(self):
        self.assertEqual(v.camera_path([p(0,.2,.6)],1920,1080)[1],'face_cannot_fit_full_frame')
    def test_independent_shots(self):
        a,_=v.camera_path([p(0,.1),p(.2,.1)],1920,1080);b,_=v.camera_path([p(1,.8),p(1.2,.8)],1920,1080)
        self.assertGreater(b[0]['center_x']-a[-1]['center_x'],.5)
    def test_audit_does_not_pan_through_a_hard_source_cut(self):
        observations = [p(0., .1), p(.9, .1), p(1., .8), p(1.2, .8)]
        render = [{'time':0., 'center_x':.15, 'center_y':.5},
                  {'time':1., 'center_x':.85, 'center_y':.5, 'cut_before':True}]
        self.assertEqual(v.audit_applied_path(observations, render, (.5,.5),1920,1080)['clipped_samples'],0)

    def test_missing_scene_has_explicit_boundary_not_previous_face(self):
        anchor = v.scene_boundary_path([], 2., (.45,.5), cut_before=True)
        self.assertTrue(anchor[0]['cut_before'])
        self.assertNotIn('box',anchor[0])
        self.assertEqual(anchor[0]['unmeasured_anchor'],'scene_without_face')

    def test_stale_reference_recovers_visible_face_without_identity_claim(self):
        right=[p(t,.78) for t in T]
        path,reason=v.visual_fallback_path([tr('new-local-track',right)],1920,1080,p(0,.1)['box'])
        self.assertEqual(reason,'visual_face_fallback_identity_unconfirmed')
        self.assertEqual(v.audit_applied_path(right,path,(.5,.5),1920,1080)['clipped_samples'],0)

    def test_speaker_switch_not_tied_to_reused_local_id(self):
        left=[p(t,.1) for t in T]; right=[p(t,.78) for t in T]
        window={'track_id':'left','source_start':0.,'source_end':2.,'points':right}
        self.assertLess(v._track_evidence_support(tr('left',left),window,allow_track_id=False)[0],.20)
        self.assertGreater(v._track_evidence_support(tr('right',right),window,allow_track_id=False)[0],.45)

    def test_local_track_id_without_spatial_proof_cannot_switch_speaker(self):
        left=[p(t,.1) for t in T]; right=[p(t,.78) for t in T]
        result=v.choose_track_sequence(
            [tr('left',left),tr('right',right)], role='speaking_subject',
            confirmed=True, reference_box=left[0]['box'], anchor_points=[],
            sample_times=T, start=0., end=2., speaker_evidence={
                'status':'CONFIRMED', 'windows':[{
                    'source_start':0., 'source_end':2., 'face_track_id':'right',
                    'score_logit':4.0,
                }]})
        self.assertEqual(result['switch_count'],0)
        self.assertTrue(all(point.get('track_id') == 'left'
                            for point in result['observed_points']))

    def test_missing_evidence(self):
        self.assertEqual(v.audit_applied_path([],[],(.5,.5),1920,1080)['status'],'NOT_MEASURED')
    def test_no_union_between_distant_faces(self):
        a=[p(t,.1) for t in T]; b=[p(t,.8) for t in T];r=select([tr('a',a),tr('b',b)],a[0]['box'])
        self.assertEqual(r['selected_track_id'],'a');self.assertEqual(len(r['observed_points']),10)

    def test_confirmed_active_speaker_switch_uses_hysteresis(self):
        left=[p(t,.1) for t in T]; right=[p(t,.78) for t in T]
        evidence={'status':'CONFIRMED','windows':[
            {'source_start':0.0,'source_end':0.9,'face_track_id':'left','score_logit':1.0,
             'points':left},
            {'source_start':0.9,'source_end':2.0,'face_track_id':'right','score_logit':1.8,
             'points':right},
        ]}
        r=v.choose_track_sequence([tr('left',left),tr('right',right)], role='speaking_subject',
                                  confirmed=True, reference_box=left[0]['box'], anchor_points=[],
                                  sample_times=T, start=0, end=2, speaker_evidence=evidence)
        self.assertEqual(r['switch_count'],1)
        self.assertEqual(r['switches'][0]['reason'],'confirmed_asd_hysteresis')
        self.assertEqual(r['switch_status'],'CONFIRMED')
        self.assertGreater(sum(point.get('track_id')=='right' for point in r['observed_points']),0)

    def test_unconfirmed_speaker_window_cannot_switch(self):
        left=[p(t,.1) for t in T]; right=[p(t,.78) for t in T]
        r=v.choose_track_sequence([tr('left',left),tr('right',right)], role='listener_reaction',
                                  confirmed=False, reference_box=left[0]['box'], anchor_points=[],
                                  sample_times=T, start=0, end=2,
                                  speaker_evidence={'status':'REJECTED','windows':[
                                      {'source_start':0,'source_end':2,'face_track_id':'right','score_logit':4.0}
                                  ]})
        self.assertEqual(r['switch_count'],0)
        self.assertTrue(all(point.get('box') == left[index]['box'] for index, point in enumerate(r['observed_points'])))
        self.assertEqual(r['selected_track_id'],'left')

if __name__=='__main__':unittest.main()
