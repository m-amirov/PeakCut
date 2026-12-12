"""Local A/B replay of saved Editorial V2 plans; no ASR or AI calls.

Does not rebuild the montage or overwrite existing variants. Uses the V2
replay option reconstruction from the inspected baseline. Parent job options
may have changed since the old render; compare audio and captions explicitly.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, shutil, subprocess, sys, time
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:sys.path.insert(0,str(REPO))
from studio import cinematic
from tools.render_editorial_intelligence_v11 import sha256, media_measurement
from tools.render_editorial_intelligence_v2 import _canonical, V2_PLAN_NAMES
from tools.audit_editorial_execution_v2 import edit_signature

PROBLEM_TIMES={'editorial-v2-c02-a-spider-compact':[0,8,14,22,32],
               'editorial-v2-c02-b-spider-extended':[0,8,14,22,32],
               'editorial-v2-c04-money-renegotiation':[2,14]}
OUTPUT_DIR_NAMES = {
    'editorial-v2-c02-a-spider-compact': 'smart-reframe-v2-c02-a',
    'editorial-v2-c02-b-spider-extended': 'smart-reframe-v2-c02-b',
    'editorial-v2-c04-money-renegotiation': 'smart-reframe-v2-c04',
}

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,obj):
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def pcm_hash(path):
    # Compare decoded native audio content, not container/encoder metadata.
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:a:0','-c:a','pcm_s16le','-f','s16le','-'])
    return hashlib.sha256(raw).hexdigest()

def frame(path,t,size):
    from PIL import Image
    import io
    data=subprocess.check_output(['ffmpeg','-v','error','-ss',str(t),'-i',str(path),'-frames:v','1','-vf',f'scale={size[0]}:{size[1]}','-f','image2pipe','-vcodec','png','-'])
    return Image.open(io.BytesIO(data)).convert('RGB')

def source_time(plan, timeline_time):
    for segment in plan.get('segments') or []:
        left=float(segment.get('timeline_in') or 0); right=float(segment.get('timeline_out') or 0)
        if left <= timeline_time <= right:
            speed=max(0.01,float(segment.get('playback_speed') or 1.0))
            return float(segment.get('source_in') or 0)+(timeline_time-left)*speed
    return None

def contact_sheet(source,old,new,plan,times,path,status):
    from PIL import Image,ImageDraw
    widths=(432,216,216); gap=12; header=46; row_height=420
    canvas=Image.new('RGB',(sum(widths)+gap*4,row_height*len(times)+header),(20,20,20));d=ImageDraw.Draw(canvas)
    x_source=gap; x_old=x_source+widths[0]+gap; x_new=x_old+widths[1]+gap
    d.text((x_source,8),'SOURCE 16:9',fill='white');d.text((x_old,8),'BEFORE',fill='white');d.text((x_new,8),'AFTER',fill='white')
    for i,t in enumerate(times):
        y=header+i*row_height; source_t=source_time(plan,t)
        d.text((x_source,y),f'output {t:.2f}s / source {source_t:.3f}s' if source_t is not None else f'output {t:.2f}s',fill='white')
        canvas.paste(frame(source,source_t or 0,(432,243)),(x_source,y+22))
        canvas.paste(frame(old,t,(216,384)),(x_old,y+22));canvas.paste(frame(new,t,(216,384)),(x_new,y+22))
        d.text((x_new,y+390),status,fill='white')
    canvas.save(path,quality=92)

def get_options(root,job,plan,candidate_id,corrections):
    canonical_path, canonical=_canonical(root)
    blocks=read(root/'semantic-blocks-source.json').get('blocks') or []
    scene_data=read(root/'scene-analysis.json') if (root/'scene-analysis.json').is_file() else {}
    source_scene_boundaries=[{'id':str(row.get('id') or ''),'start':float(row.get('start') or 0),
                              'end':float(row.get('end') or 0)} for row in (scene_data.get('scenes') or [])
                             if isinstance(row,dict) and float(row.get('end') or 0)>float(row.get('start') or 0)]
    options=cinematic.normalize_options(job.get('effective_options') or job.get('options') or {})
    options.update({'ai_mode':'disabled','ai_scene_selector':False,'duration_mode':'adaptive',
        'duration_min_seconds':30,'duration_max_seconds':60,'product_profile':'cinematic-story-v3',
        'edit_mode':'cinematic_story','story_arc_mode':'story_first','story_arc_require_candidate':True,
        'reuse_cached_dialogue':True,'_cinematic_story_local_selection':True,'_story_playback_speed_override':1.0,
        '_cinematic_story_semantic_blocks':copy.deepcopy(blocks),
        '_cinematic_story_canonical_words':canonical.get('words') or [],
        '_speech_index_reference':cinematic._speech_index_reference(canonical_path,canonical,canonical.get('search_scope') or 'full_source'),
        'caption_display_corrections':copy.deepcopy(corrections.get('corrections') or [])})
    if source_scene_boundaries:
        options['_source_scene_boundaries']=source_scene_boundaries
    options['_locked_captions']=True
    if candidate_id.startswith('editorial-v2-c02-'):options['music_volume_db']=-4.0
    if candidate_id=='editorial-v2-c02-b-spider-extended':
        options.update(smooth_transitions=False,transition_style='hard_cut',beat_sync=False,dynamic_zoom=False,music_volume_db=-4.5)
    if candidate_id=='editorial-v2-c04-money-renegotiation':
        options.update(smooth_transitions=False,transition_style='hard_cut',beat_sync=False)
    active=root/'active-speaker-semantic-story-v3'/'active-speaker-index.json'
    if active.is_file():options['_active_speaker_index']=read(active)
    return options

def run(root,job,source,source_hash,corrections,candidate_id):
    old=root/V2_PLAN_NAMES[candidate_id];new=root/OUTPUT_DIR_NAMES[candidate_id]
    if new.exists():raise RuntimeError(f'refusing_to_overwrite:{new}')
    plan=read(old/'edit-plan.json'); candidate=read(old/'editorial-candidate.json')
    if plan.get('source_sha256')!=source_hash or candidate.get('source_sha256')!=source_hash:raise RuntimeError('saved_source_provenance_mismatch')
    if candidate.get('candidate_id')!=candidate_id:raise RuntimeError('saved_candidate_mismatch')
    old_mp4=old/'result.mp4'; old_hash=sha256(old_mp4); plan_hash=sha256(old/'edit-plan.json')
    old_report=read(old/'production-validation.json')
    options=get_options(root,job,plan,candidate_id,corrections)
    expected_volume=(old_report.get('replay_options') or {}).get('effective_music_volume_db')
    if expected_volume is not None:
        options['music_volume_db']=expected_volume
    music=job.get('selected_music') or {}; music_path=Path(music['path']) if music.get('path') else None
    if music_path and not music_path.is_file():raise RuntimeError('saved_music_missing')
    new.mkdir()
    try:
        for name in ('edit-plan.json','editorial-candidate.json','captions.ass','captions-timeline.json','captions.srt','source-bound-validation.json'):
            src=old/name
            if src.is_file():shutil.copy2(src,new/name)
        if not (new/'captions.ass').is_file() or not (new/'captions-timeline.json').is_file():raise RuntimeError('saved_caption_artifacts_missing')
        begin=time.monotonic();output=new/'result.mp4'
        render_result=cinematic.render_plan(source,music_path,copy.deepcopy(plan),options,output,captions_ass=new/'captions.ass')
        gate=cinematic.quality_gate(plan,output,new/'captions-timeline.json',new/'captions.ass');write(new/'quality-gate.json',gate)
        measurement=media_measurement(output)
        old_contract=read(old/'render-contract.json');new_contract=read(new/'render-contract.json')
        expected=edit_signature(plan);after=edit_signature(read(new/'edit-plan.json'))
        # Validate that the renderer itself consumed the same source/timeline segments.
        exact_plan=expected==after and old_contract.get('segments')==new_contract.get('segments')
        audio_same=pcm_hash(old_mp4)==pcm_hash(output)
        captions_same=sha256(old/'captions.ass')==sha256(new/'captions.ass')
        contact_sheet(source,old_mp4,output,plan,PROBLEM_TIMES[candidate_id],new/'before-after-source-problem-times.jpg',
                      'technical: inspect after / human review pending')
        report={'candidate_id':candidate_id,'baseline':str(old_mp4),'output':str(output),'locked_edit_plan':exact_plan,
                'baseline_preserved':sha256(old_mp4)==old_hash and sha256(old/'edit-plan.json')==plan_hash,
                'decoded_audio_identical':audio_same,'ass_identical':captions_same,
                'options_provenance':'reconstructed_from_parent_job_and_saved_variant_replay_overrides',
                'controlled_ab':exact_plan and audio_same and captions_same,
                'technical_status':gate.get('technical_status'),'media':measurement,'render':render_result,
                'elapsed_seconds':round(time.monotonic()-begin,3),'artistic_acceptance':'PENDING_USER_REVIEW',
                'listening_acceptance':'NOT_RUN','asr_rerun':False,'paid_ai_calls':0}
        write(new/'subject-framing-v2-validation.json',report)
    except Exception:
        shutil.rmtree(new,ignore_errors=False)
        raise
    print(json.dumps({k:v for k,v in report.items() if k not in ('render','media')},ensure_ascii=False))
    if not report['baseline_preserved']:raise RuntimeError('baseline_changed')
    return report

def short_probe(root,job,source,source_hash,corrections,candidate_id,segment_index):
    """Render one saved source segment through the production renderer."""
    old=root/V2_PLAN_NAMES[candidate_id]; plan=read(old/'edit-plan.json')
    candidate=read(old/'editorial-candidate.json');
    if plan.get('source_sha256')!=source_hash or candidate.get('source_id') and candidate.get('source_sha256')!=source_hash: raise RuntimeError('saved_source_provenance_mismatch')
    segments=plan.get('segments') or []
    if not 0 <= segment_index < len(segments): raise ValueError('segment_index_out_of_range')
    seg=copy.deepcopy(segments[segment_index]); duration=float(seg['source_out'])-float(seg['source_in'])
    seg['timeline_in']=0.0; seg['timeline_out']=round(duration,3); seg['transition']={'type':'hard_cut','duration':0.0}
    probe=copy.deepcopy(plan); probe['segments']=[seg]; probe['total_duration']=round(duration,3); probe.pop('requested_duration',None)
    probe['duration_mode']='fixed'; probe['duration_range']={}; probe['semantic_timeline']={**(probe.get('semantic_timeline') or {}),'total_frames':round(duration*30),'total_duration':round(duration,3)}
    options=get_options(root,job,probe,candidate_id,corrections)
    options.update({'duration':15,'duration_mode':'fixed','caption_mode':'off','audio_mode':'original_audio','music_source':'original_audio','dynamic_zoom':False})
    probe_dir=root/'smart-reframe-v2-short-probes-v8'/OUTPUT_DIR_NAMES[candidate_id]
    probe_dir.mkdir(parents=True,exist_ok=True)
    out=probe_dir/f'{OUTPUT_DIR_NAMES[candidate_id]}-segment-{segment_index:02d}.mp4'
    if out.exists():raise RuntimeError(f'refusing_to_overwrite:{out}')
    started=time.monotonic()
    result=cinematic.render_plan(source,None,probe,options,out,captions_ass=None)
    measurement=media_measurement(out)
    report={'candidate_id':candidate_id,'segment_index':segment_index,'output':str(out),'source_in':seg['source_in'],'source_out':seg['source_out'],'elapsed_seconds':round(time.monotonic()-started,3),'render':result,'media':measurement,'paid_ai_calls':0,'asr_rerun':False}
    write(out.parent/f'{out.stem}.json',report)
    print(json.dumps(report,ensure_ascii=False))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job-id',default='cin-fe3a4e9cfefd42');p.add_argument('--user',default='u_local');p.add_argument('--candidate-id',action='append',choices=sorted(V2_PLAN_NAMES));p.add_argument('--short-probe',action='store_true');p.add_argument('--segment-index',type=int);a=p.parse_args()
    root=(REPO/'data'/'users'/a.user/'cinematic'/a.job_id).resolve();job=read(root/'job.json');source=root/'source.mkv';source_hash=sha256(source)
    if source_hash!=job.get('source_sha256'):raise RuntimeError('source_hash_mismatch')
    corrections=read(root/'caption-display-corrections.json')
    if corrections.get('source_sha256')!=source_hash:raise RuntimeError('caption_correction_source_hash_mismatch')
    selected=a.candidate_id or V2_PLAN_NAMES
    if a.short_probe:
        if a.segment_index is None: raise SystemExit('--segment-index is required with --short-probe')
        reports=[short_probe(root,job,source,source_hash,corrections,cid,a.segment_index) for cid in selected]
        return 0 if all(r['media']['full_decode']['status']=='PASS' for r in reports) else 1
    reports=[run(root,job,source,source_hash,corrections,cid) for cid in selected]
    return 0 if all(r['technical_status']=='PASS' and r['controlled_ab'] and r['media']['full_decode']['status']=='PASS' for r in reports) else 1
if __name__=='__main__':raise SystemExit(main())
