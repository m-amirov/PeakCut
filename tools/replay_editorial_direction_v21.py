"""Local V2.1 source-review → native render → controlled A/B, no ASR or AI.

The review file is an explicit input. REVIEW_REQUIRED suggestions never render.
Uses existing Smart Reframe V2 replay options and native render_plan.
"""
from __future__ import annotations
import argparse
import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0,str(REPO))
from studio import cinematic, editorial_direction_v21 as ed
from tools.render_editorial_intelligence_v11 import media_measurement
from tools.render_editorial_intelligence_v2 import V2_PLAN_NAMES
from tools.replay_subject_framing_v2 import OUTPUT_DIR_NAMES, get_options, pcm_hash, frame


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, data, *, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if replace:
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n", encoding='utf-8')
        return
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def load_context(args):
    root=(REPO/'data'/'users'/args.user/'cinematic'/args.job_id).resolve()
    if not root.is_relative_to((REPO/'data'/'users').resolve()):
        raise ValueError('job_path_outside_data')
    baseline=root/OUTPUT_DIR_NAMES[args.candidate_id]
    plan=read(baseline/'edit-plan.json')
    job=read(root/'job.json')
    source=root/'source.mkv'
    source_hash=ed.file_sha(source)
    if source_hash != job.get('source_sha256') or source_hash != plan.get('source_sha256'):
        raise ValueError('source_provenance_mismatch')
    scene_data=read(root/'scene-analysis.json')
    event_data=read(root/'event-analysis.json')
    scenes=scene_data.get('scenes') if isinstance(scene_data,dict) else scene_data
    events=event_data.get('events') if isinstance(event_data,dict) else event_data
    if not isinstance(scenes,list) or not isinstance(events,list):
        raise ValueError('cached_source_analysis_missing')
    source_info=cinematic._probe(source)
    count=cinematic._segment_frame_counts(plan['segments'],int((plan.get('semantic_timeline') or {}).get('total_frames') or 0))
    return root,baseline,plan,job,source,source_hash,scenes,events,source_info,count


def proposals(args, context):
    root,baseline,plan,job,source,sha,scenes,events,info,counts=context
    rows=ed.propose_adjacent_cuts(plan,scenes,counts)+ed.propose_visual_candidates(plan,scenes,events,counts)
    data={'version':ed.VERSION,'candidate_id':args.candidate_id,'source_sha256':sha,
          'audio_contract_sha256':ed.audio_contract(plan),'frame_counts':counts,
          'status':'REVIEW_REQUIRED','proposals':rows,'commands':[],
          'note':'Copy only independently source-reviewed commands into commands. Suggestions are not semantic proof.'}
    write(args.output,data)
    print(json.dumps({'status':'REVIEW_REQUIRED','proposals':len(rows),'output':str(args.output)},ensure_ascii=False))
    return 0


def verified_review(args, context, seal=False):
    root,baseline,plan,job,source,sha,scenes,events,info,counts=context
    review=read(args.review)
    if review.get('version')!=ed.VERSION or review.get('candidate_id')!=args.candidate_id or review.get('source_sha256')!=sha or review.get('audio_contract_sha256')!=ed.audio_contract(plan) or review.get('frame_counts')!=counts:
        raise ValueError('stale_review_file')
    rows=copy.deepcopy(review.get('commands'))
    if not isinstance(rows,list) or not rows:
        raise ValueError('no_reviewed_commands')
    if seal:
        for row in rows:
            ev=row.get('evidence')
            if not isinstance(ev,dict) or ev.get('status')!='APPROVED':
                raise ValueError('explicit_source_review_required')
            digest=ed.operation_digest(row)
            if ev.get('operation_sha256') not in (None,digest):
                raise ValueError('existing_operation_approval_stale')
            ev['operation_sha256']=digest
    direction=ed.compile_direction(plan,scenes,rows,counts,info['duration'])
    if seal:
        write(args.output,{**review,'commands':rows,'status':'SOURCE_REVIEW_DECLARED','direction':direction})
    return direction


def sample_frames(path):
    import numpy as np
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:v:0','-vf','scale=96:170,format=gray','-f','rawvideo','-'],timeout=300)
    return np.frombuffer(raw,dtype=np.uint8).reshape((-1,170,96))


def visual_diff(before,after,rows,counts):
    import numpy as np
    a,b=sample_frames(before),sample_frames(after)
    if a.shape!=b.shape or len(a)!=sum(counts):
        return {'status':'FRAME_CLOCK_MISMATCH','before_frames':len(a),'after_frames':len(b)}
    # Chunk to limit memory on the target 32GB machine.
    deltas=np.array([np.abs(x.astype(np.int16)-y.astype(np.int16)).mean() for x,y in zip(a,b)])
    mask=np.zeros(len(a),dtype=bool)
    metrics=[]
    for row in rows:
        first=sum(counts[:row['segment_index']])+row['start_frame']; end=first+row['frame_count']
        mask[first:end]=True
        metrics.append({'id':row['id'],'output_frame_start':first,'output_frame_end_exclusive':end,
                        'mean_abs_gray_delta':float(deltas[first:end].mean()),
                        'frames_changed_above_2_gray_levels':int((deltas[first:end]>2).sum())})
    return {'status':'MEASURED','frame_count':len(a),'commands':metrics,
            'outside_mean_abs_gray_delta':float(deltas[~mask].mean()) if (~mask).any() else None,
            'scope':'downsampled grayscale difference, not semantic or source-pixel proof'}


def comparison_sheet(source,before,after,rows,counts,path):
    from PIL import Image,ImageDraw
    picks=[]
    for row in rows:
        offset=sum(counts[:row['segment_index']])+row['start_frame']
        for local in sorted({0,row['frame_count']//2,row['frame_count']-1}):
            picks.append((row,(offset+local)/ed.FPS,row['source_start']+local/ed.FPS))
    canvas=Image.new('RGB',(912,40+len(picks)*422),(22,22,22));d=ImageDraw.Draw(canvas)
    d.text((12,8),'APPROVED SOURCE',fill='white');d.text((456,8),'BASELINE',fill='white');d.text((684,8),'V2.1',fill='white')
    for i,(row,t,st) in enumerate(picks):
        y=40+i*422
        d.text((12,y),f"{row['id']}  output {t:.3f}s / source {st:.3f}s",fill='white')
        canvas.paste(frame(source,st,(432,243)),(12,y+22))
        canvas.paste(frame(before,t,(216,384)),(456,y+22))
        canvas.paste(frame(after,t,(216,384)),(684,y+22))
    canvas.save(path,quality=90)


def render(args, context):
    root,baseline,plan,job,source,sha,scenes,events,info,counts=context
    review_data=read(args.review)
    direction=verified_review(args,context)
    old=baseline/'result.mp4'; old_plan=baseline/'edit-plan.json'
    old_hashes={p.name:ed.file_sha(p) for p in (old,old_plan,baseline/'captions.ass',baseline/'captions-timeline.json')}
    corrections=read(root/'caption-display-corrections.json')
    if corrections.get('source_sha256')!=sha:
        raise ValueError('caption_correction_source_mismatch')
    options=get_options(root,job,plan,args.candidate_id,corrections)
    old_report=read(root/V2_PLAN_NAMES[args.candidate_id]/'production-validation.json')
    volume=(old_report.get('replay_options') or {}).get('effective_music_volume_db')
    if volume is not None:
        options['music_volume_db']=volume
    options['_locked_captions']=True
    # The current cached scene clock is checked again inside native render_plan.
    options['_source_scene_boundaries']=[{'id':str(r['id']),'start':float(r['start']),'end':float(r['end'])} for r in scenes]
    music=job.get('selected_music') or {}; music_path=Path(music['path']) if music.get('path') else None
    if music_path and not music_path.is_file():
        raise ValueError('saved_music_missing')
    new=root/f"editorial-v21-{OUTPUT_DIR_NAMES[args.candidate_id].removeprefix('smart-reframe-v2-')}-{args.variant}"
    if new.exists():
        raise ValueError(f'refusing_to_overwrite:{new}')
    new.mkdir()
    for name in ('captions.ass','captions-timeline.json','captions.srt','editorial-candidate.json'):
        p=baseline/name
        if p.is_file():
            shutil.copy2(p,new/name)
    plan=copy.deepcopy(plan);plan['editorial_direction_v21']=direction
    write(new/'edit-plan.json',plan)
    output=new/'result.mp4'; began=time.monotonic()
    render_result=cinematic.render_plan(source,music_path,plan,options,output,captions_ass=new/'captions.ass')
    gate=cinematic.quality_gate(plan,output,new/'captions-timeline.json',new/'captions.ass')
    write(new/'quality-gate.json',gate)
    measurement=media_measurement(output)
    native_trace=read(new/'editorial-execution-v21.json')
    applied=[r for r in native_trace['commands'] if r.get('status')=='GRAPH_APPLIED']
    old_contract=read(baseline/'render-contract.json');new_contract=read(new/'render-contract.json')
    diff=visual_diff(old,output,applied,counts)
    diff_by_id={row['id']: row for row in diff.get('commands') or []}
    for row in native_trace.get('commands') or []:
        measured=diff_by_id.get(row.get('id'))
        if measured:
            row['measured_change']=measured
    rejected=[r for r in native_trace.get('commands') or []
              if r.get('status') in {'REJECTED','NOT_APPLIED'}]
    changed_frames=sum(int(row.get('frames_changed_above_2_gray_levels') or 0)
                       for row in diff.get('commands') or [])
    native_trace['execution_statistics']={
        'proposed_commands':len(review_data.get('proposals') or []),
        'approved_commands':len(direction.get('commands') or []),
        'applied_commands':len(applied),
        'rejected_commands':len(rejected),
        'not_applied_command_ids':[row.get('id') for row in rejected],
        'changed_frames_above_2_gray_levels':changed_frames,
        'changed_seconds':round(changed_frames/ed.FPS,6),
        'rejection_reasons':{str(row.get('id')):row.get('reason') for row in rejected},
        'measurement_scope':'decoded baseline-vs-output downsampled grayscale difference',
    }
    write(new/'editorial-execution-v21.json',native_trace,replace=True)
    if applied:
        comparison_sheet(source,old,output,applied,counts,new/'editorial-before-after.jpg')
    same_audio=pcm_hash(old)==pcm_hash(output)
    same_ass=old_hashes['captions.ass']==ed.file_sha(new/'captions.ass')
    same_clock=old_contract.get('segments')==new_contract.get('segments')
    preserved=all(ed.file_sha(baseline/name)==digest for name,digest in old_hashes.items())
    all_applied={r['id'] for r in applied}=={r['id'] for r in direction['commands']}
    changed=bool(applied) and diff.get('status')=='MEASURED' and all(r['frames_changed_above_2_gray_levels']>0 for r in diff['commands'])
    technical=gate.get('technical_status')=='PASS' and measurement['full_decode']['status']=='PASS'
    # This is an A/B validation result, not a new global Quality Gate.
    report={'version':ed.VERSION,'candidate_id':args.candidate_id,'output':str(output),'baseline':str(old),
            'technical_status':'PASS' if technical else 'FAIL',
            'controlled_ab':same_audio and same_ass and same_clock and preserved,
            'all_reviewed_commands_applied':all_applied,'visible_change_measured':changed,
            'decoded_audio_identical':same_audio,'ass_identical':same_ass,'base_clock_identical':same_clock,
            'old_artifacts_preserved':preserved,'visual_difference':diff,'execution':native_trace,
            'measurement':measurement,'execution_statistics':native_trace['execution_statistics'],
            'render_seconds':round(time.monotonic()-began,3),
            'asr_rerun':False,'paid_ai_calls':0,'artistic_acceptance':'PENDING_USER_REVIEW','listening_acceptance':'NOT_RUN'}
    write(new/'editorial-v21-validation.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('measurement','execution')},ensure_ascii=False))
    return 0 if technical and report['controlled_ab'] and all_applied and changed else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('propose','seal','render'))
    p.add_argument('--job-id',default='cin-fe3a4e9cfefd42')
    p.add_argument('--user',default='u_local')
    p.add_argument('--candidate-id',required=True,choices=sorted(OUTPUT_DIR_NAMES))
    p.add_argument('--review',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--variant',default='r1')
    a=p.parse_args()
    if a.mode in ('seal','render') and not a.review:
        p.error('--review required')
    if a.mode in ('propose','seal') and not a.output:
        p.error('--output required')
    if not a.variant or len(a.variant)>40 or not all(c.isascii() and (c.isalnum() or c in '-_') for c in a.variant):
        p.error('invalid --variant')
    ctx=load_context(a)
    if a.mode=='propose':return proposals(a,ctx)
    if a.mode=='seal':verified_review(a,ctx,seal=True);return 0
    return render(a,ctx)

if __name__=='__main__':raise SystemExit(main())
