"""Read-only evidence audit of Editorial replay artifacts (no ASR, no rendering).

Pass V1.1 / V2 variant directories containing edit-plan.json and optionally
editorial-candidate.json. Does not equate reported text with applied editing.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else None


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def edit_signature(plan):
    fields=('source_id','event_id','source_in','source_out','timeline_in','timeline_out','playback_speed','visual_role','visual_subject_role','transition')
    return [{k:s.get(k) for k in fields} for s in plan.get('segments') or []]


def union_duration(intervals):
    merged=[]
    for a,b in sorted(intervals):
        if b<=a:continue
        if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:merged.append((a,b))
    return sum(b-a for a,b in merged)


def audit_variant(root):
    plan=load(root/'edit-plan.json'); candidate=load(root/'editorial-candidate.json'); render=load(root/'render-contract.json')
    if not isinstance(plan,dict) or not plan.get('segments'):
        return {'path':str(root),'status':'NOT_MEASURED','reason':'missing_or_empty_edit_plan'}
    sig=edit_signature(plan); segments=plan['segments']; coverage=[]
    for row in (candidate or {}).get('selected_source_intervals') or []:
        start,end=float(row['start']),float(row['end']); overlaps=[]; unit_matches=[]
        for i,s in enumerate(segments):
            if str(s.get('event_id'))!=str(row.get('event_id')):continue
            a,b=max(start,float(s['source_in'])),min(end,float(s['source_out']))
            if b>a:
                overlaps.append((a,b))
                if str(row.get('unit_id')) in {str(x) for x in s.get('required_dialogue_unit_ids') or []}:unit_matches.append(i)
        duration=union_duration(overlaps)
        coverage.append({'unit_id':row.get('unit_id'),'event_id':row.get('event_id'),'source_start':start,'source_end':end,
                         'covered_source_seconds':round(duration,6),'requested_seconds':round(end-start,6),
                         'covered_within_one_frame':duration>=end-start-1/30-1e-6,'unit_id_bound_segments':unit_matches})
    roles={k:(candidate or {}).get(k) for k in ('structure','visual_narrative','pacing_policy','hook_unit_id','payoff_unit_id')}
    requested_events=list(dict.fromkeys(str(r.get('event_id')) for r in (candidate or {}).get('selected_source_intervals') or []))
    rendered_events=list(dict.fromkeys(str(r.get('event_id')) for r in segments))
    anchors={}
    for label,key in [('hook','hook_unit_id'),('payoff','payoff_unit_id')]:
        uid=(candidate or {}).get(key)
        matching=[r for r in coverage if str(r['unit_id'])==str(uid)] if uid else []
        anchors[label]={'unit_id':uid,'source_coverage':matching[0] if matching else None,
                        'status':'SOURCE_UNIT_COVERED' if matching and matching[0]['covered_within_one_frame'] else 'NOT_PROVEN'}
    return {'path':str(root),'status':'PLAN_INSPECTED','source_sha256':plan.get('source_sha256'),
            'candidate_available':isinstance(candidate,dict),'render_contract_available':isinstance(render,dict),
            'ordered_edit_signature_sha256':digest(sig),'segments':sig,'planned_duration':plan.get('total_duration'),
            'requested_events':requested_events,'plan_events':rendered_events,'event_order_matches':requested_events==rendered_events if requested_events else None,
            'unit_coverage':coverage,'anchors':anchors,'editorial_metadata':roles,
            'metadata_boundary':'Narrative text/weights are not evidence of an applied shot, transition, or pacing decision.',
            'decoded_video_verified':False,'artistic_acceptance':'NOT_RUN'}


def compare(base,other):
    if base.get('status')!='PLAN_INSPECTED' or other.get('status')!='PLAN_INSPECTED':return {'status':'NOT_MEASURED'}
    if not base.get('source_sha256') or base.get('source_sha256')!=other.get('source_sha256'):
        return {'status':'NOT_COMPARABLE_SOURCE_IDENTITY'}
    b,o=base['segments'],other['segments']; prefix=0
    for x,y in zip(b,o):
        if x!=y:break
        prefix+=1
    return {'status':'COMPARED_PLANS','ordered_edit_identical':b==o,'equal_prefix_segments':prefix,
            'baseline_segments':len(b),'other_segments':len(o),'baseline_duration':base['planned_duration'],'other_duration':other['planned_duration'],
            'other_is_strict_plan_prefix':len(o)<len(b) and prefix==len(o),
            'metadata_changed':base['editorial_metadata']!=other['editorial_metadata'],
            'decoded_video_verified':False}


def main():
    p=argparse.ArgumentParser();p.add_argument('variants',nargs='+',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    variants=[audit_variant(r) for r in a.variants]
    result={'version':'editorial-execution-audit-v2','variants':variants,'comparisons':[compare(variants[0],x) for x in variants[1:]],'paid_calls':0}
    data=json.dumps(result,ensure_ascii=False,indent=2)
    if a.output:
        with a.output.open('x',encoding='utf-8') as f:f.write(data+'\n')
    else:print(data)

if __name__=='__main__':main()
