"""Bounded body-region evidence, separate from identity and face observations."""
from __future__ import annotations

import math
import numpy as np

VERSION = "visual-body-evidence-v1"
MAX_DETECTIONS = 36
MAX_GAP = 4.0
MAX_EDGE = 2.0
MAX_DECODED = 12


def box(value):
    try:
        x,y,w,h = (float(value[k]) for k in ('x','y','w','h'))
    except (TypeError, KeyError, ValueError):
        return None
    if not all(map(math.isfinite,(x,y,w,h))) or min(x,y)<0 or min(w,h)<=0 or x+w>1.00001 or y+h>1.00001:
        return None
    return dict(x=x,y=y,w=w,h=h)


def iou(a,b):
    overlap=max(0.,min(a['x']+a['w'],b['x']+b['w'])-max(a['x'],b['x']))*max(0.,min(a['y']+a['h'],b['y']+b['h'])-max(a['y'],b['y']))
    return overlap/max(1e-12,a['w']*a['h']+b['w']*b['h']-overlap)


def _roi(image,b):
    h,w=image.shape[:2]
    return image[max(0,round(b['y']*h)):min(h,round((b['y']+b['h'])*h)),max(0,round(b['x']*w)):min(w,round((b['x']+b['w'])*w))]


def detect_people(gray):
    """Independent built-in HOG person-class detector (CPU, no downloads)."""
    import cv2
    if gray.ndim!=2 or gray.dtype!=np.uint8 or min(gray.shape)<128:
        return []
    hog=cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects,weights=hog.detectMultiScale(gray,hitThreshold=0.5,winStride=(8,8),padding=(8,8),scale=1.08)
    h,w=gray.shape
    result=[]
    for (x,y,bw,bh),weight in sorted(zip(rects,weights),key=lambda p:-float(p[1])):
        left,top=max(0,int(x)),max(0,int(y))
        right,bottom=min(w,int(x+bw)),min(h,int(y+bh))
        b=box(dict(x=left/w,y=top/h,w=(right-left)/w,h=(bottom-top)/h))
        if b and not any(iou(b,p['box'])>.55 for p in result):
            result.append({'box':b,'score':float(weight)})
    return result[:12]


def _appearance(gray,b):
    # Interior torso, avoid the head and outer background as much as possible.
    roi=_roi(gray,dict(x=b['x']+.2*b['w'],y=b['y']+.28*b['h'],w=.6*b['w'],h=.36*b['h']))
    if roi.size<100 or float(roi.std())<4:
        return None
    hist=np.histogram(roi,bins=16,range=(0,256))[0].astype(float)
    return hist/max(1.,hist.sum())


def _face_body(face,body):
    # Face must be inside upper body, not another nearby face or a leg.
    fx,fy=face['x']+face['w']/2,face['y']+face['h']/2
    return (body['x']+.08*body['w']<=fx<=body['x']+.92*body['w'] and
            body['y']-.04*body['h']<=fy<=body['y']+.38*body['h'] and
            .10<=face['w']/body['w']<=.80 and .06<=face['h']/body['h']<=.36)


def _anchor(rows,face):
    matches=[r for r in rows if _face_body(face,r['box'])]
    return matches[0] if len(matches)==1 else None


def _next(previous,rows,seed):
    ranked=[]
    for r in rows:
        b,p=r['box'],previous['box']
        overlap=iou(b,p)
        dx=abs(b['x']+b['w']/2-p['x']-p['w']/2)
        dy=abs(b['y']+b['h']/2-p['y']-p['h']/2)
        if overlap<.32 or dx>.08 or dy>.10 or not .72<=b['h']/p['h']<=1.39 or not .72<=b['w']/p['w']<=1.39:
            continue
        appearance=float(np.minimum(r['appearance'],seed['appearance']).sum())
        continuity=float(np.minimum(r['appearance'],previous['appearance']).sum())
        if min(appearance,continuity)<.70:
            continue
        ranked.append((.6*overlap+.2*appearance+.2*continuity,r))
    ranked.sort(key=lambda pair:-pair[0])
    if not ranked or (len(ranked)>1 and ranked[0][0]-ranked[1][0]<.14):
        return None
    return ranked[0][1]


def _patch(gray,b):
    import cv2
    roi=_roi(gray,b)
    if min(roi.shape[:2],default=0)<12 or float(roi.std())<10:
        return None
    return cv2.resize(roi,(16,16),interpolation=cv2.INTER_AREA).astype(np.uint8).ravel().tolist()


def recover(frames, observations, sample_times, start, end, *, detect=detect_people, budget=None, cancel=None, face_observations=None):
    """Track detected bodies from already associated face anchors in one shot.

    Interior bridges require mutual endpoint agreement. Edge recovery is
    bounded and spatial only. Never infer a live person, identity or speaker.
    """
    report={'version':VERSION,'status':'NOT_RECOVERED','recovered_points':[], 'detector_calls':0,
            'identity_credit':'NONE','speaker_credit':'NONE','live_person_proof':'NOT_MEASURED','intervals':[]}
    times=sorted(set(float(t) for t in sample_times if start<=float(t)<=end))
    faces={float(p['time']):box(p.get('box')) for p in observations or [] if float(p['time']) in times}
    faces={t:b for t,b in faces.items() if b is not None}
    if not faces or not times:
        return report
    cache={}
    budget=budget if budget is not None else {'remaining':MAX_DETECTIONS}
    def rows(t):
        if t in cache: return cache[t]
        if t not in frames or budget['remaining']<=0: return []
        budget['remaining']-=1; report['detector_calls']+=1
        found=[]
        for item in detect(frames[t]):
            b=box(item.get('box'))
            hist=_appearance(frames[t],b) if b else None
            if hist is not None: found.append({'box':b,'appearance':hist})
        cache[t]=found
        return found
    anchors=sorted(faces)
    groups=[]
    for a,b in zip(anchors,anchors[1:]):
        if b-a<=MAX_GAP and any(a<t<b for t in times): groups.append((a,b,'bridge'))
    if anchors[0]>times[0]: groups.append((max(times[0],anchors[0]-MAX_EDGE),anchors[0],'backward_edge'))
    if anchors[-1]<times[-1]: groups.append((anchors[-1],min(times[-1],anchors[-1]+MAX_EDGE),'forward_edge'))
    for a,b,kind in groups:
        if cancel and cancel():
            report.update(status='CANCELLED',recovered_points=[]); return report
        seq=[t for t in times if a<=t<=b]
        if len(seq)<2 or any(y-x>.26 for x,y in zip(seq,seq[1:])): continue
        anchor_t=seq[-1] if kind=='backward_edge' else seq[0]
        seed=_anchor(rows(anchor_t),faces[anchor_t])
        interval={'start':seq[0],'end':seq[-1],'kind':kind,'status':'REJECTED'}
        report['intervals'].append(interval)
        if seed is None: interval['reason']='ambiguous_or_missing_body_anchor'; continue
        def walk(order,initial):
            out={order[0]:initial}; previous=initial
            for t in order[1:]:
                if cancel and cancel(): return {}
                r=_next(previous,rows(t),initial)
                if r is None: return {}
                # Any face detected inside the candidate but not on the bound
                # track is ambiguous. Do not silently switch to that person.
                if t not in faces and any(_face_body(f,r['box']) for f in (face_observations or {}).get(t,[]) if box(f)):
                    return {}
                out[t]=r; previous=r
            return out
        order=seq[::-1] if kind=='backward_edge' else seq
        path=walk(order,seed)
        if not path: interval['reason']='body_continuity_unproven'; continue
        # Check backward association even on edges, using last detected body.
        last=order[-1]
        end_anchor=_anchor(rows(last),faces[last]) if kind=='bridge' else path[last]
        if end_anchor is None or iou(end_anchor['box'],path[last]['box'])<.85:
            interval['reason']='endpoint_mismatch'; continue
        reverse=walk(order[::-1],end_anchor)
        if not reverse or any(iou(path[t]['box'],reverse[t]['box'])<.85 for t in order):
            interval['reason']='bidirectional_body_mismatch'; continue
        # Use the upper part of actual body detection, not a fabricated face.
        recovered=[]
        for t in seq:
            if t in faces: continue
            body=path[t]['box']
            region=box(dict(x=body['x']+.08*body['w'], y=body['y'], w=.84*body['w'],h=.45*body['h']))
            if region is None: continue
            patch=_patch(frames[t],region)
            recovered.append({'time':t,'box':region,'body_box':body,'confidence':0.,
                              'region_evidence':'body_detection_continuity','source_patch':patch})
        if not recovered: continue
        interval.update(status='RECOVERED',samples=len(recovered))
        report['recovered_points'].extend(recovered)
    if cancel and cancel(): report.update(status='CANCELLED',recovered_points=[])
    elif report['recovered_points']: report['status']='BODY_REGION_CONTINUITY_RECOVERED'
    return report


def attach_patch(point,frame):
    return {**point,'source_patch':_patch(frame,point['box']) if frame is not None else None}


def match_patch(rgb, expected, patch, *, mirror=False):
    """Sampled image similarity at expected position, not a semantic detector."""
    import cv2
    if patch is None or len(patch)!=256 or not box(expected): return {'status':'NOT_MEASURED'}
    template=np.array(patch,dtype=np.float32).reshape(16,16)
    if mirror: template=template[:,::-1]
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    def similarity(region):
        sample=_patch(gray,region)
        if sample is None: return -1.
        a=np.array(sample,dtype=np.float32).reshape(16,16); b=template
        a=a-a.mean(); b=b-b.mean()
        return float(np.sum(a*b)/max(1e-6,np.linalg.norm(a)*np.linalg.norm(b)))
    score=similarity(expected)
    controls=[]
    for dx,dy in ((-.85,0),(.85,0),(0,-.85),(0,.85)):
        region=box({**expected,'x':expected['x']+dx*expected['w'],'y':expected['y']+dy*expected['h']})
        if region and iou(region,expected)<.12: controls.append(similarity(region))
    control=max(controls,default=None)
    matched=score>=.72 and control is not None and score-control>=.12
    return {'status':'SAMPLED_REGION_MATCH' if matched else 'SAMPLED_NOT_CONFIRMED','correlation':round(score,4),
            'control_correlation':round(control,4) if control is not None else None,'identity_credit':'NONE'}


def verify_decoded(path,segments,crops,width,height,fps,frame_count,*,mirror,interpolate,project,read_frames,cancel=None):
    """Compare sampled source-region appearance against decoded applied crop."""
    work=[]
    for index,(segment,crop) in enumerate(zip(segments,crops)):
        region=crop.get('visual_subject_v1') or {}; points=region.get('recovered_points') or []
        if not points: continue
        region['decoded_region_verification']={'status':'NOT_MEASURED','reason':'no_eligible_sample','identity_credit':'NONE'}
        start,end=float(segment['timeline_in']),float(segment['timeline_out']); src=float(segment['source_in']); speed=float(segment.get('playback_speed') or 1.)
        if speed<=0: continue
        rows=[]
        for p in points:
            time=start+(float(p['time'])-src)/speed; n=round(time*fps)
            if not p.get('source_patch') or not (0<=n<frame_count and start+.30<=n/fps<=end-.30): continue
            center=interpolate(crop.get('rendered_trajectory') or [],src+(n/fps-start)*speed,(crop['center_x'],crop['center_y']))
            expected=project(p['box'],center,width,height,mirror=mirror)
            if expected: rows.append((index,n,expected,p['source_patch'],p['time']))
        if rows: work.append(rows)
    selected=[]
    for group in work:
        if len(selected)>=MAX_DECODED: break
        selected.append(group[len(group)//2])
    for group in work:
        if len(selected)>=MAX_DECODED: break
        if len(group)>2: selected.append(group[0])
    if not selected: return {'status':'NOT_MEASURED','checked_frames':0,'identity_credit':'NONE'}
    if cancel and cancel(): return {'status':'CANCELLED','checked_frames':0}
    frames=read_frames(path,[r[1] for r in selected]); by_segment={}
    for index,n,expected,patch,src_time in selected:
        if cancel and cancel(): return {'status':'CANCELLED','checked_frames':0}
        row=match_patch(frames[n],expected,patch,mirror=mirror)
        by_segment.setdefault(index,[]).append({**row,'frame_index':n,'source_time':src_time,'expected_box':expected})
    for index,rows in by_segment.items():
        crops[index]['visual_subject_v1']['decoded_region_verification']={'status':'SAMPLED_REGION_MATCH' if all(r['status']=='SAMPLED_REGION_MATCH' for r in rows) else 'SAMPLED_NOT_CONFIRMED','samples':rows,'identity_credit':'NONE'}
    return {'status':'MEASURED','checked_frames':len(selected),'checked_segments':len(by_segment),'eligible_segments':len(work),'identity_credit':'NONE','scope':'sampled_source_region_appearance_not_identity'}
