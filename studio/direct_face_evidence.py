"""Independent sampled source-face geometry for direct EDL.

YuNet boxes measure faces, not speaker identity or artistic intent. No face
or an ambiguous group is not tracking success. Reviewers choose targets
from measured detections; object-only exceptions remain editorial evidence.
"""
from __future__ import annotations

from . import direct_reframe as framing

VERSION = "direct-source-face-evidence-v1"
STEP = 6
MAX_SAMPLES = 600


def select_expression(frames, frame_count):
    """Keep the exact dense sample set without a giant FFmpeg expression.

    The regular six-frame cadence is represented by ``mod``; only preview
    extras are emitted as explicit terms.  This avoids Windows/FFmpeg filter
    parser and allocation failures on long shots while retaining every sample.
    """
    regular = set(range(0, frame_count, STEP))
    selected = set(frames)
    if any(type(frame) is not int or frame < 0 or frame >= frame_count for frame in selected):
        raise ValueError("invalid_face_sample_frame")
    extras = sorted(selected - regular)
    terms = [f"not(mod(n,{STEP}))"]
    terms.extend(f"eq(n,{frame})" for frame in extras)
    return "+".join(terms)


def sample_frames(clip,preview):
    frames=[set(range(0,s["end_frame"]-s["start_frame"],STEP))|
            {s["end_frame"]-s["start_frame"]-1} for s in clip["shots"]]
    for page in preview["pages"]:
        for row in page["samples"]:
            i=row["shot"]
            frames[i].add(row["source_frame"]-clip["shots"][i]["start_frame"])
    framing.require(sum(map(len,frames))<=MAX_SAMPLES,"face_evidence_sample_budget")
    return [sorted(f) for f in frames]


def iou(a,b):
    l=max(a["x"],b["x"]);t=max(a["y"],b["y"])
    r=min(a["x"]+a["w"],b["x"]+b["w"])
    d=min(a["y"]+a["h"],b["y"]+b["h"])
    area=max(0.,r-l)*max(0.,d-t)
    union=a["w"]*a["h"]+b["w"]*b["h"]-area
    return area/union if union>0 else 0.


def center_candidate(shot,boxes,width,height):
    """Propose a static centre from the measured union, never from the old crop."""
    if not boxes:
        return None
    l=min(b["x"] for b in boxes);r=max(b["x"]+b["w"] for b in boxes)
    t=min(b["y"] for b in boxes);d=max(b["y"]+b["h"] for b in boxes)
    candidate={k:v for k,v in shot.items() if k!="crop_keyframes"}
    candidate.update(center_x=(l+r)/2,center_y=(t+d)/2)
    rect=framing.visible_rect(candidate,0,width,height)
    if not all(framing.check_box(box,rect) for box in boxes):
        return None
    return {"center_x":candidate["center_x"],"center_y":candidate["center_y"],
            "status":"SAMPLED_GEOMETRY_CANDIDATE","identity_tracking":"NOT_PROVEN"}


def shot_candidates(clip,rows,width,height):
    results=[]
    for i,shot in enumerate(clip["shots"]):
        samples=[row for row in rows if row["shot"]==i]
        single=bool(samples) and all(len(row["faces"])==1 for row in samples)
        candidate=center_candidate(shot,[r["faces"][0]["box"] for r in samples],
                                   width,height) if single else None
        results.append({"shot":i,"sample_count":len(samples),
                        "all_samples_single_face":single,"static_candidate":candidate,
                        "status":"CANDIDATE_REVIEW_REQUIRED" if candidate else
                        "NO_STATIC_CANDIDATE_OR_AMBIGUOUS"})
    return results


TRAJECTORY_VERSION = "measured-face-trajectory-v1"
# Conservative editorial movement budget, in portrait viewport widths/heights
# per second, not a measured identity or continuous-motion guarantee.
MAX_VIEWPORTS_PER_SECOND = .85


def trajectory_candidate(shot, samples, width, height, selections=None):
    """Fit bounded, shot-local centers to measured face containment intervals.

    No inferred identity association. Multi-face samples require explicit
    selection for every sample of that shot. Never rewrite the EDL here.
    """
    def blocked(reason):
        return {"status":"BLOCKED","reason":reason,"identity_tracking":"NOT_PROVEN"}
    samples=sorted(samples,key=lambda r:r["source_frame"])
    frames=[r["source_frame"]-shot["start_frame"] for r in samples]
    n=shot["end_frame"]-shot["start_frame"]
    if not frames or frames[0]!=0 or frames[-1]!=n-1 or any(
            b<=a or b-a>STEP for a,b in zip(frames,frames[1:])):
        return blocked("incomplete_sample_coverage")
    if any(not row["faces"] for row in samples):
        return blocked("missing_face_detection")
    if selections is None and any(len(row["faces"])!=1 for row in samples):
        return blocked("ambiguous_faces_require_selection")
    if selections is not None and set(selections)!={r["source_frame"] for r in samples}:
        return blocked("selection_coverage")
    boxes=[]
    for row in samples:
        if selections is None:
            selected=row["faces"]
        else:
            ids=selections[row["source_frame"]]
            by_id={f["id"]:f for f in row["faces"]}
            if (not isinstance(ids,list) or not ids or any(type(i) is not int or i not in by_id for i in ids)
                    or len(ids)!=len(set(ids))):
                return blocked("invalid_face_selection")
            selected=[by_id[i] for i in ids]
        boxes.append([f["box"] for f in selected])
    base={k:v for k,v in shot.items() if k!="crop_keyframes"}
    l,t,r,b=framing.visible_rect(base,0,width,height)
    spans=(r-l,b-t)
    bounds=[]
    for group in boxes:
        rects=[]
        for axis,span in zip(("x","y"),spans):
            size="w" if axis=="x" else "h"
            margin=span*.025
            low=max(span/2,max(box[axis]+box[size]+min(margin,max(0.,1-box[axis]-box[size]))-span/2 for box in group))
            high=min(1-span/2,min(box[axis]-min(margin,box[axis])+span/2 for box in group))
            if low>high+1e-9:
                return blocked("selected_faces_cannot_fit")
            rects.append((low,max(low,high)))
        bounds.append(rects)
    # First try a static center that fits the union. Otherwise constrain each
    # axis by forward reachable intervals and choose a feasible backward path.
    static=center_candidate(base,[box for group in boxes for box in group],width,height)
    if static:
        candidate={**base,"center_x":static["center_x"],"center_y":static["center_y"]}
        if all(framing.check_box(box,framing.visible_rect(candidate,frame,width,height))
               for frame,group in zip(frames,boxes) for box in group):
            return {"status":"STATIC_CANDIDATE_REVIEW_REQUIRED",
                    "center_x":candidate["center_x"],"center_y":candidate["center_y"],
                    "crop_keyframes":None,"sample_count":len(samples),
                    "identity_tracking":"NOT_PROVEN","continuous_motion_acceptance":"NOT_RUN"}
    axes=[]
    for axis,span in enumerate(spans):
        reachable=[bounds[0][axis]]
        for i in range(1,len(frames)):
            delta=MAX_VIEWPORTS_PER_SECOND*span*(frames[i]-frames[i-1])/30
            lo,hi=bounds[i][axis]
            prev=reachable[-1]
            lo=max(lo,prev[0]-delta);hi=min(hi,prev[1]+delta)
            if lo>hi+1e-9:
                return blocked("motion_budget_exceeded")
            reachable.append((lo,max(lo,hi)))
        path=[0.]*len(frames)
        path[-1]=sum(reachable[-1])/2
        for i in range(len(frames)-2,-1,-1):
            delta=MAX_VIEWPORTS_PER_SECOND*span*(frames[i+1]-frames[i])/30
            lo,hi=reachable[i]
            lo=max(lo,path[i+1]-delta);hi=min(hi,path[i+1]+delta)
            if lo>hi+1e-9:
                return blocked("motion_budget_exceeded")
            path[i]=min(max(path[i+1],lo),max(lo,hi))
        axes.append(path)
    points=[{"frame":f,"center_x":axes[0][i],"center_y":axes[1][i]} for i,f in enumerate(frames)]
    # Remove redundant keys only when the replacement straight segment remains
    # in the feasible corridor at EVERY measured intermediate sample.
    retained=list(range(len(frames)))
    j=1
    while j<len(retained)-1:
        a,c=retained[j-1],retained[j+1]
        safe=True
        for i in range(a+1,c):
            frac=(frames[i]-frames[a])/(frames[c]-frames[a])
            for axis in (0,1):
                value=axes[axis][a]+frac*(axes[axis][c]-axes[axis][a])
                lo,hi=bounds[i][axis]
                if not lo-1e-9<=value<=hi+1e-9:
                    safe=False
                    break
            if not safe:
                break
        if safe:
            retained.pop(j)
            j=max(1,j-1)
        else:
            j+=1
    if not 2<=len(retained)<=framing.MAX_KEYS:
        return blocked("keyframe_budget_exceeded")
    keys=[points[i] for i in retained]
    candidate={**base,"center_x":keys[0]["center_x"],"center_y":keys[0]["center_y"],
               "crop_keyframes":keys}
    for frame,group in zip(frames,boxes):
        rect=framing.visible_rect(candidate,frame,width,height)
        if not all(framing.check_box(box,rect) for box in group):
            return blocked("interpolated_containment_failed")
    return {"status":"TRAJECTORY_CANDIDATE_REVIEW_REQUIRED","center_x":candidate["center_x"],
            "center_y":candidate["center_y"],"crop_keyframes":keys,"sample_count":len(samples),
            "identity_tracking":"NOT_PROVEN","continuous_motion_acceptance":"NOT_RUN"}


def measure(shot,frame,width,height,boxes):
    rect=framing.visible_rect(shot,frame,width,height)
    faces=[]
    for i,box in enumerate(boxes):
        safe=framing.check_box(box,rect)
        faces.append({"id":i,"box":box,"contained":safe,
                      "center_candidate":center_candidate(shot,[box],width,height)})
    return {"crop_rect_normalized":list(rect),"faces":faces,
            "risk":("NO_FACE_DETECTED" if not faces else
                    "MULTIPLE_FACES" if len(faces)>1 else
                    "SOLE_FACE_CLIPPED" if not faces[0]["contained"] else "SOLE_FACE_CONTAINED")}


def key(row):
    return row["shot"],row["source_frame"]


def validate(manifest,clip,preview,review,evidence,evidence_sha):
    framing.require(evidence.get("version")==VERSION and
                    evidence.get("preview_key")==preview["key"] and
                    evidence.get("source_sha256")==manifest["source_sha256"] and
                    review.get("face_evidence_sha256")==evidence_sha,
                    "face_evidence_binding")
    rows=evidence["samples"]; by_key={key(row):row for row in rows}
    expected={(i,s["start_frame"]+f) for i,(s,frames) in
              enumerate(zip(clip["shots"],sample_frames(clip,preview))) for f in frames}
    framing.require(len(rows)==len(by_key) and set(by_key)==expected,
                    "face_evidence_dense_coverage")
    regular={key(row):row for row in review["samples"]}
    # Every preview sample and every additional ambiguous/clipped/missing
    # sample needs an explicit target decision, not a crop-centered box.
    required=set(regular)|{key(row) for row in rows if row["risk"]!="SOLE_FACE_CONTAINED"}
    extra=review.get("dense_face_reviews",[])
    framing.require(isinstance(extra,list),"dense_face_review_format")
    decisions=dict(regular)
    for row in extra:
        k=key(row)
        framing.require(k not in decisions and k in required,"dense_face_review_binding")
        decisions[k]=row
    framing.require(set(decisions)==required,"dense_face_review_required")
    measured=0;objects=0
    for k,row in decisions.items():
        evidence_row=by_key[k]
        faces={f["id"]:f for f in evidence_row["faces"]}
        targets=row.get("targets")
        framing.require(isinstance(targets,list) and 1<=len(targets)<=4,
                        "face_evidence_targets_required")
        shot=clip["shots"][k[0]]
        rect=framing.visible_rect(shot,k[1]-shot["start_frame"],manifest["width"],manifest["height"])
        framing.require(row.get("composition")=="CLEAR" and isinstance(row.get("evidence"),str)
                        and bool(row["evidence"].strip()),"face_evidence_review_unresolved")
        chosen=set()
        for target in targets:
            kind=target.get("kind")
            framing.require(kind in ("face","object"),"face_evidence_target_kind_required")
            if kind=="face":
                fid=target.get("face_id")
                framing.require(type(fid) is int and fid in faces and fid not in chosen,
                                "independent_face_id_required")
                measured_box=faces[fid]["box"]
                # Existing manual review must agree with the independent
                # geometry, rather than describing just an eye or mouth.
                if k in regular:
                    framing.require(iou(target["box"],measured_box)>=.5,
                                    "face_annotation_detector_mismatch")
                framing.require(framing.check_box(measured_box,rect),
                                f"independent_face_clipped:shot={k[0]}:source_frame={k[1]}")
                chosen.add(fid);measured+=1
            else:
                framing.require(isinstance(target.get("object_reason"),str) and
                                bool(target["object_reason"].strip()) and
                                framing.check_box(target.get("box"),rect),
                                "nonface_target_review_required")
                objects+=1
        if not chosen:
            framing.require(isinstance(row.get("nonface_reason"),str) and
                            bool(row["nonface_reason"].strip()),"nonface_exception_requires_reason")
    return {"status":"DETECTOR_BOUND_SAMPLED_REVIEW","version":VERSION,
            "evidence_sha256":evidence_sha,"dense_sample_count":len(rows),
            "explicit_sample_decisions":len(decisions),"selected_face_boxes":measured,
            "object_only_or_mixed_targets":objects,"identity_tracking":"NOT_PROVEN",
            "continuous_motion_acceptance":"NOT_RUN","artistic_acceptance":"NOT_RUN"}
