"""Shot-local crop control and source-bound sampled composition checks.

Target annotations are reviewer evidence, not automatic detection or identity
proof. A geometrically valid sampled track is not full-motion acceptance.
"""
from __future__ import annotations

import math

VERSION = "direct-reframe-v1"
MAX_KEYS = 12


def number(v):
    return type(v) in (float,int) and math.isfinite(v)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def keyframes(shot):
    n = shot["end_frame"]-shot["start_frame"]
    keys = shot.get("crop_keyframes")
    if keys is None:
        return [{"frame":0,"center_x":shot["center_x"],"center_y":shot["center_y"]}]
    require(isinstance(keys,list) and 2<=len(keys)<=MAX_KEYS,"crop_keyframe_count")
    prev=-1
    for k in keys:
        require(isinstance(k,dict) and type(k.get("frame")) is int and
                prev<k["frame"]<n and all(number(k.get(a)) and 0<=k[a]<=1
                                          for a in ("center_x","center_y")),
                "invalid_crop_keyframe")
        prev=k["frame"]
    require(keys[0]["frame"]==0 and keys[-1]["frame"]==n-1,"crop_keyframe_endpoints")
    require(all(keys[0][a]==shot[a] for a in ("center_x","center_y")),
            "crop_initial_center_mismatch")
    return keys


def center_at(shot, frame):
    keys=keyframes(shot)
    for left,right in zip(keys,keys[1:]):
        if frame<=right["frame"]:
            f=max(0.,(frame-left["frame"])/(right["frame"]-left["frame"]))
            return tuple(left[a]+f*(right[a]-left[a]) for a in ("center_x","center_y"))
    return keys[-1]["center_x"],keys[-1]["center_y"]


def axis_expression(keys, axis):
    if len(keys)==1:
        return f"{keys[0][axis]:.8f}"
    # t retains original CFR timestamps even when preview uses select before
    # crop. n would count selected preview images, not source frames.
    frame="floor(t*30+0.5)"
    terms=[]
    for a,b in zip(keys,keys[1:]):
        l,r=a["frame"],b["frame"]
        v,w=a[axis],b[axis]
        terms.append(f"if(gte({frame},{l})*lt({frame},{r}),"
                     f"({v:.8f}+({w-v:.8f})*({frame}-{l})/{r-l}),0)")
    terms.append(f"if(gte({frame},{keys[-1]['frame']}),{keys[-1][axis]:.8f},0)")
    return "("+"+".join(terms)+")"


def crop_filter(shot):
    keys=keyframes(shot)
    x,y=(axis_expression(keys,k) for k in ("center_x","center_y"))
    return (f"crop=1080:1920:x='clip(in_w*{x}-out_w/2,0,in_w-out_w)'"
            f":y='clip(in_h*{y}-out_h/2,0,in_h-out_h)'")


def zoom_factor(shot):
    value=shot.get("punch_zoom",1.0)
    require(number(value) and 1.0<=value<=1.08,"punch_zoom_range")
    if value>1:
        reason=shot.get("punch_zoom_reason")
        require(isinstance(reason,str) and bool(reason.strip()),"punch_zoom_reason_required")
    return float(value)


def scale_geometry(shot):
    # Keep both target dimensions even and scale the original before crop.
    z=zoom_factor(shot)
    return math.ceil(1080*z/2)*2,math.ceil(1920*z/2)*2


def visible_rect(shot, frame, width, height):
    require(number(width) and number(height) and width>0 and height>0,"source_geometry_required")
    sw,sh=scale_geometry(shot)
    scale=max(sw/width,sh/height)
    # Conservative rounding: allow at most two extra source-scale pixels
    # per axis from FFmpeg force_divisible_by=2.
    w,h=min(1.,1080/(width*scale+2)),min(1.,1920/(height*scale+2))
    if zoom_factor(shot)==1.0:
        w,h=min(1.,1080*height/(1920*width)),min(1.,1920*width/(1080*height))
    cx,cy=center_at(shot,frame)
    x=max(0.,min(1.-w,cx-w/2));y=max(0.,min(1.-h,cy-h/2))
    return x,y,x+w,y+h


def check_box(box, rect):
    require(isinstance(box,dict) and all(number(box.get(k)) for k in ("x","y","w","h")),
            "target_box_invalid")
    x,y,w,h=(box[k] for k in ("x","y","w","h"))
    require(x>=0 and y>=0 and w>0 and h>0 and x+w<=1.000001 and y+h<=1.000001,
            "target_box_outside_source")
    l,t,r,b=rect
    # Small reserve for output edge, scaling and 4:2:0 crop rounding. A
    # source-border target cannot gain pixels that the source never contained.
    mx=(r-l)*.025;my=(b-t)*.025
    return (x>=l+min(mx,x)-1e-8 and x+w<=r-min(mx,max(0.,1-x-w))+1e-8 and
            y>=t+min(my,y)-1e-8 and y+h<=b-min(my,max(0.,1-y-h))+1e-8)


def validate_review(manifest,clip,preview,review,preview_sha):
    require(isinstance(review,dict) and review.get("version")==VERSION and
            review.get("preview_key")==preview["key"] and
            review.get("preview_sha256")==preview_sha,"framing_review_binding")
    require(review.get("all_pages_reviewed") is True and
            review.get("reviewer_mode") in ("self_review","independent_agent","human"),
            "framing_review_attestation_required")
    samples={}
    for page in preview["pages"]:
        for row in page["samples"]:
            key=(row["shot"],row["source_frame"])
            require(key not in samples,"duplicate_preview_sample")
            samples[key]=row
    require(bool(samples),"framing_review_no_samples")
    rows=review.get("samples")
    require(isinstance(rows,list) and len(rows)==len(samples),"framing_review_sample_coverage")
    seen=set();count=0
    for row in rows:
        require(isinstance(row,dict) and type(row.get("shot")) is int and
                type(row.get("source_frame")) is int,"framing_review_sample_invalid")
        k=(row["shot"],row["source_frame"])
        require(k in samples and k not in seen,"framing_review_sample_binding")
        seen.add(k)
        shot=clip["shots"][k[0]]
        frame=k[1]-shot["start_frame"]
        require(0<=frame<shot["end_frame"]-shot["start_frame"],"framing_review_frame_outside_shot")
        require(row.get("composition")=="CLEAR" and isinstance(row.get("evidence"),str)
                and bool(row["evidence"].strip()),"framing_review_unresolved_composition")
        targets=row.get("targets")
        require(isinstance(targets,list) and 1<=len(targets)<=4,"framing_review_targets_required")
        rect=visible_rect(shot,frame,manifest["width"],manifest["height"])
        for target in targets:
            require(isinstance(target,dict) and isinstance(target.get("subject"),str) and
                    bool(target["subject"].strip()),"framing_review_subject_required")
            require(check_box(target.get("box"),rect),
                    f"framing_target_clipped:shot={k[0]}:source_frame={k[1]}:{target['subject']}")
            count+=1
    return {"version":VERSION,"status":"SAMPLED_TARGETS_CONTAINED",
            "sample_count":len(seen),"target_count":count,"preview_sha256":preview_sha,
            "reviewer_mode":review["reviewer_mode"],"identity_tracking":"NOT_PROVEN",
            "continuous_motion_acceptance":"NOT_RUN","artistic_acceptance":"NOT_RUN"}
