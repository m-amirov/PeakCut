"""Anonymous shot-local association from explicitly chosen film-face anchors.

No named identification, cross-shot recognition, automatic speaker selection,
or inferred boxes. Thresholds are conservative provisional engineering values.
All output is a proposal, never a framing approval.
"""
from __future__ import annotations

import math

from . import direct_face_evidence as face

VERSION = "direct-subject-association-v1"
MIN_COSINE = .50
MIN_MARGIN = .10
MAX_CENTER_SPEED = 1.0  # normalized source-axis units per second
MIN_CENTER_TOLERANCE = .04
MAX_ANCHORS = 3


def cosine(a,b):
    if (not isinstance(a,(list,tuple)) or not isinstance(b,(list,tuple))
            or not a or len(a)!=len(b) or any(
                type(x) not in (int,float) or not math.isfinite(x) for x in (*a,*b))):
        raise ValueError("invalid_association_feature")
    na=math.sqrt(sum(x*x for x in a));nb=math.sqrt(sum(x*x for x in b))
    if na<=1e-8 or nb<=1e-8:
        raise ValueError("invalid_association_feature")
    return max(-1.,min(1.,sum(x*y for x,y in zip(a,b))/(na*nb)))


def associate(samples,features,anchors):
    """features: source_frame -> measured face id -> embedding (in memory).

    Only a full shot proposal is exported to the trajectory solver. An anchor
    is a reviewer-selected anonymous face in an exact source sample.
    """
    def blocked(reason,decisions=()):
        return {"status":"BLOCKED","reason":reason,"decisions":list(decisions),
                "identity_tracking":"NOT_PROVEN"}
    if not samples or not 1<=len(anchors)<=MAX_ANCHORS:
        return blocked("association_anchor_count")
    samples=sorted(samples,key=lambda row:row["source_frame"])
    frames=[row["source_frame"] for row in samples]
    if any(b<=a or b-a>face.STEP for a,b in zip(frames,frames[1:])):
        return blocked("association_sample_gap")
    by_frame={r["source_frame"]:r for r in samples}
    known={}
    for anchor in anchors:
        frame,fid=anchor["source_frame"],anchor["face_id"]
        if (type(frame) is not int or type(fid) is not int or frame not in by_frame or
                frame in known or fid not in {f["id"] for f in by_frame[frame]["faces"]}):
            return blocked("association_anchor_binding")
        known[frame]=fid
    try:
        templates=[features[frame][fid] for frame,fid in known.items()]
        for i,a in enumerate(templates):
            cosine(a,a)
            for b in templates[i+1:]:
                if cosine(a,b)<MIN_COSINE:
                    return blocked("association_anchor_disagreement")
    except (ValueError,KeyError):
        return blocked("association_anchor_feature_unavailable")
    decisions=[];previous=None
    for row in samples:
        frame=row["source_frame"];boxes={f["id"]:f["box"] for f in row["faces"]}
        if not boxes:
            return blocked("association_missing_detection",decisions)
        try:
            # Missing embeddings for competing detections are ambiguous, not
            # evidence in favor of the only available feature.
            scored=sorted(((min(cosine(features[frame][fid],a) for a in templates),fid)
                           for fid in boxes),key=lambda p:(-p[0],p[1]))
        except (ValueError,KeyError):
            return blocked("association_feature_unavailable",decisions)
        score,fid=scored[0];margin=score-scored[1][0] if len(scored)>1 else None
        if score<MIN_COSINE or (margin is not None and margin<MIN_MARGIN):
            return blocked("association_ambiguous_or_low_similarity",decisions)
        if frame in known and known[frame]!=fid:
            return blocked("association_anchor_disagreement",decisions)
        box=boxes[fid]
        if previous is not None:
            prev_frame,prev_box=previous
            distance=max(abs(box[a]+box[s]/2-prev_box[a]-prev_box[s]/2)
                         for a,s in (("x","w"),("y","h")))
            allowance=MIN_CENTER_TOLERANCE+MAX_CENTER_SPEED*(frame-prev_frame)/30
            if distance>allowance:
                return blocked("association_discontinuous_target",decisions)
        previous=frame,box
        decisions.append({"source_frame":frame,"face_id":fid,
                          "cosine_min_to_anchors":round(score,6),
                          "margin":round(margin,6) if margin is not None else None})
    return {"status":"ASSOCIATION_PROPOSAL_REVIEW_REQUIRED",
            "decisions":decisions,"identity_tracking":"NOT_PROVEN",
            "continuous_motion_acceptance":"NOT_RUN"}


def feature_extractor(yunet_path,sface_path):
    """Repeat strict YuNet on exact saved uncropped source pixels and match
    its boxes to the existing evidence; extract SFace using actual landmarks.
    No fallback to a guessed rectangle and no persisted embeddings.
    """
    import cv2
    import numpy as np
    detector=cv2.FaceDetectorYN.create(str(yunet_path),"",(320,320),.55,.3,5000)
    recognizer=cv2.FaceRecognizerSF.create(str(sface_path),"")
    def extract(path, measured):
        image=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("association_source_image_unreadable")
        h,w=image.shape[:2]
        detector.setInputSize((w,h))
        _,detections=detector.detect(image)
        raw=[]
        for detection in detections if detections is not None else []:
            x,y,bw,bh=map(float,detection[:4])
            l,t=max(0.,x/w),max(0.,y/h)
            r,b=min(1.,(x+bw)/w),min(1.,(y+bh)/h)
            if r>l and b>t:
                raw.append(({"x":l,"y":t,"w":r-l,"h":b-t},detection))
        if len(raw)!=len(measured):
            return {}
        result={};used=set()
        for item in measured:
            matches=[i for i,(box,_) in enumerate(raw) if face.iou(box,item["box"])>=.85]
            if len(matches)!=1 or matches[0] in used:
                return {}
            index=matches[0];used.add(index)
            aligned=recognizer.alignCrop(image,np.asarray(raw[index][1],dtype=np.float32))
            vector=recognizer.feature(aligned).reshape(-1).astype(float).tolist()
            cosine(vector,vector)
            result[item["id"]]=vector
        return result
    return extract
