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
