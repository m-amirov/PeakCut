"""Bounded pre-EDL editorial workshop, not a production admission path."""
from __future__ import annotations

import math
from . import codex_production as c, direct_reframe, direct_finishing

VERSION = "codex-editor-preview-v1"
MAX_SHOTS = 12
MAX_SHOT_FRAMES = 360
MAX_TOTAL_FRAMES = 1800
MAX_SAMPLES = 320
SHOT_FIELDS = {"id", "start_frame", "end_frame", "intent", "view", "center_x",
               "center_y", "crop_keyframes", "punch_zoom", "punch_zoom_reason",
               "visual_finish"}


def sample_frames(n, step):
    return sorted(set(range(0,n,step)) | {n-1})


def validate_plan(manifest, plan, step=15):
    c.require(isinstance(plan,dict) and plan.get("version")==VERSION,"editor_preview_version")
    c.require(plan.get("source_sha256")==manifest["source_sha256"] and
              type(plan.get("audio_ordinal")) is int and
              plan["audio_ordinal"]==manifest["audio_ordinal"],"editor_preview_source_binding")
    c.require(type(step) is int and step in (3,6,15,30),"editor_preview_step")
    shots=plan.get("shots")
    c.require(isinstance(shots,list) and 1<=len(shots)<=MAX_SHOTS,"editor_preview_shot_count")
    limit=math.floor(manifest["duration"]*30+1e-6)
    seen=set();total=0;count=0
    for shot in shots:
        c.require(isinstance(shot,dict) and not set(shot)-SHOT_FIELDS,"editor_preview_shot_fields")
        sid=shot.get("id")
        c.require(isinstance(sid,str) and c.ID.fullmatch(sid) and sid not in seen,"editor_preview_shot_id")
        seen.add(sid)
        a,b=shot.get("start_frame"),shot.get("end_frame")
        c.require(type(a) is int and type(b) is int and 0<=a<b<=limit and
                  6<=b-a<=MAX_SHOT_FRAMES,"editor_preview_interval")
        c.require(c.text(shot.get("intent")),"editor_preview_intent")
        view=shot.get("view")
        c.require(view in ("source","compare"),"editor_preview_view")
        if view=="source":
            c.require(not set(shot)&{"center_x","center_y","crop_keyframes","punch_zoom",
                                     "punch_zoom_reason","visual_finish"},"editor_preview_source_view_fields")
        else:
            c.require(all(c.number(shot.get(k)) and 0<=shot[k]<=1 for k in ("center_x","center_y")),
                      "editor_preview_crop_center")
            direct_reframe.keyframes(shot)
            direct_reframe.zoom_factor(shot)
            direct_finishing.settings(shot)
        total+=b-a;count+=len(sample_frames(b-a,step))
    c.require(total<=MAX_TOTAL_FRAMES and count<=MAX_SAMPLES,"editor_preview_budget")
    return {"version":VERSION,"status":"DRAFT_PREVIEW_ONLY","shot_count":len(shots),
            "total_frames":total,"sample_count":count,"production_admission":"NOT_RUN",
            "artistic_acceptance":"NOT_RUN","listening_acceptance":"NOT_RUN"}
