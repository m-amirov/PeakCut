"""Codex Native Production V1: pure, source-bound editing and review contracts.

No planner, provider, filesystem mutation or model loading in this module.
A valid EDL is mechanically admissible, not evidence of editorial quality.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

VERSION = "codex-native-production-v1"
FPS = 30
MAX_CLIPS = 6
MAX_SHOTS = 24
MAX_REPAIRS = 2
BEATS = ("hook", "setup", "escalation", "payoff")
DIMENSIONS = ("visual", "editorial", "caption", "listening")
DEFECT_KINDS = ("framing", "caption", "audio", "edit_boundary", "story")
ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}\Z")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def integer(value):
    return type(value) is int


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def overlaps(a, b):
    return max(a[0], b[0]) < min(a[1], b[1])


def validate_edl(manifest, edl, words, *, expected_count=None):
    """Admit chronological, disjoint source intervals on an exact 30 fps clock.

    Source frames are normalized 30 fps time units, NOT original encoded
    frame numbers. No source retiming, synthetic frames or invented words.
    """
    require(isinstance(edl, dict) and edl.get("version") == VERSION, "edl_version")
    require(edl.get("source_sha256") == manifest.get("source_sha256") and
            edl.get("manifest_digest") == digest(manifest), "edl_source_binding")
    require(edl.get("speech_digest") == digest(words), "edl_speech_binding")
    require(edl.get("audio_ordinal") == manifest.get("audio_ordinal"), "edl_audio_binding")
    clips = edl.get("clips")
    require(isinstance(clips, list) and 1 <= len(clips) <= MAX_CLIPS, "clip_count")
    if expected_count is not None:
        require(len(clips) == expected_count, "requested_clip_count")
    limit = math.floor(manifest["duration"] * FPS + 1e-6)
    require(isinstance(words, list), "speech_words")
    by_id = {}
    for w in words:
        require(isinstance(w, dict) and text(w.get("word_id")) and text(w.get("w"))
                and number(w.get("s")) and number(w.get("e"))
                and 0 <= w["s"] < w["e"] <= manifest["duration"] + .05, "invalid_source_word")
        require(w["word_id"] not in by_id, "duplicate_source_word_id")
        by_id[w["word_id"]] = w
    seen_ids, all_intervals, reports = set(), [], []
    used_word_ids = set()
    for clip in clips:
        require(isinstance(clip, dict), "clip_object")
        cid = clip.get("id")
        require(isinstance(cid, str) and ID.fullmatch(cid) and cid not in seen_ids, "clip_id")
        seen_ids.add(cid)
        for key in ("title", "story", "duration_reason"):
            require(text(clip.get(key)), "missing_" + key)
        shots = clip.get("shots")
        require(isinstance(shots, list) and 1 <= len(shots) <= MAX_SHOTS, "shot_count")
        intervals, timeline, shot_reports = [], 0, []
        for shot in shots:
            require(isinstance(shot, dict), "shot_object")
            a, b = shot.get("start_frame"), shot.get("end_frame")
            require(integer(a) and integer(b) and 0 <= a < b <= limit and b-a >= 6,
                    "invalid_source_interval")
            require(not intervals or a >= intervals[-1][1], "reordered_or_repeated_source")
            require(text(shot.get("intent")) and text(shot.get("framing_evidence")),
                    "shot_editorial_evidence_missing")
            cx, cy = shot.get("center_x"), shot.get("center_y")
            require(number(cx) and number(cy) and 0 <= cx <= 1 and 0 <= cy <= 1, "invalid_crop_center")
            # Keep all motion shot-local. A trajectory is optional and must
            # use the same normalized source clock as the native renderer.
            from . import direct_reframe
            direct_reframe.keyframes(shot)
            direct_reframe.zoom_factor(shot)
            from . import direct_finishing
            direct_finishing.settings(shot)
            require(shot.get("mode", "crop") == "crop", "fullscreen_crop_only")
            require(shot.get("speed", 1) == 1, "no_retiming")
            require(not any(overlaps((a, b), old) for old in all_intervals), "cross_clip_source_overlap")
            intervals.append((a, b))
            shot_reports.append({"start_frame": a, "end_frame": b, "timeline_in_frame": timeline,
                                 "timeline_out_frame": timeline+b-a, "center_x": cx, "center_y": cy})
            timeline += b-a
        require(30*FPS <= timeline <= 60*FPS, "adaptive_duration_out_of_range")
        # Adjacent camera cuts must not be mistaken for removed dialogue.
        merged = []
        for a,b in intervals:
            if merged and a == merged[-1][1]:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a,b))
        retained = set()
        for wid,w in by_id.items():
            for a,b in merged:
                left,right = a/FPS,b/FPS
                if max(left,w["s"]) < min(right,w["e"]):
                    require(w["s"] >= left-.035 and w["e"] <= right+.035, "cut_splits_source_word:"+wid)
                    require(wid not in retained and wid not in used_word_ids,
                            "repeated_retained_word:"+wid)
                    retained.add(wid)
        used_word_ids.update(retained)
        beats = clip.get("beats")
        require(isinstance(beats, dict), "story_beats_missing")
        prev = -1
        for role in BEATS:
            beat = beats.get(role)
            require(isinstance(beat, dict) and text(beat.get("reason")), "missing_beat:"+role)
            f = beat.get("source_frame")
            require(integer(f) and any(a <= f < b for a,b in intervals) and f >= prev,
                    "unbound_or_reordered_beat:"+role)
            prev = f
            ids = beat.get("word_ids", [])
            require(isinstance(ids, list) and all(isinstance(wid,str) and wid in retained for wid in ids),
                    "unbound_beat_words:"+role)
            if ids:
                require(any(by_id[wid]["s"]-.2 <= f/FPS <= by_id[wid]["e"]+.2 for wid in ids),
                        "beat_word_time_mismatch:"+role)
            else:
                require(text(beat.get("visual_evidence")), "beat_needs_visual_evidence:"+role)
        require(clip.get("story_type") in ("dialogue", "visual"), "story_type")
        if clip["story_type"] == "dialogue":
            require(bool(retained), "dialogue_without_words")
        corrections = clip.get("caption_corrections", [])
        require(isinstance(corrections, list), "caption_corrections")
        corrected_ids = set()
        for row in corrections:
            require(isinstance(row, dict), "caption_correction_object")
            wid = row.get("word_id")
            require(isinstance(wid,str) and wid in retained and wid not in corrected_ids, "caption_correction_binding")
            require(row.get("source_text") == by_id[wid]["w"] and
                    row.get("source_audio_verified") is True and text(row.get("evidence")),
                    "caption_correction_unverified")
            require(row.get("action") in ("replace","remove"), "caption_correction_action")
            require(row["action"] == "remove" or text(row.get("display_text")), "caption_correction_text")
            corrected_ids.add(wid)
        positions = clip.get("caption_positions", {})
        require(isinstance(positions,dict), "caption_positions")
        for key,p in positions.items():
            require(isinstance(key,str) and key.isdigit() and isinstance(p,dict) and
                    integer(p.get("x")) and integer(p.get("y")) and
                    44 <= p["x"] <= 1036 and 240 <= p["y"] <= 1680, "caption_position_invalid")
        publication = clip.get("publication")
        if publication is not None:
            require(isinstance(publication,dict) and text(publication.get("description")) and
                    isinstance(publication.get("tags"),list) and
                    all(text(tag) for tag in publication["tags"]),"publication_metadata_invalid")
        music = clip.get("music")
        if music is not None:
            require(isinstance(music,dict) and text(music.get("track_id")) and
                    number(music.get("offset")) and music["offset"] >= 0 and
                    number(music.get("gain_db")) and -36 <= music["gain_db"] <= -12,
                    "music_contract")
        all_intervals.extend(intervals)
        reports.append({"id":cid,"frames":timeline,"duration":timeline/FPS,"shots":shot_reports,
                        "retained_word_count":len(retained)})
    return {"status":"ADMISSIBLE", "version":VERSION, "edl_digest":digest(edl),
            "clips":reports,"editorial_status":"NOT_RUN","render_status":"NOT_RUN"}


STORY_EDIT_POLICY = "cross-episode-story-first-v1"
# Conservative anti-scene-extract floor, not a semantic scene detector.
MIN_EPISODE_GAP_FRAMES = 8 * FPS
MIN_EPISODE_RETAINED_FRAMES = 3 * FPS


def story_blocks(shots):
    """Collapse adjacent and nearby source fragments into narrative candidates.

    Camera cuts and small dialogue trims cannot manufacture episode diversity.
    Source order is checked by the mechanical EDL validator before this call.
    """
    blocks = []
    for shot in shots:
        a, b = shot["start_frame"], shot["end_frame"]
        if blocks and a - blocks[-1]["end_frame"] < MIN_EPISODE_GAP_FRAMES:
            blocks[-1]["end_frame"] = b
            blocks[-1]["retained_frames"] += b-a
        else:
            blocks.append({"start_frame":a,"end_frame":b,"retained_frames":b-a})
    return blocks


def validate_story_edit(clip):
    """Require source-separated, purposeful multi-episode assembly, not merely four beat labels."""
    blocks = story_blocks(clip["shots"])
    substantial = [i for i,b in enumerate(blocks) if b["retained_frames"] >= MIN_EPISODE_RETAINED_FRAMES]
    require(len(substantial)>=2,"story_edit_single_episode_or_token_insert:"+clip["id"])
    evidence = clip.get("story_edit")
    require(isinstance(evidence,dict) and evidence.get("policy")==STORY_EDIT_POLICY and
            text(evidence.get("premise")) and text(evidence.get("cross_episode_payoff")),
            "story_edit_evidence_required:"+clip["id"])
    rows = evidence.get("episodes")
    require(isinstance(rows,list) and len(rows)==len(blocks),"story_edit_episode_count")
    episodes = set()
    for block,row in zip(blocks,rows):
        require(isinstance(row,dict) and row.get("start_frame")==block["start_frame"] and
                row.get("end_frame")==block["end_frame"],"story_edit_episode_binding")
        for key in ("episode","function","connection","source_evidence"):
            require(text(row.get(key)),"story_edit_missing_"+key)
        label=" ".join(row["episode"].casefold().split())
        require(label not in episodes,"story_edit_repeated_episode")
        episodes.add(label)
    def block_for(role):
        frame=clip["beats"][role]["source_frame"]
        return next((i for i,b in enumerate(blocks) if b["start_frame"]<=frame<b["end_frame"]),None)
    hook,payoff=block_for("hook"),block_for("payoff")
    require(hook in substantial and payoff in substantial and hook!=payoff,
            "story_edit_hook_payoff_same_episode_or_token_insert")
    retained=sum(b["retained_frames"] for b in blocks)
    span=blocks[-1]["end_frame"]-blocks[0]["start_frame"]
    return {"policy":STORY_EDIT_POLICY,"status":"STRUCTURAL_PASS",
            "source_blocks":blocks,"substantial_episode_count":len(substantial),
            "source_span_seconds":span/FPS,"retained_seconds":retained/FPS,
            "omitted_source_seconds":(span-retained)/FPS,
            "hook_episode_index":hook,"payoff_episode_index":payoff,
            "semantic_episode_distinctness":"REVIEW_REQUIRED",
            "editorial_acceptance":"NOT_RUN"}


def map_words(clip, words):
    """Map original words through continuous source runs, preserving canonical IDs."""
    runs, cursor = [],0
    for shot in clip["shots"]:
        a,b = shot["start_frame"],shot["end_frame"]
        if runs and a == runs[-1][1]:
            runs[-1] = (runs[-1][0],b,runs[-1][2])
        else:
            runs.append((a,b,cursor))
        cursor += b-a
    result=[]
    for a,b,t in runs:
        left,right=a/FPS,b/FPS
        for w in words:
            if max(left,w["s"]) < min(right,w["e"]):
                result.append({**w,"source_s":w["s"],"source_e":w["e"],
                               "s":round(t/FPS+max(left,w["s"])-left,6),
                               "e":round(t/FPS+min(right,w["e"])-left,6)})
    return sorted(result,key=lambda w:(w["s"],w["e"],w["word_id"]))


def validate_review(output_sha, duration, technical, review):
    """Bind the reviewer to exact bytes. Attestations are not automatic proof."""
    require(isinstance(review,dict) and review.get("output_sha256")==output_sha,"stale_output_review")
    require(number(duration) and 30<=duration<=60,"review_duration")
    dims=review.get("dimensions")
    require(isinstance(dims,dict),"review_dimensions")
    statuses={}
    for name in DIMENSIONS:
        row=dims.get(name)
        statuses[name]=(row["status"] if isinstance(row,dict) and
                        row.get("status") in ("PASS","FAIL") and text(row.get("evidence")) else "NOT_RUN")
    defects=review.get("defects")
    require(isinstance(defects,list),"defects_required")
    for d in defects:
        require(isinstance(d,dict) and d.get("kind") in DEFECT_KINDS and
                d.get("severity") in ("P0","P1") and number(d.get("start")) and number(d.get("end"))
                and 0<=d["start"]<d["end"]<=duration and text(d.get("evidence")),"invalid_defect")
    declared = dict(statuses)
    # A declared caption PASS covers more than raster presence. Without
    # listening evidence the text-to-speech fidelity remains unverified.
    if statuses["caption"] == "PASS" and statuses["listening"] != "PASS":
        statuses["caption"] = "NOT_RUN"
    # Explicit defects take precedence over contradictory PASS attestations.
    defect_dimensions = {"framing": "visual", "caption": "caption", "audio": "listening",
                         "edit_boundary": "editorial", "story": "editorial"}
    for defect in defects:
        statuses[defect_dimensions[defect["kind"]]] = "FAIL"
    if statuses["caption"] == "PASS" and statuses["listening"] != "PASS":
        statuses["caption"] = "NOT_RUN"
    # Local review cannot itself declare copyright clearance or upload.
    accepted=(technical=="PASS" and review.get("full_timeline_reviewed") is True and
              all(s=="PASS" for s in statuses.values()) and not defects)
    return {"status":"REVIEW_ACCEPTED" if accepted else "BLOCKED","output_sha256":output_sha,
            "dimensions":statuses,"declared_dimensions":declared,
            "caption_semantic_review":"NOT_RUN" if statuses["listening"]!="PASS" else statuses["caption"],
            "defects":defects,"technical_status":technical,
            "rights_status":"NOT_RUN","publication_status":"NOT_RUN","published":False}
