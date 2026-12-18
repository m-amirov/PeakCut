"""Local direct-EDL production tools for a Codex editing session.

Run from repository root: python -m tools.codex_production --help.
No Codex API, remote ASR, Discovery, AI Director, uploads or model downloads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import urlparse

from studio import codex_production as contract


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path=Path(path)
    with path.open("x",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def run(args, *, timeout=3600):
    p=subprocess.run([str(x) for x in args],capture_output=True,timeout=timeout,check=False)
    if p.returncode:
        raise RuntimeError("command failed (%d): %s" % (p.returncode,p.stderr.decode("utf-8","replace")[-2000:]))
    return p


def probe(path, count=False):
    args=["ffprobe","-v","error","-show_streams","-show_format","-of","json"]
    if count:
        args+=["-count_frames"]
    return json.loads(run(args+[path],timeout=600).stdout)


def source_info(path):
    data=probe(path)
    video=next((x for x in data["streams"] if x.get("codec_type")=="video"
                and not (x.get("disposition") or {}).get("attached_pic")),None)
    contract.require(video is not None and video.get("width") and video.get("height"),"no_video")
    # V1 refuses anamorphic, rotated and attached-picture-first sources rather
    # than silently applying wrong source-space crop geometry.
    contract.require(video.get("sample_aspect_ratio") in (None,"N/A","0:1","1:1"),"unsupported_sar")
    contract.require(not any(x.get("rotation") for x in video.get("side_data_list",[])) and
                     not (video.get("tags") or {}).get("rotate"),"unsupported_rotation")
    contract.require(next(x for x in data["streams"] if x["codec_type"]=="video")==video,
                     "attached_picture_first")
    duration=float(data["format"]["duration"])
    if video.get("duration") not in (None,"N/A"):
        duration=min(duration,float(video["duration"]))
    contract.require(math.isfinite(duration) and duration>=30,"invalid_source_duration")
    tracks=[]
    for i,x in enumerate(x for x in data["streams"] if x["codec_type"]=="audio"):
        tags=x.get("tags") or {}
        tracks.append({"audio_ordinal":i,"index":x["index"],"language":str(tags.get("language") or "").lower(),
                       "title":str(tags.get("title") or tags.get("handler_name") or "")[:160],
                       "codec":x.get("codec_name",""),"channels":x.get("channels",""),
                       "start_time":x.get("start_time"),"duration":x.get("duration")})
    return duration,video,tracks


def initialize(args):
    source=Path(args.source).resolve(strict=True)
    root=Path(args.workspace).resolve()
    contract.require(source.is_file() and root not in source.parents,"workspace_must_not_contain_source")
    duration,video,tracks=source_info(source)
    contract.require(0<=args.audio_ordinal<len(tracks),"select_existing_audio_ordinal")
    track=tracks[args.audio_ordinal]
    # Do not silently erase material A/V stream start offsets by resetting
    # their PTS independently. V1 supports near-aligned source streams.
    vstart=video.get("start_time")
    astart=track.get("start_time")
    if vstart not in (None,"N/A") and astart not in (None,"N/A"):
        contract.require(abs(float(vstart)-float(astart))<=1/contract.FPS,
                         "unsupported_source_audio_offset")
    source_stat=source.stat()
    source_digest=sha(source)
    contract.require(source.stat().st_size==source_stat.st_size and
                     source.stat().st_mtime_ns==source_stat.st_mtime_ns,"source_changed_during_hash")
    manifest={"version":contract.VERSION,"source":str(source),"source_sha256":source_digest,
              "source_size":source_stat.st_size,"source_mtime_ns":source_stat.st_mtime_ns,
              "duration":duration,"width":video["width"],"height":video["height"],
              "audio_ordinal":args.audio_ordinal,"audio_track":tracks[args.audio_ordinal],
              "audio_tracks":tracks,"language":args.language,"requested_count":args.count}
    root.mkdir(parents=True,exist_ok=False)
    write(root/"manifest.json",manifest)
    return manifest


def load_workspace(args, verify=True):
    root=Path(args.workspace).resolve(strict=True)
    m=read(root/"manifest.json")
    contract.require(m.get("version")==contract.VERSION,"workspace_version")
    stat=Path(m["source"]).stat()
    contract.require(stat.st_size==m["source_size"] and stat.st_mtime_ns==m["source_mtime_ns"],
                     "source_stat_changed")
    if verify:
        contract.require(sha(m["source"])==m["source_sha256"],"source_changed")
    return root,m


def speech_proof(m,index,coverage=None):
    from studio import speech_index
    proof=speech_index.full_source_index_proof(index,source_sha256=m["source_sha256"],coverage_report=coverage)
    meta=index.get("metadata") or {}
    contract.require(bool(proof) and not (index.get("build") or {}).get("failures"),"incomplete_speech_index")
    contract.require(meta.get("audio_track_id")==speech_index.audio_track_id(m["audio_track"]) and
                     meta.get("language")==m["language"],"speech_track_or_language_mismatch")
    contract.require(abs(proof["source_duration_seconds"]-m["duration"])<=.1,"speech_duration_mismatch")
    return proof


def index_source(args):
    root,m=load_workspace(args)
    from studio import speech_index
    target=root/"speech.json"
    if target.exists():
        return speech_proof(m,read(target),read(root/"speech-coverage.json") if (root/"speech-coverage.json").exists() else None)
    if args.reuse:
        index=read(args.reuse)
        coverage=read(args.coverage) if args.coverage else None
        proof=speech_proof(m,index,coverage)
        if coverage is not None:
            coverage_path=root/"speech-coverage.json"
            if coverage_path.exists():
                contract.require(read(coverage_path)==coverage,"speech_coverage_changed")
            else:
                write(coverage_path,coverage)
    else:
        import numpy as np
        from studio import transcribe,fetch_model
        contract.require(fetch_model.known(m["language"]) and transcribe.model_ready(m["language"]),
                         "local_asr_model_missing_no_download")
        # This process is dedicated to local production, never use remote ASR.
        transcribe.REMOTE=""
        meta=speech_index.cache_metadata(m["source_sha256"],m["audio_track"],m["language"],
                                         transcribe.model_provenance(m["language"]))
        checkpoint=root/"speech-checkpoint.json"
        existing=read(checkpoint) if checkpoint.exists() else None
        contract.require(existing is None or existing.get("metadata")==meta,"asr_checkpoint_provenance")
        def audio(a,b):
            p=run(["ffmpeg","-v","error","-ss",f"{a:.6f}","-i",m["source"],
                   "-t",f"{b-a:.6f}","-map",f"0:a:{m['audio_ordinal']}","-vn",
                   "-ac","1","-ar","16000","-f","s16le","-"],timeout=120)
            return np.frombuffer(p.stdout,dtype="<i2")
        def recognize(samples,lang):
            contract.require(transcribe.model_ready(lang),"local_model_disappeared")
            return transcribe.transcribe(samples,lang=lang)
        def progress(done,total,a,b,state):
            print(f"ASR {done}/{total} {a:.2f}-{b:.2f} {state}",file=sys.stderr,flush=True)
        index=speech_index.build_from_audio(meta,Path(m["source"]).name,m["duration"],None,
                                            audio,recognize,m["language"],existing_index=existing,
                                            output_path=checkpoint,progress=progress)
        index["search_scope"]="full_source"
        proof=speech_proof(m,index)
    write(target,index)
    return proof


def words_for(root,m):
    index=read(root/"speech.json")
    coverage=read(root/"speech-coverage.json") if (root/"speech-coverage.json").exists() else None
    speech_proof(m,index,coverage)
    return index["words"]


def scenes(args):
    root,m=load_workspace(args)
    output=root/"scenes.json"
    if output.exists():
        return read(output)
    # Proxy resolution limits compute; these are proposals, not proven cuts.
    p=run(["ffmpeg","-hide_banner","-nostats","-i",m["source"],"-an","-sn",
           "-vf","scale=320:-2,setpts=PTS-STARTPTS,select='gt(scene,0.32)',showinfo",
           "-f","null","-"],timeout=7200)
    cuts=sorted({float(t) for t in re.findall(r"pts_time:([0-9.]+)",p.stderr.decode("utf-8","replace"))
                 if 0<float(t)<m["duration"]})
    bounds=[0.,*cuts,m["duration"]]
    result={"source_sha256":m["source_sha256"],"method":"ffmpeg_scene_proxy_0.32",
            "status":"PROPOSALS","scenes":[{"id":f"s{i:05d}","start":a,"end":b}
                                             for i,(a,b) in enumerate(zip(bounds,bounds[1:]),1)]}
    write(output,result)
    return {"status":"PROPOSALS","count":len(result["scenes"]),"file":str(output)}


def catalog(args):
    # Read-only views of already bound caches need not rehash a large film
    # every five minutes. Render and extraction still hash the exact source.
    root,m=load_workspace(args,verify=False)
    words=words_for(root,m)
    a,b=args.start,min(args.end,m["duration"])
    contract.require(0<=a<b and b-a<=600,"catalog_page_max_600_seconds")
    cuts=read(root/"scenes.json") if (root/"scenes.json").exists() else {"scenes":[]}
    if cuts["scenes"]:
        contract.require(cuts.get("source_sha256")==m["source_sha256"],"scene_source_binding")
    # Source-time 20s blocks keep context and output volume manageable.
    rows=[]
    for i in range(math.ceil((b-a)/20)):
        l,r=a+i*20,min(b,a+(i+1)*20)
        block=[w for w in words if l<=(w["s"]+w["e"])/2<r]
        rows.append({"start":l,"end":r,"text":" ".join(w["w"] for w in block),
                     "words":[{k:w.get(k) for k in ("word_id","w","s","e")} for w in block],
                     "scenes":[s for s in cuts["scenes"] if s["end"]>l and s["start"]<r]})
    result={"source_sha256":m["source_sha256"],"manifest_digest":contract.digest(m),
            "speech_digest":contract.digest(words),"start":a,"end":b,"blocks":rows}
    pages=root/"catalog"
    pages.mkdir(exist_ok=True)
    name=contract.digest({"start":a,"end":b})[:20]+".json"
    target=pages/name
    if not target.exists():
        write(target,result)
    else:
        contract.require(read(target)==result,"catalog_cache_mismatch")
    return result


def catalog_coverage(root,m,words):
    """Report generated pages, never claim the agent actually read them."""
    ranges=[]
    speech_digest=contract.digest(words)
    for path in (root/"catalog").glob("*.json"):
        row=read(path)
        if (row.get("manifest_digest")==contract.digest(m) and
                row.get("speech_digest")==speech_digest and
                contract.number(row.get("start")) and contract.number(row.get("end")) and
                0<=row["start"]<row["end"]<=m["duration"]):
            ranges.append((row["start"],row["end"]))
    merged=[]
    for a,b in sorted(ranges):
        if merged and a<=merged[-1][1]+.01:
            merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:
            merged.append((a,b))
    complete=len(merged)==1 and merged[0][0]<=.01 and merged[0][1]>=m["duration"]-.01
    return {"generated_pages":len(ranges),"covered_ranges":merged,
            "source_duration":m["duration"],"status":"COMPLETE" if complete else "INCOMPLETE",
            "agent_read_status":"NOT_MEASURED"}


def admit(root,m,edl,words,*,require_story_edit=True):
    result=contract.validate_edl(m,edl,words,expected_count=m["requested_count"])
    if require_story_edit:
        for clip,rep in zip(edl["clips"],result["clips"]):
            rep["story_edit"]=contract.validate_story_edit(clip)
    result["catalog_coverage"]=catalog_coverage(root,m,words)
    contract.require(result["catalog_coverage"]["status"]=="COMPLETE","full_source_catalog_incomplete")
    return result


def status(args):
    root,m=load_workspace(args,verify=False)
    result={"manifest":m,"speech_status":"NOT_RUN","scene_status":"NOT_RUN","renders":[]}
    if (root/"speech.json").is_file():
        words=words_for(root,m)
        result["speech_status"]="INDEXED"
        result["catalog"]=catalog_coverage(root,m,words)
    if (root/"scenes.json").is_file():
        result["scene_status"]="PROPOSALS"
    for folder in sorted((root/"renders").glob("*/r*")):
        row={"clip":folder.parent.name,"revision":folder.name,
             "technical_status":"INCOMPLETE","review_status":"NOT_RUN"}
        if (folder/"technical.json").is_file():
            t=read(folder/"technical.json")
            row.update(technical_status=t["technical_status"],output_sha256=t["output_sha256"])
        if (folder/"review-result.json").is_file():
            row["review_status"]=read(folder/"review-result.json")["status"]
        result["renders"].append(row)
    return result


def revision_path(root,cid,revision):
    contract.require(isinstance(cid,str) and contract.ID.fullmatch(cid),"clip_id")
    contract.require(type(revision) is int and 0<=revision<=contract.MAX_REPAIRS,"repair_limit")
    path=root/"renders"/cid/f"r{revision}"
    contract.require(root in path.resolve().parents,"workspace_path_escape")
    return path


def inspect_media(args):
    from PIL import Image,ImageDraw
    root,m=load_workspace(args)
    path=Path(m["source"])
    duration=m["duration"]
    audio_map=f"0:a:{m['audio_ordinal']}"
    if args.clip:
        folder=revision_path(root,args.clip,args.revision)
        path=folder/"result.mp4"
        report=read(folder/"technical.json")
        contract.require(sha(path)==report["output_sha256"],"output_changed")
        duration=report["duration"]
        audio_map="0:a:0"
    a,b=args.start,args.end
    contract.require(0<=a<b<=duration+.001 and b-a<=30 and 2<=args.frames<=24,"inspection_budget")
    dest=root/"inspection"/args.name
    contract.require(contract.ID.fullmatch(args.name) and root in dest.resolve().parents,"inspection_id")
    dest.mkdir(parents=True,exist_ok=False)
    cols=4; tilew=320; tileh=340
    sheet=Image.new("RGB",(cols*tilew,math.ceil(args.frames/cols)*tileh),"#151515")
    draw=ImageDraw.Draw(sheet)
    times=[]
    for i in range(args.frames):
        t=a+(b-a)*i/args.frames
        frame=dest/f"{i:02d}.jpg"
        run(["ffmpeg","-v","error","-ss",f"{t:.6f}","-i",path,"-map","0:v:0",
             "-frames:v","1","-vf","scale=320:310:force_original_aspect_ratio=decrease",
             "-q:v","3",frame],timeout=60)
        with Image.open(frame) as im:
            x=(i%cols)*tilew;y=(i//cols)*tileh
            sheet.paste(im,(x+(tilew-im.width)//2,y))
            draw.text((x+5,y+314),f"{t:.3f}s",fill="white")
        times.append(t)
    sheet.save(dest/"contact.jpg",quality=90)
    run(["ffmpeg","-v","error","-ss",f"{a:.6f}","-i",path,"-t",f"{b-a:.6f}",
         "-map",audio_map,"-vn","-ac","1","-ar","16000",dest/"audio.wav"],timeout=120)
    actual=sha(path)
    contract.require(actual==(report["output_sha256"] if args.clip else m["source_sha256"]),
                     "media_changed_during_inspection")
    report={"media_sha256":actual,"time_space":"output" if args.clip else "source",
            "start":a,"end":b,"frame_times":times,"contact":str(dest/"contact.jpg"),
            "audio":str(dest/"audio.wav"),"contact_sha256":sha(dest/"contact.jpg"),
            "audio_sha256":sha(dest/"audio.wav"),"acceptance":"NOT_RUN"}
    write(dest/"inspection.json",report)
    return report


def music_exclusion_reasons(track):
    from studio import cinematic
    license=track.get("license") or {}
    url=urlparse(str(license.get("source_url") or track.get("source_url") or ""))
    host=(url.hostname or "").lower()
    reasons=[]
    if not cinematic._music_automatic_allowed(track):
        reasons.append("native_auto_policy")
    if license.get("status")!="confirmed" or license.get("confirmed_by_user") is not True:
        reasons.append("license_not_confirmed")
    # Preserve the observed status from restored Pixabay provenance. This is
    # not a guarantee of future claim clearance. Ambiguous "known" is not
    # equivalent to an observed non-registration.
    if str(license.get("content_id") or "unknown").lower() not in ("not_registered_observed","not_registered","unregistered","none","clear"):
        reasons.append("content_id_not_eligible")
    if not isinstance(track.get("sha256"),str) or not re.fullmatch(r"[a-fA-F0-9]{64}",track["sha256"]):
        reasons.append("music_file_sha_missing")
    if not (url.scheme=="https" and (host=="pixabay.com" or host.endswith(".pixabay.com"))):
        reasons.append("pixabay_provenance_missing")
    return reasons


def approved_music(track):
    return not music_exclusion_reasons(track)


def library_rows():
    # The normal library getter synchronizes NCS entries and can write the
    # music index. Native production only reads existing imported metadata.
    from studio import cinematic
    path=cinematic.MUSIC_INDEX
    rows=read(path) if path.is_file() else []
    contract.require(isinstance(rows,list),"music_library_index_invalid")
    return [row for row in rows if isinstance(row,dict)]


def music_catalog(args):
    load_workspace(args,verify=False)
    from studio import cinematic
    rows=library_rows()
    tracks=[];excluded=[]
    for track in rows:
        reasons=music_exclusion_reasons(track)
        if not reasons:
            try:
                path=cinematic._track_path(track)
                if sha(path).lower()!=track["sha256"].lower():
                    reasons.append("music_file_hash_mismatch")
            except (OSError,ValueError):
                reasons.append("music_file_unavailable")
        if reasons:
            excluded.append({"id":track.get("id"),"title":track.get("title"),"reasons":reasons,
                             "license_status":(track.get("license") or {}).get("status"),
                             "content_id":(track.get("license") or {}).get("content_id"),
                             "automatic_selection_allowed":(track.get("license") or {}).get("automatic_selection_allowed")})
        else:
            tracks.append({k:track.get(k) for k in ("id","title","artist","duration","analysis","license")})
    return {"tracks":tracks,"excluded":excluded,"library_count":len(rows),
            "library_index_exists":cinematic.MUSIC_INDEX.is_file(),
            "eligible_count":len(tracks),"selection_status":"AVAILABLE" if tracks else "BLOCKED_NO_ELIGIBLE_MUSIC",
            "rights_status":"NOT_RUN","content_id_note":"library metadata, not claim clearance"}


def local_music(clip,duration):
    if clip.get("music") is None:
        return None,None
    from studio import cinematic
    spec=clip["music"]
    matches=[row for row in library_rows() if row.get("id")==spec["track_id"]]
    contract.require(len(matches)==1,"local_music_track_not_unique")
    track=matches[0]
    license=track.get("license") or {}
    contract.require(approved_music(track),"music_license_or_content_id_unconfirmed")
    path=cinematic._track_path(track)
    data=probe(path)
    contract.require(float(data["format"]["duration"])>=spec["offset"]+duration-.01,"music_window_unavailable")
    track_sha=sha(path)
    contract.require(track["sha256"].lower()==track_sha,"music_file_hash_mismatch")
    return path,{"track_id":spec["track_id"],"sha256":track_sha,"license":license,
                 "offset":spec["offset"],"gain_db":spec["gain_db"]}


def music_rhythm(args):
    from studio import direct_rhythm
    import numpy as np
    root,m=load_workspace(args,verify=False)
    words=words_for(root,m);edl=read(args.edl);admission=admit(root,m,edl,words)
    selected=next(((c,r) for c,r in zip(edl["clips"],admission["clips"]) if c["id"]==args.clip),None)
    contract.require(selected is not None,"clip_not_in_edl")
    clip,rep=selected
    path,music=local_music(clip,rep["duration"])
    contract.require(path is not None,"rhythm_requires_eligible_music")
    duration=rep["duration"];offset=music["offset"]
    track_duration=float(probe(path)["format"]["duration"])
    left=max(0.,offset-4);right=min(track_duration,offset+duration+4)
    contract.require(0<right-left<=direct_rhythm.MAX_SECONDS,"rhythm_audio_budget")
    pcm=run(["ffmpeg","-v","error","-nostdin","-ss",f"{left:.9f}","-i",path,
             "-t",f"{right-left:.9f}","-map","0:a:0","-vn","-ac","1","-ar",str(direct_rhythm.RATE),
             "-f","f32le","-"],timeout=120).stdout
    samples=np.frombuffer(pcm,dtype="<f4")
    actual=len(samples)/direct_rhythm.RATE
    contract.require(abs(actual-(right-left))<=.1,"rhythm_audio_duration")
    markers=[{**row,"seconds":round(left+row["seconds"],6)} for row in direct_rhythm.onsets(samples)]
    result=direct_rhythm.compare_offsets(direct_rhythm.cut_times(clip),markers,offset,track_duration,duration)
    contract.require(sha(path)==music["sha256"],"rhythm_track_changed")
    result.update(source_sha256=m["source_sha256"],edl_digest=admission["edl_digest"],
                  clip_id=clip["id"],music=music,decoded_start=left,decoded_seconds=actual,
                  pcm_sha256=hashlib.sha256(pcm).hexdigest(),markers=markers)
    contract.require(contract.ID.fullmatch(args.name),"rhythm_report_id")
    dest=root/"music-rhythm"/args.name
    contract.require(root in dest.resolve().parents,"workspace_path_escape")
    dest.mkdir(parents=True,exist_ok=False)
    write(dest/"report.json",result)
    return result


def measure_video(path,frames):
    data=probe(path,count=True)
    videos=[s for s in data["streams"] if s["codec_type"]=="video"]
    audio=[s for s in data["streams"] if s["codec_type"]=="audio"]
    contract.require(len(videos)==1 and len(audio)==1,"output_stream_count")
    v,a=videos[0],audio[0]
    contract.require(v["width"]==1080 and v["height"]==1920 and v["codec_name"]=="h264"
                     and v["avg_frame_rate"]=="30/1" and int(v["nb_read_frames"])==frames
                     and a["codec_name"]=="aac","output_geometry_codec_or_frames")
    duration=frames/contract.FPS
    contract.require(abs(float(data["format"]["duration"])-duration)<=.067,"output_duration")
    contract.require(a.get("duration") not in (None,"N/A") and
                     abs(float(a["duration"])-duration)<=.067,"audio_duration")
    run(["ffmpeg","-v","error","-xerror","-i",path,"-map","0:v:0","-map","0:a:0","-f","null","-"])
    return {"frames":frames,"duration":duration,"video_codec":"h264","audio_codec":"aac",
            "width":1080,"height":1920,"fps":30,"full_decode":"PASS"}


def crop_chain(shot):
    from studio import direct_reframe,direct_finishing
    sw,sh=direct_reframe.scale_geometry(shot)
    chain=[f"scale={sw}:{sh}:force_original_aspect_ratio=increase:force_divisible_by=2:flags=lanczos",
           direct_reframe.crop_filter(shot),"setsar=1",*direct_finishing.filters(shot),"format=yuv420p"]
    return ",".join(chain)


def editor_preview_graph(shot,audio_ordinal):
    n=shot["end_frame"]-shot["start_frame"]
    prefix=f"[0:v:0]setpts=PTS-STARTPTS,fps=30,trim=end_frame={n},setpts=N/30/TB"
    wide="scale=640:384:force_original_aspect_ratio=decrease,pad=640:384:(ow-iw)/2:(oh-ih)/2,setsar=1"
    if shot["view"]=="compare":
        video=(prefix+",split=2[w][c];[w]"+wide+"[wide];[c]"+
               crop_chain(shot)+",scale=216:384,setsar=1[crop];[wide][crop]hstack=inputs=2[v]")
    else:
        video=prefix+","+wide+",format=yuv420p[v]"
    audio=(f"[0:a:{audio_ordinal}]aresample=48000,aformat=channel_layouts=stereo,"
           f"atrim=end_sample={n*1600},asetpts=N/SR/TB[a]")
    return video+";"+audio


def editor_preview(args):
    """Explore alternative shot compositions before a final story EDL exists."""
    from studio import editor_preview as workshop
    from PIL import Image,ImageDraw
    root,m=load_workspace(args)
    plan=read(args.plan)
    result=workshop.validate_plan(m,plan,args.step)
    plan_digest=contract.digest(plan)
    contract.require(contract.ID.fullmatch(args.name),"editor_preview_name")
    dest=root/"editor-previews"/args.name
    contract.require(root in dest.resolve().parents,"workspace_path_escape")
    dest.mkdir(parents=True,exist_ok=False)
    write(dest/"plan.json",plan)
    reports=[]
    for shot in plan["shots"]:
        a,b=shot["start_frame"],shot["end_frame"];n=b-a
        folder=dest/shot["id"];folder.mkdir()
        video=folder/"preview.mp4"
        graph=editor_preview_graph(shot,m["audio_ordinal"])
        (folder/"filter.txt").write_text(graph,encoding="utf-8")
        run(["ffmpeg","-v","error","-nostdin","-threads","2","-ss",f"{a/30:.9f}",
             "-t",f"{n/30+.15:.9f}","-i",m["source"],"-filter_complex_threads","2",
             "-filter_complex",graph,"-map","[v]","-map","[a]",
             "-t",f"{n/30:.9f}","-r","30","-fps_mode","cfr",
             "-c:v","libx264","-preset","veryfast","-crf","20",
             "-pix_fmt","yuv420p","-c:a","aac","-b:a","128k","-movflags","+faststart",video],timeout=180)
        data=probe(video,count=True)
        v=next(x for x in data["streams"] if x["codec_type"]=="video")
        au=[x for x in data["streams"] if x["codec_type"]=="audio"]
        expected_width=856 if shot["view"]=="compare" else 640
        contract.require(int(v["nb_read_frames"])==n and int(v["width"])==expected_width and
                         int(v["height"])==384 and v["avg_frame_rate"]=="30/1" and
                         v["codec_name"]=="h264" and abs(float(v["duration"])-n/30)<=.001 and
                         len(au)==1 and au[0]["codec_name"]=="aac" and
                         abs(float(au[0]["duration"])-n/30)<=.067,"editor_preview_media_clock")
        run(["ffmpeg","-v","error","-xerror","-i",video,"-map","0:v:0","-map","0:a:0",
             "-f","null","-"],timeout=120)
        frames=workshop.sample_frames(n,args.step)
        select="+".join(f"eq(n,{frame})" for frame in frames)
        run(["ffmpeg","-v","error","-i",video,"-vf",f"select='{select}'",
             "-an","-fps_mode","passthrough","-frames:v",str(len(frames)),
             "-q:v","2",folder/"frame-%04d.jpg"],timeout=120)
        paths=sorted(folder.glob("frame-*.jpg"))
        contract.require(len(paths)==len(frames),"editor_preview_sample_count")
        pages=[]
        for start in range(0,len(frames),3):
            part=list(zip(frames[start:start+3],paths[start:start+3]))
            sheet=Image.new("RGB",(expected_width,410*len(part)),"#151515")
            draw=ImageDraw.Draw(sheet);rows=[]
            for j,(frame,path) in enumerate(part):
                with Image.open(path) as im:sheet.paste(im,(0,j*410))
                draw.text((8,j*410+389),
                          f"{shot['id']} | source frame {a+frame} ({(a+frame)/30:.3f}s) | preview {frame/30:.3f}s",
                          fill="white")
                rows.append({"source_frame":a+frame,"preview_frame":frame,
                             "file":path.name,"sha256":sha(path)})
            page=folder/f"page-{start//3:03d}.jpg";sheet.save(page,quality=92)
            pages.append({"file":page.name,"sha256":sha(page),"samples":rows})
        reports.append({"id":shot["id"],"view":shot["view"],"start_frame":a,"end_frame":b,
                        "frames":n,"preview_file":str(video.relative_to(dest).as_posix()),
                        "preview_sha256":sha(video),"filter_sha256":sha(folder/"filter.txt"),
                        "audio_ordinal":m["audio_ordinal"],"pages":pages,"full_decode":"PASS",
                        "production_admission":"NOT_RUN","artistic_acceptance":"NOT_RUN"})
    contract.require(sha(m["source"])==m["source_sha256"] and
                     contract.digest(read(args.plan))==plan_digest,"editor_preview_input_changed")
    result.update(source_sha256=m["source_sha256"],manifest_digest=contract.digest(m),
                  plan_digest=plan_digest,shots=reports,directory=str(dest),
                  native_caption_layer="NOT_APPLIED",music="NOT_APPLIED")
    write(dest/"report.json",result)
    return result


def framing_samples(clip,scene_starts,caption_windows):
    """Output frame clock, including both sides of detected source cuts."""
    rows=[];cursor=0
    for shot in clip["shots"]:
        a,b=shot["start_frame"],shot["end_frame"]; n=b-a
        frames={0,n//2,n-1,*range(0,n,30)}
        frames.update(k["frame"] for k in (shot.get("crop_keyframes") or []))
        for start in scene_starts:
            if a/30<=start<b/30:
                i=round(start*30)-a
                frames.update(j for j in (i-3,i,i+3) if 0<=j<n)
        for window in caption_windows:
            i=math.ceil(float(window["end"])*30-1e-8)-1-cursor
            if 0<=i<n:
                frames.add(i)
        rows.append(sorted(frames))
        cursor+=n
    contract.require(sum(map(len,rows))<=240,"framing_preview_sample_budget")
    return rows


def preview_key(m,clip,captions,scenes):
    from studio import signature_captions_v4 as sig
    return contract.digest({"source":m["source_sha256"],"clip":clip,"captions":captions,
        "scenes":scenes,"crop_chains":[crop_chain(s) for s in clip["shots"]],
        "renderer":getattr(sig,"LAYOUT_VERSION",sig.VERSION),"preview_version":4})


def preview_inputs(root,m,clip,words,rep):
    captions=caption_plan(clip,words,rep,m)
    scenes=read(root/"scenes.json")
    contract.require(scenes.get("source_sha256")==m["source_sha256"],"scene_source_binding")
    return captions,scenes,preview_key(m,clip,captions,scenes)


def framing_preview(args):
    from PIL import Image,ImageDraw
    from studio import signature_captions_v4 as sig, direct_face_evidence as face
    root,m=load_workspace(args)
    words=words_for(root,m);edl=read(args.edl);admission=admit(root,m,edl,words)
    selected=next(((c,r) for c,r in zip(edl["clips"],admission["clips"]) if c["id"]==args.clip),None)
    contract.require(selected is not None,"clip_not_in_edl")
    clip,rep=selected
    captions,scenes,key=preview_inputs(root,m,clip,words,rep)
    target=root/"framing-previews"/key
    contract.require(root in target.resolve().parents,"workspace_path_escape")
    if (target/"preview.json").is_file():
        return verify_framing_preview(root,key)
    target.mkdir(parents=True,exist_ok=False)
    positions={row["index"]:row["position"] for row in captions["caption_placement"]["groups"]}
    renderer=sig.SignatureV4Renderer(captions["words"],rep["duration"],positions=positions)
    samples=framing_samples(clip,[s["start"] for s in scenes["scenes"]],renderer.windows)
    from studio import direct_reframe
    cursor=0;rows=[]
    for i,(shot,frames) in enumerate(zip(clip["shots"],samples)):
        a,b=shot["start_frame"],shot["end_frame"];n=b-a
        folder=target/f"shot-{i:02d}";folder.mkdir()
        select=face.select_expression(frames,n)
        graph=(f"[0:v:0]setpts=PTS-STARTPTS,fps=30,trim=end_frame={n},setpts=N/30/TB,"
               f"select='{select}',split=2[w][c];"
               "[w]scale=640:384:force_original_aspect_ratio=decrease,"
               "pad=640:384:(ow-iw)/2:(oh-ih)/2,setsar=1[w2];"
               f"[c]{crop_chain(shot)},scale=216:384[c2];[w2][c2]hstack=inputs=2[out]")
        run(["ffmpeg","-v","error","-nostdin","-threads","2","-ss",f"{a/30:.9f}",
             "-t",f"{n/30+.15:.9f}","-i",m["source"],"-filter_complex_threads","2",
             "-filter_complex",graph,"-map","[out]","-an","-fps_mode","passthrough",
             "-frames:v",str(len(frames)),"-q:v","3",folder/"%03d.jpg"],timeout=180)
        paths=sorted(folder.glob("*.jpg"))
        contract.require(len(paths)==len(frames),"framing_preview_frame_count")
        for frame,path in zip(frames,paths):
            with Image.open(path) as im:
                pair=im.convert("RGB")
            crop=pair.crop((640,0,856,384)).convert("RGBA")
            overlay=renderer.frame_image((cursor+frame)/30).resize(crop.size,Image.Resampling.LANCZOS)
            crop.alpha_composite(overlay)
            row=Image.new("RGB",(1072,410),"#151515")
            row.paste(pair,(0,0));row.paste(crop.convert("RGB"),(856,0))
            ImageDraw.Draw(row).text((8,389),
                 f"shot {i} | source {(a+frame)/30:.3f}s | output {(cursor+frame)/30:.3f}s | full / crop / caption preview",fill="white")
            rect=direct_reframe.visible_rect(shot,frame,m["width"],m["height"])
            rows.append((row,{"shot":i,"source_frame":a+frame,"output_frame":cursor+frame,
                              "crop_rect_normalized":list(rect)}))
        cursor+=n
    pages=[]
    for start in range(0,len(rows),3):
        part=rows[start:start+3];sheet=Image.new("RGB",(1072,410*len(part)),"#151515")
        for j,(im,_) in enumerate(part):sheet.paste(im,(0,j*410))
        path=target/f"page-{start//3:03d}.jpg";sheet.save(path,quality=92)
        pages.append({"file":path.name,"sha256":sha(path),"samples":[r for _,r in part]})
    contract.require(sha(m["source"])==m["source_sha256"],"source_changed_during_preview")
    result={"key":key,"status":"GENERATED","source_sha256":m["source_sha256"],
            "clip_id":clip["id"],"sample_count":len(rows),"pages":pages,
            "review_status":"NOT_RUN","directory":str(target)}
    write(target/"preview.json",result)
    # The template deliberately has no approved boxes or composition flags.
    # It is a convenient exact sample ledger, not machine-generated evidence.
    template={"version":direct_reframe.VERSION,"preview_key":key,
              "preview_sha256":sha(target/"preview.json"),
              "all_pages_reviewed":False,"reviewer_mode":"self_review",
              "samples":[{"shot":row["shot"],"source_frame":row["source_frame"],
                          "composition":"UNREVIEWED","evidence":"","targets":[],
                          "page":page["file"],"crop_rect_normalized":row["crop_rect_normalized"]}
                         for page in pages for row in page["samples"]]}
    write(target/"framing-review-template.json",template)
    return result


def verify_framing_preview(root,key):
    target=root/"framing-previews"/key
    contract.require((target/"preview.json").is_file(),"framing_preview_required")
    result=read(target/"preview.json")
    contract.require(result.get("key")==key and result.get("status")=="GENERATED" and
                     bool(result.get("pages")),"framing_preview_invalid")
    for page in result["pages"]:
        path=target/page["file"]
        contract.require(path.parent==target and path.is_file() and sha(path)==page["sha256"],
                         "framing_preview_hash_mismatch")
    return result


def face_evidence(args):
    """Measure faces on the uncropped decoded source, never on a proposed crop."""
    from studio import cinematic,editorial_direction_v22,direct_face_evidence as face
    from PIL import Image,ImageDraw
    import cv2
    root,m=load_workspace(args)
    words=words_for(root,m);edl=read(args.edl);admission=admit(root,m,edl,words)
    selected=next(((c,r) for c,r in zip(edl["clips"],admission["clips"]) if c["id"]==args.clip),None)
    contract.require(selected is not None,"clip_not_in_edl")
    clip,rep=selected
    _,_,key=preview_inputs(root,m,clip,words,rep)
    preview=verify_framing_preview(root,key)
    parent=root/"framing-previews"/key
    model=cinematic.FACE_MODEL_PATH
    detect=editorial_direction_v22.strict_face_detector(model)
    model_sha=sha(model)
    dest=parent/"independent-faces"
    contract.require(not dest.exists(),"face_evidence_exists_use_existing_report")
    dest.mkdir()
    rows=[];cursor=0
    width=max(2,min(960,m["width"])//2*2)
    for i,(shot,frames) in enumerate(zip(clip["shots"],face.sample_frames(clip,preview))):
        a,b=shot["start_frame"],shot["end_frame"];n=b-a
        folder=dest/f"shot-{i:02d}";folder.mkdir()
        select=face.select_expression(frames,n)
        vf=(f"setpts=PTS-STARTPTS,fps=30,trim=end_frame={n},setpts=N/30/TB,"
            f"select='{select}',scale={width}:-2:flags=lanczos,setsar=1")
        run(["ffmpeg","-v","error","-nostdin","-threads","2","-ss",f"{a/30:.9f}",
             "-t",f"{n/30+.15:.9f}","-i",m["source"],"-map","0:v:0","-vf",vf,
             "-an","-fps_mode","passthrough","-frames:v",str(len(frames)),"-q:v","2",
             folder/"source-%04d.jpg"],timeout=180)
        paths=sorted(folder.glob("source-*.jpg"))
        contract.require(len(paths)==len(frames),"independent_face_frame_count")
        for frame,path in zip(frames,paths):
            with Image.open(path) as image:
                full=image.convert("RGB")
            boxes=detect(full)
            row=face.measure(shot,frame,m["width"],m["height"],boxes)
            row.update(shot=i,source_frame=a+frame,output_frame=cursor+frame,
                       source_file=str(path.relative_to(dest).as_posix()),source_sha256=sha(path))
            w,h=full.size;draw=ImageDraw.Draw(full)
            l,t,r,d=row["crop_rect_normalized"]
            draw.rectangle((l*w,t*h,r*w,d*h),outline="white",width=3)
            for box in row["faces"]:
                x,y,bw,bh=(box["box"][k] for k in ("x","y","w","h"))
                color="lime" if box["contained"] else "red"
                draw.rectangle((x*w,y*h,(x+bw)*w,(y+bh)*h),outline=color,width=3)
                draw.text((x*w,y*h),str(box["id"]),fill=color)
            annotated=path.with_name(path.name.replace("source-","annotated-"))
            full.save(annotated,quality=90)
            row.update(annotated_file=str(annotated.relative_to(dest).as_posix()),
                       annotated_sha256=sha(annotated))
            rows.append(row)
        cursor+=n
    contract.require(sha(m["source"])==m["source_sha256"] and sha(model)==model_sha,
                     "face_evidence_source_or_model_changed")
    counts={}
    for row in rows:
        counts[row["risk"]]=counts.get(row["risk"],0)+1
    result={"version":face.VERSION,"status":"MEASURED_REVIEW_REQUIRED",
            "preview_key":key,"preview_sha256":sha(parent/"preview.json"),
            "source_sha256":m["source_sha256"],"model_sha256":model_sha,
            "model":model.name,"opencv_version":cv2.__version__,"clip_id":clip["id"],
            "samples":rows,"counts":counts,"sample_step_frames":face.STEP,
            "shot_candidates":face.shot_candidates(clip,rows,m["width"],m["height"]),
            "identity_tracking":"NOT_PROVEN","continuous_motion_acceptance":"NOT_RUN"}
    write(dest/"report.json",result)
    regular={(r["shot"],r["source_frame"]) for page in preview["pages"] for r in page["samples"]}
    template={"face_evidence_sha256":sha(dest/"report.json"),
              "dense_face_reviews":[{"shot":r["shot"],"source_frame":r["source_frame"],
                    "composition":"UNREVIEWED","evidence":"","targets":[],
                    "annotated_file":r["annotated_file"]}
                    for r in rows if (r["shot"],r["source_frame"]) not in regular and
                    r["risk"]!="SOLE_FACE_CONTAINED"]}
    write(dest/"review-addon-template.json",template)
    return {"report":str(dest/"report.json"),"report_sha256":sha(dest/"report.json"),
            "status":result["status"],"counts":counts,"sample_count":len(rows)}


def read_face_evidence(root,m,clip,preview):
    from studio import direct_face_evidence as face,cinematic
    folder=root/"framing-previews"/preview["key"]
    dest=folder/"independent-faces"
    path=dest/"report.json"
    contract.require(path.is_file(),"independent_face_evidence_required")
    evidence=read(path)
    contract.require(evidence["preview_sha256"]==sha(folder/"preview.json") and
                     evidence["model_sha256"]==sha(cinematic.FACE_MODEL_PATH),
                     "independent_face_evidence_stale")
    for row in evidence["samples"]:
        for name,hash_key in (("source_file","source_sha256"),("annotated_file","annotated_sha256")):
            file=dest/row[name]
            contract.require(dest.resolve() in file.resolve().parents and file.is_file() and
                             sha(file)==row[hash_key],"independent_face_image_changed")
    contract.require(evidence.get("version")==face.VERSION and
                     evidence.get("preview_key")==preview["key"] and
                     evidence.get("source_sha256")==m["source_sha256"] and
                     evidence.get("clip_id")==clip["id"],"face_evidence_binding")
    expected={(i,s["start_frame"]+f) for i,(s,frames) in
              enumerate(zip(clip["shots"],face.sample_frames(clip,preview))) for f in frames}
    rows=evidence["samples"]
    contract.require(len(rows)==len(expected) and {face.key(row) for row in rows}==expected,
                     "face_evidence_dense_coverage")
    return evidence,sha(path)


def verify_face_review(root,m,clip,preview,review):
    from studio import direct_face_evidence as face
    evidence,digest=read_face_evidence(root,m,clip,preview)
    return face.validate(m,clip,preview,review,evidence,digest)


def face_trajectory(args):
    from studio import direct_face_evidence as face
    root,m=load_workspace(args)
    words=words_for(root,m);edl=read(args.edl);admission=admit(root,m,edl,words)
    selected=next(((c,r) for c,r in zip(edl["clips"],admission["clips"]) if c["id"]==args.clip),None)
    contract.require(selected is not None,"clip_not_in_edl")
    clip,rep=selected
    _,_,key=preview_inputs(root,m,clip,words,rep)
    preview=verify_framing_preview(root,key)
    evidence,digest=read_face_evidence(root,m,clip,preview)
    choices={}
    if args.selection:
        selection=read(args.selection)
        contract.require(selection.get("status")!="UNREVIEWED","association_selection_requires_review")
        contract.require(selection.get("face_evidence_sha256")==digest,
                         "face_selection_binding")
        expected={(row["shot"],row["source_frame"]) for row in evidence["samples"]}
        seen=set()
        for row in selection["samples"]:
            k=(row["shot"],row["source_frame"])
            contract.require(type(k[0]) is int and type(k[1]) is int and k in expected and k not in seen and
                             isinstance(row.get("reason"),str) and bool(row["reason"].strip()),
                             "face_selection_invalid")
            seen.add(k)
            choices.setdefault(k[0],{})[k[1]]=row["face_ids"]
    results=[]
    for i,shot in enumerate(clip["shots"]):
        samples=[row for row in evidence["samples"] if row["shot"]==i]
        result=face.trajectory_candidate(shot,samples,m["width"],m["height"],choices.get(i))
        results.append({"shot":i,"start_frame":shot["start_frame"],"end_frame":shot["end_frame"],**result})
    report={"version":face.TRAJECTORY_VERSION,"status":"PROPOSALS_REVIEW_REQUIRED",
            "source_sha256":m["source_sha256"],"edl_digest":admission["edl_digest"],
            "face_evidence_sha256":digest,"selection_sha256":sha(args.selection) if args.selection else None,
            "clip_id":clip["id"],"shots":results,"automatic_edl_changes":0,
            "identity_tracking":"NOT_PROVEN","continuous_motion_acceptance":"NOT_RUN"}
    contract.require(contract.ID.fullmatch(args.name),"trajectory_report_id")
    dest=root/"face-trajectories"/args.name
    contract.require(root in dest.resolve().parents,"workspace_path_escape")
    dest.mkdir(parents=True,exist_ok=False)
    write(dest/"report.json",report)
    return report


def face_associate(args):
    from studio import cinematic,direct_face_evidence as face,direct_subject_association as association
    import cv2
    root,m=load_workspace(args)
    words=words_for(root,m);edl=read(args.edl);admission=admit(root,m,edl,words)
    selected=next(((c,r) for c,r in zip(edl["clips"],admission["clips"]) if c["id"]==args.clip),None)
    contract.require(selected is not None,"clip_not_in_edl")
    clip,rep=selected
    _,_,key=preview_inputs(root,m,clip,words,rep)
    preview=verify_framing_preview(root,key)
    evidence,digest=read_face_evidence(root,m,clip,preview)
    anchors=read(args.anchors);anchors_sha=sha(args.anchors)
    contract.require(anchors.get("face_evidence_sha256")==digest,"association_anchor_binding")
    by_shot={}
    for row in anchors["anchors"]:
        i=row["shot"]
        contract.require(type(i) is int and 0<=i<len(clip["shots"]) and
                         isinstance(row.get("reason"),str) and bool(row["reason"].strip()),
                         "association_anchor_invalid")
        by_shot.setdefault(i,[]).append(row)
    contract.require(bool(by_shot) and all(1<=len(v)<=association.MAX_ANCHORS for v in by_shot.values()),
                     "association_anchor_count")
    model=cinematic.FACE_RECOGNITION_MODEL_PATH
    contract.require(model.is_file(),"association_sface_model_unavailable")
    model_sha=sha(model)
    extract=association.feature_extractor(cinematic.FACE_MODEL_PATH,model)
    folder=root/"framing-previews"/key/"independent-faces"
    results=[];selection=[]
    for i,shot in enumerate(clip["shots"]):
        if i not in by_shot:
            results.append({"shot":i,"status":"NOT_REQUESTED"});continue
        samples=[row for row in evidence["samples"] if row["shot"]==i]
        features={}
        for row in samples:
            try:
                features[row["source_frame"]]=extract(folder/row["source_file"],row["faces"])
            except (cv2.error,ValueError):
                features[row["source_frame"]]={}
        proposal=association.associate(samples,features,by_shot[i])
        result={"shot":i,**proposal}
        if proposal["status"]=="ASSOCIATION_PROPOSAL_REVIEW_REQUIRED":
            choices={r["source_frame"]:[r["face_id"]] for r in proposal["decisions"]}
            trajectory=face.trajectory_candidate(shot,samples,m["width"],m["height"],choices)
            result["trajectory"]=trajectory
            if trajectory["status"]!="BLOCKED":
                selection.extend({"shot":i,"source_frame":frame,"face_ids":ids,
                                  "reason":"UNREVIEWED anchor-associated proposal; inspect actual target before use"}
                                 for frame,ids in choices.items())
        results.append(result)
    contract.require(sha(model)==model_sha and sha(args.anchors)==anchors_sha,
                     "association_inputs_changed")
    # Recheck source/model/image provenance after inference; no silent stale
    # artifacts or changed report accepted.
    _,after=read_face_evidence(root,m,clip,preview)
    contract.require(after==digest and sha(m["source"])==m["source_sha256"],
                     "association_inputs_changed")
    report={"version":association.VERSION,"status":"PROPOSALS_REVIEW_REQUIRED",
            "source_sha256":m["source_sha256"],"edl_digest":admission["edl_digest"],
            "face_evidence_sha256":digest,"anchors_sha256":anchors_sha,"sface_model_sha256":model_sha,
            "opencv_version":cv2.__version__,"clip_id":clip["id"],"shots":results,
            "min_cosine":association.MIN_COSINE,"min_margin":association.MIN_MARGIN,
            "automatic_edl_changes":0,"identity_tracking":"NOT_PROVEN",
            "continuous_motion_acceptance":"NOT_RUN"}
    contract.require(contract.ID.fullmatch(args.name),"association_report_id")
    dest=root/"face-associations"/args.name
    contract.require(root in dest.resolve().parents,"workspace_path_escape")
    dest.mkdir(parents=True,exist_ok=False)
    write(dest/"report.json",report)
    write(dest/"selection-proposal.json",{"status":"UNREVIEWED",
          "face_evidence_sha256":digest,"samples":selection})
    return report


def framing_approve(args):
    from studio import direct_reframe
    root,m=load_workspace(args,verify=False)
    words=words_for(root,m);edl=read(args.edl);admission=admit(root,m,edl,words)
    selected=next(((c,r) for c,r in zip(edl["clips"],admission["clips"]) if c["id"]==args.clip),None)
    contract.require(selected is not None,"clip_not_in_edl")
    clip,rep=selected
    _,_,key=preview_inputs(root,m,clip,words,rep)
    preview=verify_framing_preview(root,key)
    dest=root/"framing-previews"/key
    review=read(args.review)
    result=direct_reframe.validate_review(m,clip,preview,review,sha(dest/"preview.json"))
    result["independent_faces"]=verify_face_review(root,m,clip,preview,review)
    write(dest/"framing-review.json",review)
    return result


def require_framing_approval(root,m,clip,preview):
    from studio import direct_reframe
    folder=root/"framing-previews"/preview["key"]
    path=folder/"framing-review.json"
    contract.require(path.is_file(),"framing_approval_required")
    review=read(path)
    result=direct_reframe.validate_review(m,clip,preview,review,sha(folder/"preview.json"))
    result["independent_faces"]=verify_face_review(root,m,clip,preview,review)
    result["review_sha256"]=sha(path)
    return result


def make_base(root,m,clip,report,music_path,encoder):
    from studio import cinematic_contract,cinematic
    args=["ffmpeg","-v","error","-nostdin","-filter_complex_threads","2"]
    graphs=[]; labels=[]
    for i,shot in enumerate(clip["shots"]):
        a,b=shot["start_frame"],shot["end_frame"]
        duration=(b-a)/30
        # Give the CFR filter a small decoding tail; exact video and audio
        # trims below own the output clock. Bound threads per input decoder.
        args+=["-threads","2","-ss",f"{a/30:.9f}","-t",f"{duration+.15:.9f}","-i",m["source"]]
        graphs.append(f"[{i}:v:0]setpts=PTS-STARTPTS,fps=30,trim=end_frame={b-a},setpts=N/30/TB,"
                      f"{crop_chain(shot)}[v{i}]")
        graphs.append(f"[{i}:a:{m['audio_ordinal']}]aresample=48000,aformat=channel_layouts=stereo,"
                      f"atrim=end_sample={(b-a)*1600},asetpts=N/SR/TB[a{i}]")
        labels.append(f"[v{i}][a{i}]")
    duration=report["duration"]
    graphs.append("".join(labels)+f"concat=n={len(labels)}:v=1:a=1[v][voice]")
    audio="[voice]"
    if music_path:
        i=len(labels); music=clip["music"]
        args+=["-threads","2","-ss",f"{music['offset']:.6f}","-t",f"{duration:.9f}","-i",music_path]
        graphs+=["[voice]asplit=2[original][side]",
                 f"[{i}:a:0]aresample=48000,aformat=channel_layouts=stereo,asetpts=N/SR/TB,"
                 f"volume={music['gain_db']:.3f}dB,afade=t=in:st=0:d=0.15,"
                 f"afade=t=out:st={duration-.4:.6f}:d=0.4[bed]",
                 "[bed][side]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=300[ducked]",
                 "[original][ducked]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[aout]"]
        audio="[aout]"
    graph=";".join(graphs)
    graph_path=root/"filter.txt"
    graph_path.write_text(graph,encoding="utf-8")
    if cinematic._ffmpeg_supports_filter_complex_script():
        args+=["-/filter_complex",graph_path]
    else:
        args+=["-filter_complex",graph]
    args+=["-map","[v]","-map",audio,"-t",f"{duration:.9f}","-c:v",encoder]
    args+=(["-preset","p4","-cq","19"] if encoder=="h264_nvenc" else ["-preset","fast","-crf","19"])
    args+=["-pix_fmt","yuv420p","-r","30","-c:a","aac","-b:a","192k","-movflags","+faststart",root/"base.mp4"]
    contract.require(os.name!="nt" or len(subprocess.list2cmdline([str(x) for x in args]))<30000,
                     "windows_command_length_reduce_shots")
    run(args)


def caption_plan(clip,words,rep,m):
    from studio import caption_display,signature_captions_v4 as sig
    mapped=contract.map_words(clip,words)
    corrections=[{**row,"provenance":{"source_audio_verified":True,"evidence":row["evidence"]}}
                 for row in clip.get("caption_corrections",[])]
    display=caption_display.apply_confirmed_corrections(mapped,corrections)
    display=caption_display.clean_words(display,language=m["language"],preserve_profanity=True)
    contract.require(clip["story_type"]!="dialogue" or bool(display),"dialogue_caption_empty")
    positions={int(k):v for k,v in clip.get("caption_positions",{}).items()}
    layouts=sig.group_layouts(display,rep["duration"])
    placement=sig.default_placement_rows(display,rep["duration"],positions=positions)
    for i,p in positions.items():
        contract.require(0<=i<len(layouts),"unknown_caption_group")
        w,h=layouts[i]["block_width"],layouts[i]["block_height"]
        contract.require(44<=p["x"]-w/2 and p["x"]+w/2<=1036 and
                         240<=p["y"]-h/2 and p["y"]+h/2<=1680,"caption_block_outside_safe_area")
    return {"words":display,"source_words":mapped,"render_policy":sig.VERSION,
            "layout_version":getattr(sig,"LAYOUT_VERSION",sig.VERSION),
            "texture_seed":sig.TEXTURE_SEED,"texture_profile":sig.DEFAULT_TEXTURE_PROFILE,
            "texture_coverage":sig.TEXTURE_COVERAGE,"texture_update_rate":sig.TEXTURE_UPDATE_RATE,
            "caption_placement":{"groups":placement},
            "language":m["language"],"semantic_acceptance":"NOT_RUN"}


def caption_proof(args):
    """Compare old MP4 with candidate native RGBA on its exact saved base.

    This is bounded decoded-frame evidence, not a new production render,
    automatic face-safe placement, or transcript/listening acceptance.
    """
    from PIL import Image, ImageDraw
    from studio import decoded_frame_evidence as decoded, signature_captions_v4 as sig
    root,m=load_workspace(args,verify=False)
    folder=revision_path(root,args.clip,args.revision)
    t=read(folder/"technical.json")
    base,old=folder/"base.mp4",folder/"result.mp4"
    contract.require(t["source_sha256"]==m["source_sha256"] and
                     sha(base)==t["base_sha256"] and sha(old)==t["output_sha256"],
                     "caption_proof_media_binding")
    timeline=folder/"captions-timeline.json"
    previous=read(folder/"caption-pixel-comparison.json")
    contract.require(previous.get("timeline_sha256")==sha(timeline),
                     "caption_proof_timeline_binding")
    data=read(timeline)
    words=data["words"]
    frames=t["frames"]; duration=t["duration"]
    contract.require(type(frames) is int and frames>0 and
                     t["fps"]==30 and abs(duration-frames/30)<.001,
                     "caption_proof_frame_clock")
    contract.require(0<len(args.times)<=decoded.MAX_FRAMES and
                     all(contract.number(x) and 0<=x<duration for x in args.times),
                     "caption_proof_sample_budget")
    indices=sorted({min(frames-1,round(x*30)) for x in args.times})
    positions={int(row["index"]):dict(row["position"])
               for row in data["caption_placement"]["groups"]}
    if args.positions:
        override=read(args.positions)
        contract.require(isinstance(override,dict),"caption_proof_positions")
        for key,p in override.items():
            contract.require(isinstance(key,str) and key.isdigit() and isinstance(p,dict) and
                             type(p.get("x")) is int and type(p.get("y")) is int,
                             "caption_proof_position")
            positions[int(key)]=p
    layouts=sig.group_layouts(words,duration)
    for i,p in positions.items():
        contract.require(0<=i<len(layouts),"unknown_caption_group")
        w,h=layouts[i]["block_width"],layouts[i]["block_height"]
        contract.require(44<=p["x"]-w/2 and p["x"]+w/2<=1036 and
                         240<=p["y"]-h/2 and p["y"]+h/2<=1680,
                         "caption_proof_block_outside_safe_area")
    renderer=sig.SignatureV4Renderer(words,duration,
        seed=int(data.get("texture_seed") or sig.TEXTURE_SEED),positions=positions,
        texture_profile=args.texture_profile)
    base_frames=decoded.read_frames(base,indices)
    old_frames=decoded.read_frames(old,indices)
    dest=root/"caption-proofs"/args.name
    contract.require(contract.ID.fullmatch(args.name) and root in dest.resolve().parents,
                     "caption_proof_id")
    dest.mkdir(parents=True,exist_ok=False)
    pages=[]
    for n in indices:
        original=Image.fromarray(base_frames[n]).convert("RGBA")
        overlay=renderer.frame_image(n/30).resize(original.size,Image.Resampling.LANCZOS)
        candidate=Image.alpha_composite(original,overlay)
        w,h=original.size
        sheet=Image.new("RGB",(w*3,h+32),"#151515")
        sheet.paste(Image.fromarray(old_frames[n]),(0,32))
        sheet.paste(original.convert("RGB"),(w,32))
        sheet.paste(candidate.convert("RGB"),(w*2,32))
        draw=ImageDraw.Draw(sheet)
        for i,label in enumerate(("Saved final MP4","Saved caption-free base","Candidate native RGBA (preview)")):
            draw.text((i*w+8,8),f"{n/30:.3f}s | {label}",fill="white")
        path=dest/f"frame-{n:05d}.png";sheet.save(path)
        bbox=overlay.getchannel("A").getbbox()
        pages.append({"file":path.name,"sha256":sha(path),"frame_index":n,
                      "time":n/30,"overlay_alpha_bounds_preview_px":list(bbox) if bbox else None})
    result={"status":"PREVIEW_ONLY","clip_id":args.clip,"revision":args.revision,
            "source_sha256":m["source_sha256"],"base_sha256":t["base_sha256"],
            "previous_output_sha256":t["output_sha256"],"timeline_sha256":sha(timeline),
            "layout_version":getattr(sig,"LAYOUT_VERSION",sig.VERSION),
            "positions":{str(k):v for k,v in sorted(positions.items())},
            "texture_profile":renderer.texture_profile,"texture_coverage":renderer.texture_coverage,
            "texture_fps":renderer.texture_fps,
            "sample_count":len(pages),"pages":pages,"directory":str(dest),
            "visual_status":"NOT_RUN","caption_semantic_status":"NOT_RUN",
            "listening_status":"NOT_RUN","production_rendered":False}
    write(dest/"proof.json",result)
    return result


def plan_captions(args):
    root,m=load_workspace(args,verify=False)
    words=words_for(root,m)
    edl=read(args.edl)
    admission=admit(root,m,edl,words,require_story_edit=False)
    for clip,rep in zip(edl["clips"],admission["clips"]):
        if clip["id"]==args.clip:
            return caption_plan(clip,words,rep,m)
    raise ValueError("clip_not_in_edl")


def recheck(args):
    """Bounded alternate ASR evidence, not an automatic caption rewrite."""
    root,m=load_workspace(args)
    words=words_for(root,m)
    a,b=args.start,args.end
    contract.require(0<=a<b<=m["duration"] and b-a<=20,"recheck_budget")
    from studio import fetch_model,transcribe
    import numpy as np
    contract.require(fetch_model.known(m["language"]) and transcribe.model_ready(m["language"]),
                     "local_asr_model_missing_no_download")
    transcribe.REMOTE=""
    dest=root/"rechecks"/args.name
    contract.require(contract.ID.fullmatch(args.name) and root in dest.resolve().parents,"recheck_id")
    dest.mkdir(parents=True,exist_ok=False)
    wav=dest/"source.wav"
    run(["ffmpeg","-v","error","-ss",f"{a:.6f}","-i",m["source"],"-t",f"{b-a:.6f}",
         "-map",f"0:a:{m['audio_ordinal']}","-vn","-ac","1","-ar","16000",wav],timeout=120)
    import wave
    with wave.open(str(wav),"rb") as stream:
        samples=np.frombuffer(stream.readframes(stream.getnframes()),dtype="<i2")
    alternative=transcribe.transcribe(samples,lang=m["language"])
    result={"source_sha256":m["source_sha256"],"speech_digest":contract.digest(words),
            "audio_sha256":sha(wav),"start":a,"end":b,"model":transcribe.model_provenance(m["language"]),
            "canonical_words":[w for w in words if w["s"]<b and w["e"]>a],
            "alternate_words":[{**w,"s":round(a+w["s"],3),"e":round(min(b,a+w["e"]),3)}
                               for w in alternative if a+w["s"]<b],
            "status":"REVIEW_REQUIRED","listening_status":"NOT_RUN","automatic_rewrites":0}
    write(dest/"recheck.json",result)
    return result


def speech_audit(args):
    """Re-decode only retained source audio using distinct context/mix passes."""
    from studio import speech_quality as quality, fetch_model, transcribe
    import numpy as np
    import wave
    root,m=load_workspace(args)
    words=words_for(root,m);edl=read(args.edl);admit(root,m,edl,words,require_story_edit=False)
    clip=next((c for c in edl["clips"] if c["id"]==args.clip),None)
    contract.require(clip is not None,"clip_not_in_edl")
    contract.require(fetch_model.known(m["language"]) and transcribe.model_ready(m["language"]),
                     "local_asr_model_missing_no_download")
    transcribe.REMOTE=""
    tracks=[s for s in probe(m["source"])["streams"] if s["codec_type"]=="audio"]
    layout=str(tracks[m["audio_ordinal"]].get("channel_layout") or "")
    # Use FC only for layouts known to carry it. Stereo/unknown layouts get
    # a bandwidth-limited downmix, never an assumed channel index.
    center_layouts={"3.0","3.0(back)","4.0","5.0","5.0(side)","5.1","5.1(side)",
                    "6.1","7.0","7.1","7.1(wide)","7.1(wide-side)"}
    second_filter=("pan=mono|c0=FC,highpass=f=90,lowpass=f=6500"
                   if layout in center_layouts else "highpass=f=90,lowpass=f=6500")
    passes=[("downmix_context",None),
            ("center_context" if layout in center_layouts else "speech_band_context",second_filter)]
    windows=quality.plan_windows(clip,words,m["duration"])
    dest=root/"speech-audits"/args.name
    contract.require(contract.ID.fullmatch(args.name) and root in dest.resolve().parents,"speech_audit_id")
    dest.mkdir(parents=True,exist_ok=False)
    source_digest=contract.digest(words)
    results=[]
    for i,window in enumerate(windows):
        a,b=window["start"],window["end"]
        hypotheses=[];evidence=[]
        for j,((mode,af),context) in enumerate(zip(passes,window["contexts"])):
            left,right=context["start"],context["end"]
            wav=dest/f"window-{i:02d}-pass-{j+1}.wav"
            cmd=["ffmpeg","-v","error","-nostdin","-ss",f"{left:.6f}","-i",m["source"],
                 "-t",f"{right-left:.6f}","-map",f"0:a:{m['audio_ordinal']}","-vn"]
            if af:
                cmd+=["-af",af]
            run(cmd+["-ac","1","-ar","16000","-c:a","pcm_s16le",wav],timeout=120)
            with wave.open(str(wav),"rb") as stream:
                contract.require(stream.getnchannels()==1 and stream.getframerate()==16000 and
                                 stream.getsampwidth()==2,"speech_audit_audio_format")
                samples=np.frombuffer(stream.readframes(stream.getnframes()),dtype="<i2")
            actual_seconds=len(samples)/16000
            contract.require(actual_seconds>0 and abs(actual_seconds-(right-left))<=.1,
                             "speech_audit_audio_duration")
            raw=transcribe.transcribe(samples,lang=m["language"])
            alternative=[{**w,"s":round(left+w["s"],3),"e":round(min(right,left+w["e"]),3)}
                         for w in raw if 0<=w["s"]<w["e"] and left+w["s"]<right]
            hypotheses.append(quality.select_core(alternative,a,b))
            evidence.append({"mode":mode,"filter":af,"context_start":left,"context_end":right,
                             "audio":wav.name,"audio_sha256":sha(wav),"decoded_seconds":actual_seconds})
        row=quality.compare_window(quality.select_core(words,a,b),*hypotheses)
        row.update(window=window,passes=evidence)
        write(dest/f"window-{i:02d}.json",row)
        results.append(row)
        print(f"Speech audit {i+1}/{len(windows)}: {row['status']}",file=sys.stderr,flush=True)
    contract.require(sha(m["source"])==m["source_sha256"] and contract.digest(words_for(root,m))==source_digest,
                     "speech_audit_source_or_index_changed")
    result={"version":quality.VERSION,"status":"REVIEW_REQUIRED","source_sha256":m["source_sha256"],
            "speech_digest":source_digest,"edl_digest":contract.digest(edl),"clip_id":clip["id"],
            "audio_ordinal":m["audio_ordinal"],"channel_layout":layout,
            "model":transcribe.model_provenance(m["language"]),"windows":results,
            "windows_review_required":sum(r["status"]!="AGREEMENT_NOT_VERIFIED" for r in results),
            "decoded_seconds":round(sum(p["decoded_seconds"] for r in results for p in r["passes"]),3),
            "listening_status":"NOT_RUN","automatic_rewrites":0,"new_paid_provider_calls":0}
    write(dest/"speech-audit.json",result)
    return result


def independent_speech(args):
    """Verify selected existing speech-audit WAVs with an optional local model."""
    from studio import independent_asr as verifier, speech_quality as quality
    import wave
    root,m=load_workspace(args)
    words=words_for(root,m)
    audit_dir=root/"speech-audits"/args.audit
    contract.require(contract.ID.fullmatch(args.audit) and root in audit_dir.resolve().parents,
                     "independent_audit_id")
    audit_path=audit_dir/"speech-audit.json"
    audit=read(audit_path)
    audit_sha=sha(audit_path)
    contract.require(audit.get("version")==quality.VERSION and
                     audit["source_sha256"]==m["source_sha256"] and
                     audit["speech_digest"]==contract.digest(words) and
                     audit["audio_ordinal"]==m["audio_ordinal"],"independent_audit_binding")
    rows=audit["windows"]
    indices=args.windows if args.windows is not None else [
        i for i,r in enumerate(rows) if r["status"]!="AGREEMENT_NOT_VERIFIED"]
    contract.require(bool(indices) and len(indices)==len(set(indices)) and
                     len(indices)<=verifier.MAX_WINDOWS and all(0<=i<len(rows) for i in indices),
                     "independent_window_selection")
    selected=[];seconds=0.
    for i in indices:
        row=rows[i]; w=row["window"]; a,b=w["start"],w["end"]
        contract.require(0<=a<b<=m["duration"] and b-a<=12.001,"independent_core_interval")
        contract.require(row["canonical_words"]==quality.select_core(words,a,b),
                         "independent_canonical_binding")
        # Use the original downmix as primary independent view; filtered
        # channel hypotheses from Parakeet remain available for comparison.
        p=row["passes"][0]; l,r=p["context_start"],p["context_end"]
        wav=audit_dir/p["audio"]
        contract.require(wav.resolve().parent==audit_dir.resolve() and
                         p["mode"]=="downmix_context" and 0<=l<=a<b<=r<=m["duration"] and
                         r-l<=18 and sha(wav)==p["audio_sha256"],"independent_audio_binding")
        with wave.open(str(wav),"rb") as stream:
            duration=stream.getnframes()/stream.getframerate()
            contract.require(stream.getnchannels()==1 and stream.getframerate()==16000 and
                             stream.getsampwidth()==2 and abs(duration-(r-l))<=.1,
                             "independent_audio_format")
        seconds+=duration
        selected.append((i,row,wav,l,r))
    contract.require(seconds<=verifier.MAX_SECONDS,"independent_decode_budget")
    refs={}
    if args.reference:
        reference=read(args.reference)
        contract.require(reference["audit_sha256"]==audit_sha,"independent_reference_binding")
        for item in reference["windows"]:
            i=item["index"]
            contract.require(type(i) is int and i in indices and i not in refs and
                             item.get("human_listened") is True and isinstance(item.get("text"),str) and
                             bool(item.get("evidence")),"independent_reference_unverified")
            refs[i]=item["text"]
    dest=root/"independent-speech"/args.name
    contract.require(contract.ID.fullmatch(args.name) and root in dest.resolve().parents and
                     not dest.exists(),"independent_output_id")
    language={"rus":"ru","eng":"en"}.get(m["language"],m["language"])
    load_started=time.perf_counter()
    model,metadata=verifier.load_model(args.model_dir,args.device)
    model_load_seconds=time.perf_counter()-load_started
    dest.mkdir(parents=True,exist_ok=False)
    results=[];metrics={k:[] for k in ("canonical","pass_1","pass_2","whisper")}
    inference_started=time.perf_counter()
    for i,row,wav,l,r in selected:
        a,b=row["window"]["start"],row["window"]["end"]
        alternative=quality.select_core(verifier.recognize(model,wav,language,l,r),a,b)
        hypotheses={"canonical":row["canonical_words"],"pass_1":row["pass_1_words"],
                    "pass_2":row["pass_2_words"],"whisper":alternative}
        result={"index":i,"start":a,"end":b,"audio_sha256":sha(wav),"hypotheses":hypotheses,
                "differences":quality.differences(hypotheses["canonical"],alternative),
                "status":"REVIEW_REQUIRED","automatic_rewrites":0}
        if i in refs:
            result["reference_scores"]={k:verifier.score(refs[i]," ".join(w["w"] for w in v))
                                         for k,v in hypotheses.items()}
            for k,v in result["reference_scores"].items():
                metrics[k].append(v)
        write(dest/f"window-{i:02d}.json",result)
        results.append(result)
    inference_seconds=time.perf_counter()-inference_started
    contract.require(sha(audit_path)==audit_sha and sha(m["source"])==m["source_sha256"] and
                     contract.digest(words_for(root,m))==audit["speech_digest"],
                     "independent_source_or_audit_changed")
    report={"version":verifier.VERSION,"status":"REVIEW_REQUIRED","audit_sha256":audit_sha,
            "source_sha256":m["source_sha256"],"speech_digest":audit["speech_digest"],
            "edl_digest":audit["edl_digest"],"clip_id":audit["clip_id"],"model":metadata,
            "decoded_seconds":round(seconds,3),"windows":results,
            "performance":{"model_load_seconds":round(model_load_seconds,3),
                           "inference_seconds":round(inference_seconds,3),
                           "inference_rtf":round(inference_seconds/seconds,6) if seconds else None},
            "reference_window_count":len(refs),"reference_status":"USER_ATTESTED" if refs else "NOT_RUN",
            "metrics":{k:verifier.aggregate(v) for k,v in metrics.items()} if refs else None,
            "listening_status":"NOT_RUN","semantic_acceptance":"NOT_RUN","automatic_rewrites":0}
    write(dest/"report.json",report)
    return report


def reference_inputs(args):
    from studio import independent_asr, speech_quality
    root,m=load_workspace(args,verify=False)
    words=words_for(root,m)
    contract.require(contract.ID.fullmatch(args.audit) and contract.ID.fullmatch(args.independent),
                     "reference_artifact_id")
    audit_dir=root/"speech-audits"/args.audit
    report_dir=root/"independent-speech"/args.independent
    contract.require(root in audit_dir.resolve().parents and root in report_dir.resolve().parents,
                     "reference_artifact_path")
    audit_path=audit_dir/"speech-audit.json"; report_path=report_dir/"report.json"
    audit=read(audit_path);report=read(report_path)
    audit_sha=sha(audit_path);report_sha=sha(report_path)
    contract.require(report.get("version")==independent_asr.VERSION and
                     audit.get("version")==speech_quality.VERSION and
                     report["audit_sha256"]==audit_sha and
                     report["source_sha256"]==audit["source_sha256"]==m["source_sha256"] and
                     report["speech_digest"]==audit["speech_digest"]==contract.digest(words) and
                     report["edl_digest"]==audit["edl_digest"] and
                     report["clip_id"]==audit["clip_id"] and
                     audit["audio_ordinal"]==m["audio_ordinal"],"reference_source_binding")
    return root,audit_dir,audit,report,audit_sha,report_sha


def speech_reference_pack(args):
    from studio import speech_reference as reference
    root,audit_dir,audit,report,audit_sha,report_sha=reference_inputs(args)
    rows=reference.select_rows(report,args.windows)
    pending=[]
    for row in rows:
        i=row["index"];original=audit["windows"][i];p=original["passes"][0]
        a,b=row["start"],row["end"];l,r=p["context_start"],p["context_end"]
        wav=audit_dir/p["audio"]
        contract.require(a==original["window"]["start"] and b==original["window"]["end"] and
                         0<=l<=a<b<=r and b-a<=12.001 and r-l<=18 and
                         p["mode"]=="downmix_context" and
                         wav.resolve().parent==audit_dir.resolve() and
                         sha(wav)==p["audio_sha256"]==row["audio_sha256"],
                         "reference_audio_binding")
        pending.append((i,a,b,l,wav,row["audio_sha256"]))
    dest=root/"speech-references"/args.name
    contract.require(contract.ID.fullmatch(args.name) and root in dest.resolve().parents,
                     "reference_pack_id")
    dest.mkdir(parents=True,exist_ok=False)
    pages=[]
    for i,a,b,l,wav,digest in pending:
        context=f"window-{i:02d}-context.wav";core=f"window-{i:02d}-core.wav"
        shutil.copyfile(wav,dest/context)
        contract.require(sha(dest/context)==digest,"reference_context_copy_changed")
        seconds=reference.crop_core(dest/context,dest/core,l,a,b)
        pages.append({"index":i,"start":a,"end":b,"audio_sha256":digest,
                      "context_file":context,"core_file":core,
                      "core_sha256":sha(dest/core),"core_seconds":seconds})
    manifest={"version":reference.VERSION,"status":"AWAITING_HUMAN_REFERENCE",
              "report_sha256":report_sha,"audit_sha256":audit_sha,"clip_id":report["clip_id"],
              "windows":pages,"listening_status":"NOT_RUN","automatic_rewrites":0}
    write(dest/"manifest.json",manifest)
    (dest/"review.html").write_text(reference.review_html(manifest),encoding="utf-8")
    return {**manifest,"review_page":str(dest/"review.html")}


def speech_reference_score(args):
    from studio import speech_reference as reference
    root,_,_,report,audit_sha,report_sha=reference_inputs(args)
    result=reference.score_saved(report,read(args.reference),report_sha,audit_sha)
    dest=root/"speech-reference-scores"/args.name
    contract.require(contract.ID.fullmatch(args.name) and root in dest.resolve().parents,
                     "reference_score_id")
    dest.mkdir(parents=True,exist_ok=False)
    result["reference_sha256"]=sha(args.reference)
    write(dest/"score.json",result)
    return result


def check_other_renders(root,edl,target_id):
    # Prevent a new revision from overlapping the actual latest accepted or
    # blocked draft of another clip through an inconsistent revised batch EDL.
    clips={c["id"]:c for c in edl["clips"]}
    for other in (root/"renders").glob("*"):
        if not other.is_dir() or other.name==target_id:
            continue
        candidates=[p for p in other.glob("r*") if (p/"technical.json").is_file()]
        if not candidates:
            continue
        latest=max(candidates,key=lambda p:p.name)
        contract.require(other.name in clips and
                         contract.digest(read(latest/"clip.json"))==contract.digest(clips[other.name]),
                         "edl_other_clip_does_not_match_existing_draft")


def render(args):
    root,m=load_workspace(args)
    words=words_for(root,m)
    edl=read(args.edl)
    admission=admit(root,m,edl,words)
    selected=[(clip,rep) for clip,rep in zip(edl["clips"],admission["clips"])
              if not args.clip or clip["id"]==args.clip]
    contract.require(bool(selected),"clip_not_in_edl")
    contract.require(args.revision==0 or bool(args.clip),"repair_one_clip_at_a_time")
    from studio import cinematic
    # Fail before creating any revision folder or encoding video. Absence of
    # eligible music must be surfaced, not silently converted to No Music.
    music_inputs={}
    for clip,rep in selected:
        contract.require(clip.get("music") is not None or getattr(args,"allow_no_music",False),
                         "music_required_explicit_user_opt_out:"+clip["id"])
        music_inputs[clip["id"]]=local_music(clip,rep["duration"])
    results=[]
    for clip,rep in selected:
        started=time.monotonic()
        folder=revision_path(root,clip["id"],args.revision)
        check_other_renders(root,edl,clip["id"])
        captions,_,key=preview_inputs(root,m,clip,words,rep)
        preview=verify_framing_preview(root,key)
        framing_approval=require_framing_approval(root,m,clip,preview)
        if args.revision:
            prior=revision_path(root,clip["id"],args.revision-1)
            previous=read(prior/"review-result.json")
            contract.require(previous["status"]=="BLOCKED" and previous.get("defects") and
                             previous["output_sha256"]==sha(prior/"result.mp4"),"repair_requires_current_defects")
            contract.require(contract.digest(clip)!=contract.digest(read(prior/"clip.json")),
                             "repair_edl_unchanged")
        # Keep each revision, including failed attempts. Never overwrite MP4.
        folder.mkdir(parents=True,exist_ok=False)
        write(folder/"clip.json",clip);write(folder/"edl.json",edl);write(folder/"admission.json",rep)
        metadata=clip.get("publication") or {}
        write(folder/"publication-draft.json",{"title":clip["title"],
              "description":metadata.get("description",""),"tags":metadata.get("tags",[]),
              "metadata_status":"DRAFT" if metadata else "INCOMPLETE",
              "rights_status":"NOT_RUN","publication_status":"NOT_RUN"})
        write(folder/"framing-preview-reference.json",preview)
        write(folder/"framing-approval-reference.json",framing_approval)
        display=captions["words"]
        timeline=folder/"captions-timeline.json"
        write(timeline,captions)
        music_path,music=music_inputs[clip["id"]]
        make_base(folder,m,clip,rep,music_path,args.encoder)
        base=folder/"base.mp4"
        base_measure=measure_video(base,rep["frames"])
        result=folder/"result.mp4"
        if display:
            layer=cinematic._render_signature_v4_layer(base,result,{"total_duration":rep["duration"],
                    "semantic_timeline":{"total_frames":rep["frames"]}},timeline)
            pixels=cinematic._compare_caption_frames(result,base,timeline,position="signature",
                    native_duration=rep["duration"],native_frame_count=rep["frames"],native_fps=30)
        else:
            shutil.copyfile(base,result);layer=None;pixels={"status":"NOT_APPLICABLE"}
        write(folder/"caption-pixel-comparison.json",pixels)
        measured=measure_video(result,rep["frames"])
        contract.require(sha(m["source"])==m["source_sha256"],"source_changed_during_render")
        if music_path:
            contract.require(sha(music_path)==music["sha256"],"music_changed_during_render")
        from studio import direct_finishing
        technical={"story_edit":rep["story_edit"],"framing_approval":framing_approval,
                   "visual_finish":[{**direct_finishing.report(shot),
                       "punch_zoom":shot.get("punch_zoom",1.0),
                       "punch_zoom_reason":shot.get("punch_zoom_reason")} for shot in clip["shots"]],
                   "music_selection_status":"ELIGIBLE_LIBRARY_TRACK" if music_path else "EXPLICIT_NO_MUSIC",
                   "technical_status":"PASS" if pixels["status"] in
                   (("PASS",) if display else ("NOT_APPLICABLE",)) else "BLOCKED",
                   **measured,"output_sha256":sha(result),"base_sha256":sha(base),
                   "edl_digest":admission["edl_digest"],"source_sha256":m["source_sha256"],
                   "caption_pixel_status":pixels["status"],"base_measurement":base_measure,
                   "caption_layer":layer,"music":music,"base_encoder":args.encoder,
                   "final_encoder":"libx264" if display else args.encoder,
                   "elapsed_seconds":round(time.monotonic()-started,3),
                   "visual_status":"NOT_RUN","editorial_status":"NOT_RUN","listening_status":"NOT_RUN",
                   "rights_status":"NOT_RUN","publication_status":"NOT_RUN","new_paid_provider_calls":0}
        write(folder/"technical.json",technical)
        results.append({"clip":clip["id"],"revision":args.revision,"output":str(result),**technical})
    return {"status":"DRAFTS_RENDERED" if all(x["technical_status"]=="PASS" for x in results) else "BLOCKED",
            "clips":results}


def review_inspections(root,answer,actual,duration):
    ids=answer.get("inspection_ids",[])
    contract.require(isinstance(ids,list) and len(ids)<=24 and
                     all(isinstance(i,str) and contract.ID.fullmatch(i) for i in ids),
                     "review_inspection_ids")
    ranges=[]
    for name in set(ids):
        folder=root/"inspection"/name
        contract.require(root in folder.resolve().parents,"inspection_path_escape")
        row=read(folder/"inspection.json")
        contract.require(row.get("media_sha256")==actual and row.get("time_space")=="output" and
                         row.get("contact_sha256")==sha(folder/"contact.jpg") and
                         row.get("audio_sha256")==sha(folder/"audio.wav"),"inspection_binding_mismatch")
        a,b=row.get("start"),row.get("end")
        contract.require(contract.number(a) and contract.number(b) and
                         0<=a<b<=duration+.001,"inspection_interval")
        ranges.append((a,b))
    merged=[]
    for a,b in sorted(ranges):
        if merged and a<=merged[-1][1]+.01:
            merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:
            merged.append((a,b))
    complete=len(merged)==1 and merged[0][0]<=.01 and merged[0][1]>=duration-.01
    return {"status":"COMPLETE" if complete else "INCOMPLETE","intervals":merged,
            "inspection_ids":sorted(set(ids)),"visual_or_listening_proof":False}


def review(args):
    root,m=load_workspace(args,verify=False)
    folder=revision_path(root,args.clip,args.revision)
    t=read(folder/"technical.json")
    actual=sha(folder/"result.mp4")
    contract.require(t["output_sha256"]==actual and t["source_sha256"]==m["source_sha256"],"technical_report_binding")
    answer=read(args.review)
    result=contract.validate_review(actual,t["duration"],t["technical_status"],answer)
    coverage=review_inspections(root,answer,actual,t["duration"])
    result["inspection_coverage"]=coverage
    if result["status"]=="REVIEW_ACCEPTED" and coverage["status"]!="COMPLETE":
        result.update(status="BLOCKED",reason="output_inspection_coverage_incomplete")
    # A missing listening review may be completed later without rerendering.
    # Preserve the full history and atomically replace only the latest pointer.
    reviews=folder/"reviews"
    reviews.mkdir(exist_ok=True)
    sequence=1+len(list(reviews.glob("review-*.json")))
    result["reviewer_mode"]=answer.get("reviewer_mode","self_review")
    contract.require(result["reviewer_mode"] in ("self_review","independent_agent","human"),
                     "invalid_reviewer_mode")
    write(reviews/f"review-{sequence:04d}.json",{"answer":answer,"result":result})
    from studio import speech_index
    speech_index.atomic_write(folder/"review-result.json",result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    def command(name,fn):
        q=sub.add_parser(name);q.add_argument("--workspace",required=True);q.set_defaults(fn=fn);return q
    q=command("init",initialize)
    q.add_argument("--source",required=True);q.add_argument("--audio-ordinal",type=int,required=True)
    q.add_argument("--language",required=True);q.add_argument("--count",type=int,choices=range(1,7),default=5)
    q=command("index",index_source);q.add_argument("--reuse");q.add_argument("--coverage")
    command("scenes",scenes)
    command("status",status)
    command("music-catalog",music_catalog)
    q=command("recheck",recheck);q.add_argument("--name",required=True);q.add_argument("--start",type=float,required=True)
    q.add_argument("--end",type=float,required=True)
    q=command("speech-audit",speech_audit);q.add_argument("--edl",required=True)
    q.add_argument("--clip",required=True);q.add_argument("--name",required=True)
    q=command("independent-speech",independent_speech)
    q.add_argument("--audit",required=True);q.add_argument("--name",required=True)
    q.add_argument("--model-dir",required=True);q.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    q.add_argument("--windows",nargs="+",type=int);q.add_argument("--reference")
    q=command("speech-reference-pack",speech_reference_pack)
    q.add_argument("--audit",required=True);q.add_argument("--independent",required=True)
    q.add_argument("--name",required=True);q.add_argument("--windows",nargs="+",type=int)
    q=command("speech-reference-score",speech_reference_score)
    q.add_argument("--audit",required=True);q.add_argument("--independent",required=True)
    q.add_argument("--name",required=True);q.add_argument("--reference",required=True)
    q=command("caption-plan",plan_captions);q.add_argument("--edl",required=True);q.add_argument("--clip",required=True)
    q=command("music-rhythm",music_rhythm);q.add_argument("--edl",required=True)
    q.add_argument("--clip",required=True);q.add_argument("--name",required=True)
    q=command("editor-preview",editor_preview);q.add_argument("--plan",required=True)
    q.add_argument("--name",required=True);q.add_argument("--step",type=int,choices=(3,6,15,30),default=15)
    q=command("framing-preview",framing_preview);q.add_argument("--edl",required=True);q.add_argument("--clip",required=True)
    q=command("face-evidence",face_evidence);q.add_argument("--edl",required=True);q.add_argument("--clip",required=True)
    q=command("face-trajectory",face_trajectory);q.add_argument("--edl",required=True)
    q.add_argument("--clip",required=True);q.add_argument("--name",required=True);q.add_argument("--selection")
    q=command("face-associate",face_associate);q.add_argument("--edl",required=True)
    q.add_argument("--clip",required=True);q.add_argument("--name",required=True);q.add_argument("--anchors",required=True)
    q=command("framing-approve",framing_approve);q.add_argument("--edl",required=True);q.add_argument("--clip",required=True);q.add_argument("--review",required=True)
    q=command("caption-proof",caption_proof);q.add_argument("--clip",required=True)
    q.add_argument("--revision",type=int,default=2);q.add_argument("--name",required=True)
    q.add_argument("--times",nargs="+",type=float,required=True);q.add_argument("--positions")
    q.add_argument("--texture-profile",choices=("control","moderate","light","light_slow"),default="light_slow")
    q=command("catalog",catalog);q.add_argument("--start",type=float,required=True);q.add_argument("--end",type=float,required=True)
    q=command("inspect",inspect_media);q.add_argument("--name",required=True);q.add_argument("--start",type=float,required=True)
    q.add_argument("--end",type=float,required=True);q.add_argument("--frames",type=int,default=12)
    q.add_argument("--clip");q.add_argument("--revision",type=int,default=0)
    def validate(args):
        root,m=load_workspace(args)
        return admit(root,m,read(args.edl),words_for(root,m))
    q=command("validate",validate);q.add_argument("--edl",required=True)
    q=command("render",render);q.add_argument("--edl",required=True);q.add_argument("--clip")
    q.add_argument("--allow-no-music",action="store_true",help="Only with explicit user approval; never an automatic fallback")
    q.add_argument("--revision",type=int,default=0);q.add_argument("--encoder",choices=("libx264","h264_nvenc"),default="libx264")
    q=command("review",review);q.add_argument("--clip",required=True);q.add_argument("--revision",type=int,default=0)
    q.add_argument("--review",required=True)
    args=p.parse_args(argv)
    try:
        result=args.fn(args)
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
        return 2 if result.get("status")=="BLOCKED" else 0
    except (ValueError,RuntimeError,OSError,KeyError,TypeError,subprocess.SubprocessError) as exc:
        print(json.dumps({"status":"BLOCKED","reason":str(exc)},ensure_ascii=False),file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
