"""Bounded local audio-onset evidence and music-offset suggestions.

An onset is not necessarily a musical beat. Never retime source dialogue,
invent beat grids, or infer listening/creative acceptance from alignment.
"""
from __future__ import annotations

import math

VERSION = "direct-music-rhythm-v1"
RATE = 16000
HOP = 160
FFT = 512
MAX_SECONDS = 70
MATCH_SECONDS = .10


def onsets(samples):
    import numpy as np
    x=np.asarray(samples,dtype=np.float32)
    if x.ndim!=1 or len(x)>MAX_SECONDS*RATE or not np.isfinite(x).all():
        raise ValueError("rhythm_audio_budget_or_format")
    if len(x)<FFT+HOP*3 or float(np.max(np.abs(x)))<1e-5:
        return []
    windows=np.lib.stride_tricks.sliding_window_view(x,FFT)[::HOP]
    spectrum=np.log1p(100*np.abs(np.fft.rfft(windows*np.hanning(FFT),axis=1))/FFT)
    flux=np.maximum(0,np.diff(spectrum,axis=0)).mean(axis=1)
    if not len(flux) or float(flux.max())<1e-5:
        return []
    threshold=max(float(np.quantile(flux,.85)),float(np.median(flux))*2,1e-5)
    peaks=[i for i in range(1,len(flux)-1)
           if flux[i]>=threshold and flux[i]>flux[i-1] and flux[i]>=flux[i+1]]
    selected=[]
    for i in sorted(peaks,key=lambda i:(-float(flux[i]),i)):
        if all(abs(i-j)>=12 for j in selected):
            selected.append(i)
    return [{"seconds":round(((i+1)*HOP+FFT/2)/RATE,4),
             "strength":round(float(flux[i]),6)} for i in sorted(selected)]


def cut_times(clip):
    result=[];cursor=0
    shots=clip["shots"]
    for i,shot in enumerate(shots[:-1]):
        cursor+=shot["end_frame"]-shot["start_frame"]
        gap=shots[i+1]["start_frame"]-shot["end_frame"]
        # Adjacent source camera cuts and actual edit joins are distinguishable.
        result.append({"seconds":cursor/30,"kind":"episode_join" if gap>=240 else
                       "edit_join" if gap>0 else "source_cut"})
    return result


def compare_offsets(cuts,markers,offset,track_duration,duration):
    if not all(type(v) in (float,int) and math.isfinite(v) for v in
               (offset,track_duration,duration)) or not 0<=offset<=track_duration-duration+.001:
        raise ValueError("rhythm_offset_range")
    offsets={round(offset,6)}
    for k in range(-120,121):
        candidate=round(offset+k/30,6)
        if 0<=candidate<=track_duration-duration+1e-7:
            offsets.add(candidate)
    points=sorted(m["seconds"] for m in markers)
    def score(value):
        import bisect
        hits=[];total=0;distance=0.
        for cut in cuts:
            at=value+cut["seconds"]
            i=bisect.bisect_left(points,at)
            nearby=[points[j] for j in (i-1,i) if 0<=j<len(points)
                    and value<=points[j]<=value+duration]
            nearest=min(nearby,key=lambda p:abs(p-at)) if nearby else None
            delta=abs(nearest-at) if nearest is not None else None
            weight=3 if cut["kind"]=="episode_join" else 2 if cut["kind"]=="edit_join" else 1
            if delta is not None and delta<=MATCH_SECONDS:
                total+=weight
            distance+=weight*min(.5,delta if delta is not None else .5)
            hits.append({**cut,"track_seconds":round(at,6),"nearest_onset":nearest,
                         "error_seconds":round(delta,6) if delta is not None else None})
        return {"offset":value,"weighted_matches":total,"weighted_error":round(distance,6),
                "cuts":hits}
    baseline=score(offset)
    best=sorted((score(v) for v in offsets),key=lambda x:(
        -x["weighted_matches"],x["weighted_error"],abs(x["offset"]-offset),x["offset"]))[:5]
    return {"version":VERSION,"status":"ONSET_OFFSET_CANDIDATES" if points and cuts else "INSUFFICIENT_MARKERS",
            "baseline":baseline,"candidates":best,"marker_count":len(points),
            "match_seconds":MATCH_SECONDS,"automatic_edl_changes":0,
            "beat_grid_status":"NOT_PROVEN","listening_status":"NOT_RUN",
            "artistic_acceptance":"NOT_RUN"}
