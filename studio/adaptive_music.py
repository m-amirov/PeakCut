"""Measured soundtrack alignment helpers; never move video or dialogue."""
import math

VERSION = "adaptive-music-intelligence-v1.1"


def finite(value):
    try:
        v=float(value)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError,OverflowError):
        return None


def target_for_plan(plan, duration):
    """Use actual editorial payoff/climax if present, not a fixed cut ratio."""
    candidates=[]
    priority={"payoff":3,"climax":2,"resolution":1}
    for seg in (plan or {}).get("segments",[]):
        role=seg.get("visual_role")
        start=finite(seg.get("timeline_in"))
        if role in priority and start is not None and 0 <= start < duration:
            candidates.append((-priority[role],start,role))
    if candidates:
        _,start,role=min(candidates)
        return start,role
    return duration*.70,"heuristic_70_percent"


def alignment(analysis, duration, *, plan=None, delay=0., tolerance=.05, require_full_window=False):
    duration=finite(duration)
    track=finite((analysis or {}).get("duration"))
    peak=finite((((analysis or {}).get("structure") or {}).get("climax") or {}).get("peak_time"))
    if duration is None or track is None or peak is None or duration<=0 or track<=0 or not 0<=peak<=track:
        return {"status":"NOT_AVAILABLE","reason":"climax_measurement_invalid"}
    delay=max(0.,min(duration,finite(delay) or 0.))
    content=duration-delay
    if content<=0 or track+tolerance<content:
        return {"status":"NOT_AVAILABLE","reason":"insufficient_music_content"}
    target,role=target_for_plan(plan,duration)
    audible_target=max(delay,target)
    window=duration if require_full_window else content
    if track+tolerance<window:
        return {"status":"NOT_AVAILABLE","reason":"insufficient_music_content"}
    offset=max(0.,min(max(0.,track-window-tolerance),peak-(audible_target-delay)))
    offset=round(offset,3)
    actual=peak-offset+delay
    error=actual-target
    return {"status":"MEASURED_HEURISTIC","track_climax_time":round(peak,3),
            "target_montage_time":round(target,3),"target_role":role,"music_start_offset":offset,
            "music_delay":round(delay,3),"music_content_duration":round(content,3),
            "target_before_music_start":target<delay,
            "actual_peak_timeline":round(actual,3),"alignment_error_seconds":round(error,3),
            "peak_in_music_window":delay<=actual<=duration,
            "method":"energy_structure_climax_to_editorial_target","speed":1.0,"pitch_shift":0.0}


def marker_alignment(marker,timeline,offset,delay=0.,fps=30):
    """An observed marker is not a proven beat; report actual offset error."""
    values=[finite(v) for v in (marker,timeline,offset,delay)]
    if any(v is None for v in values):
        return None
    marker,timeline,offset,delay=values
    if timeline<delay or marker<offset:
        return None
    return round((timeline-(marker-offset+delay))*fps,3)
