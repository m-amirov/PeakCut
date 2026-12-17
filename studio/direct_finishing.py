"""Bounded visual finishing for Direct EDL, shared by preview and render.

Effects run after the original-coordinate crop and before native captions.
Mirror is a deliberate editorial choice, not a copyright clearance mechanism.
"""
from __future__ import annotations

from . import cinematic_finishing as finishing

VERSION = "direct-visual-finishing-v1"
DEFAULT = {"preset":"natural_cinematic","intensity":35,"sharpen":.18,
           "vignette":False,"grain":False,"mirror":False}


def settings(shot):
    raw=shot.get("visual_finish",{})
    if not isinstance(raw,dict) or set(raw)-set(DEFAULT)-{"mirror_reason","mirror_review"}:
        raise ValueError("visual_finish_fields")
    s={**DEFAULT,**raw}
    if s["preset"] not in finishing.VISUAL_PRESETS:
        raise ValueError("visual_finish_preset")
    if type(s["intensity"]) is not int or not 0<=s["intensity"]<=65:
        raise ValueError("visual_finish_intensity")
    if type(s["sharpen"]) not in (int,float) or not 0<=s["sharpen"]<=.4:
        raise ValueError("visual_finish_sharpen")
    if any(type(s[k]) is not bool for k in ("vignette","grain","mirror")):
        raise ValueError("visual_finish_boolean")
    if s["preset"]=="off":
        if raw.get("sharpen",0)!=0 or s["vignette"] or s["grain"]:
            raise ValueError("visual_finish_off_conflict")
        s["sharpen"]=0
    if s["mirror"]:
        reason=s.get("mirror_reason")
        review=s.get("mirror_review")
        if not isinstance(reason,str) or not reason.strip() or not isinstance(review,dict) or any(
                review.get(k) is not True for k in ("source_text_clear","screen_direction_safe",
                                                   "character_continuity_safe","asymmetric_details_safe")):
            raise ValueError("mirror_requires_editorial_review")
    return s


def filters(shot):
    s=settings(shot)
    chain=[]
    if s["mirror"]:
        chain.append("hflip")
    if s["preset"]!="off":
        opts=finishing.normalize_visual_options({
            "visual_preset":s["preset"],"effects_intensity_percent":s["intensity"],
            "effect_color_grading":True,"effect_vignette":s["vignette"],
            "effect_film_grain":s["grain"],"effect_micro_zoom":False,
            "effect_music_accents":False,"effect_transitions":False})
        contrast,saturation,brightness=finishing.visual_grade(opts)
        if s["intensity"]:
            chain.append(f"eq=contrast={contrast:.6f}:saturation={saturation:.6f}:brightness={brightness:.6f}")
        if s["sharpen"]:
            chain.append(f"unsharp=5:5:{s['sharpen']:.4f}:5:5:0")
        effects,_=finishing.effect_filter(opts,crop_verified=False)
        if effects!="null":
            chain.extend(effects.split(","))
    return chain


def report(shot):
    return {"version":VERSION,"settings":settings(shot),"filters":filters(shot),
            "stage":"post_crop_pre_caption","artistic_acceptance":"NOT_RUN",
            "rights_status":"NOT_RUN"}
