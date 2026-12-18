"""Bounded multi-pass source-audio review for retained dialogue.

The two local hypotheses use the same recognizer, not independent votes.
Agreement is evidence for prioritization, not verified speech or permission
to rewrite the canonical index. All times in this module are source seconds.
"""
from __future__ import annotations

import difflib
import math
import re
import unicodedata

VERSION = "retained-speech-multipass-v1"
CONTEXTS = (1.0, 2.5)
MAX_WINDOWS = 32
MAX_DECODE_SECONDS = 300.0
_MARKERS = re.compile(r"<[^>]+>|\[(?:unk|inaudible|noise|silence|music)\]", re.I)


def plan_windows(clip, words, duration):
    """Cover every retained source interval, including apparent ASR silence.

    Prefer cuts in canonical inter-word gaps near 10s; alternate decoding
    windows contain real surrounding source context on both sides.
    """
    runs = []
    for shot in clip["shots"]:
        a, b = shot["start_frame"] / 30, shot["end_frame"] / 30
        if runs and abs(a - runs[-1][1]) < 1e-8:
            runs[-1] = (runs[-1][0], b)
        else:
            runs.append((a, b))
    if not runs or sum(b-a for a,b in runs) > 60.001:
        raise ValueError("speech_audit_requires_admitted_clip")
    ordered = sorted(words, key=lambda w: (w["s"], w["e"]))
    windows = []
    for a,b in runs:
        l = a
        while b-l > 1e-6:
            r = min(b, l+10)
            if b-l > 12:
                gaps = [(x["e"]+y["s"])/2 for x,y in zip(ordered, ordered[1:])
                        if x["e"] <= y["s"] and l+8 <= (x["e"]+y["s"])/2 <= l+12]
                if gaps:
                    r = min(gaps, key=lambda x: (abs(x-(l+10)), x))
            elif b-l <= 12:
                r = b
            windows.append({"start":l,"end":r,
                            "contexts":[{"start":max(0.,l-pad),"end":min(duration,r+pad)}
                                        for pad in CONTEXTS]})
            l = r
    cost = sum(c["end"]-c["start"] for w in windows for c in w["contexts"])
    if len(windows)>MAX_WINDOWS or cost>MAX_DECODE_SECONDS:
        raise ValueError("speech_audit_budget_exceeded")
    return windows


def select_core(words, start, end):
    return [dict(w) for w in words if start <= (w["s"]+w["e"])/2 < end]


def token(text):
    value=unicodedata.normalize("NFKC", str(text)).casefold().replace("ё","е")
    # Keep unknown markers visible rather than treating them as punctuation.
    if _MARKERS.search(value):
        return value
    return "".join(c for c in value if c.isalnum())


def lexical(rows):
    return [(token(w["w"]),w) for w in rows if token(w["w"])]


def differences(canonical, alternative):
    a,b=lexical(canonical),lexical(alternative)
    matcher=difflib.SequenceMatcher(None,[x[0] for x in a],[x[0] for x in b],autojunk=False)
    result=[]
    for op,i,j,k,l in matcher.get_opcodes():
        if op!="equal":
            result.append({"kind":op,"canonical":[x[1] for x in a[i:j]],
                           "alternative":[x[1] for x in b[k:l]]})
        else:
            for x,y in zip(a[i:j],b[k:l]):
                if abs(x[1]["s"]-y[1]["s"])>.5:
                    result.append({"kind":"time_disagreement","canonical":[x[1]],"alternative":[y[1]]})
    return result


def compare_window(canonical, first, second):
    """Prioritize lexical/timing disagreements without inventing confidence."""
    flags=[]
    for w in canonical:
        reasons=[]
        if _MARKERS.search(str(w["w"])):
            reasons.append("recognizer_marker")
        if w.get("conflicting_alternatives"):
            reasons.append("canonical_hypothesis_conflict")
        confidence=w.get("confidence")
        if type(confidence) in (float,int) and math.isfinite(confidence) and confidence < .6:
            reasons.append("reported_low_confidence")
        if reasons:
            flags.append({"word":w,"reasons":reasons})
    d1,d2=differences(canonical,first),differences(canonical,second)
    keys=lambda rows: [x[0] for x in lexical(rows)]
    agreement=keys(first)==keys(second) and bool(keys(first))
    proposed=agreement and keys(first)!=keys(canonical)
    status=("CONSISTENT_ALTERNATIVE_REVIEW_REQUIRED" if proposed else
            "DISAGREEMENT_REVIEW_REQUIRED" if flags or d1 or d2 or not agreement else
            "AGREEMENT_NOT_VERIFIED")
    return {"status":status,"canonical_words":canonical,"pass_1_words":first,
            "pass_2_words":second,"pass_1_differences":d1,"pass_2_differences":d2,
            "flags":flags,"same_model_lexical_agreement":agreement,
            "listening_status":"NOT_RUN","automatic_rewrites":0}
