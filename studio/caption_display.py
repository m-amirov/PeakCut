"""Display-only subtitle cleanup; never modifies source ASR or audio."""
from __future__ import annotations

import re
import math
import hashlib
import json

VERSION = "caption-display-v3"
CORRECTION_VERSION = "caption-display-corrections-v1"
_MARKERS = re.compile(r"<\s*(?:unk|s|/s|pad|blank|noise|silence|music|laugh| laughter)\s*>|\[(?:unk|inaudible|noise|silence|music)\]", re.I)
_TOKEN = re.compile(r"[А-Яа-яЁё]+")
# Whole words or deliberately bounded inflections. Do not match arbitrary
# substrings (e.g. "страхуй", "хлеб", "бляшка", "потреблять").
_REPLACE = {
    "блядь": "", "блять": "", "бля": "",
    "сука": "дрянь", "суки": "дряни", "суку": "дрянь",
    "заебал": "достал", "заебала": "достала", "заебали": "достали",
    "заебался": "устал", "заебалась": "устала",
    "охуеть": "обалдеть", "охуел": "обалдел", "охуела": "обалдела",
    "охуели": "обалдели", "охуенно": "классно", "охуенный": "классный",
    "пиздец": "кошмар", "пиздеть": "врать", "пиздишь": "врёшь",
    "пиздел": "врал", "пиздела": "врала", "пиздобол": "врун",
    "похуй": "всё равно", "нахуй": "", "нахуя": "зачем",
    "нихуя": "ничего", "хуя": "", "хуй": "", "хуйню": "ерунду",
    "хуйня": "ерунда", "хуйней": "ерундой", "хуевый": "плохой",
    "хуево": "плохо", "ебанутый": "чокнутый", "ебанутая": "чокнутая",
    "ебанутые": "чокнутые", "ебануться": "обалдеть", "ебать": "",
    "ебаный": "дурацкий", "ебаная": "дурацкая", "ебаное": "дурацкое",
    # Frequent Russian-ASR variants of "ебанат" are still the same
    # profanity in context; replace them without touching ordinary words.
    "ебанат": "идиот", "ебаната": "идиота", "ебанатов": "идиотов",
    "ебанаты": "идиоты", "ебанатами": "идиотами", "ебонат": "идиот",
    "ебоната": "идиота", "ебонатов": "идиотов", "ебонаты": "идиоты",
    "ебонатами": "идиотами",
    "мудак": "дурак", "мудаки": "дураки", "мудака": "дурака",
    "долбоеб": "идиот", "долбоебы": "идиоты", "долбоеба": "идиота",
    "хрена": "чёрта",
}
_DROP = re.compile(
    r"(?:бля(?:д(?:ь|и|ью|ям|ями|ях)|т(?:ь|ский|ская|ское|ские))"
    r"|(?:на|по|до|ни|о|за)?ху(?:й|я|ю|ем|ям|ями|ях|ев(?:ый|ая|ое|ые|ого|ой|ых|о)|йн(?:я|ю|и|ей))"
    r"|пизд(?:а|ы|е|у|ой|ою|ец|ецом|еть|ишь|ит|ят|ил[аи]?|еж|юк[аи]?)"
    r"|(?:за|вы|по|на|от|пере|про|у|раз|об|под|с)?еб(?:ать(?:ся)?|ал(?:а|и|ся|ась|ись)?|ан(?:ый|ая|ое|ые|ого|ой|ых|утый|утая|утые|уться)|ет|ешь|утся|ут)"
    r"|долбоеб(?:а|ы|у|ом|ов)?|мудак(?:а|и|у|ом|ов)?|уебок|уебки)"
)
# Russian ASR sometimes transliterates a non-lexical ``Uh`` as ``Ууу``.
# Match only a standalone interjection, never a word containing ``у``.
_FILLER = re.compile(r"^\s*(?:uh|um|erm|hmm|ah|у{2,})[.!?,…]*\s*$", re.I)


def _replacement(match: re.Match) -> str:
    original = match.group()
    key = original.lower().replace("ё", "е")
    if key in _REPLACE:
        replacement = _REPLACE[key]
    elif _DROP.fullmatch(key):
        replacement = ""
    else:
        return original
    if original.isupper():
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def correction_digest(corrections=None) -> str:
    rows = [row for row in corrections or [] if isinstance(row, dict)]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def cache_version(*, preserve_profanity: bool = False, corrections=None) -> str:
    """Return a policy-specific cache marker so old display text cannot leak."""
    policy = "story-preserve-profanity" if preserve_profanity else "legacy-censored"
    digest = correction_digest(corrections) if corrections else "none"
    return f"{VERSION}:{policy}:{CORRECTION_VERSION}:{digest}"


def clean_words(words: list[dict], *, language: str = "", preserve_profanity: bool = False) -> list[dict]:
    """Copy display words, preserving the timestamps of surviving rows."""
    cleaned = []
    russian = str(language or "").lower().split("-")[0] in {"ru", "rus"}
    for row in words or []:
        raw = str(row.get("w") or "")
        value = _MARKERS.sub("", raw).strip()
        if russian and _FILLER.fullmatch(value):
            continue
        if not preserve_profanity:
            value = _TOKEN.sub(_replacement, value)
        value = re.sub(r"\s+", " ", value).strip()
        value = re.sub(r"\s+([,.!?;:…])", r"\1", value)
        if not any(char.isalnum() for char in value):
            # Preserve sentence punctuation on the preceding visible word.
            # Do not extend its timestamp across the omitted speech.
            if cleaned and raw.rstrip().endswith((".", "!", "?", "…")) and not str(cleaned[-1]["w"]).endswith((".", "!", "?", "…")):
                if raw.strip().startswith(("<", "[")):
                    continue
                cleaned[-1]["w"] += raw.rstrip()[-1]
            continue
        cleaned.append({**row, "w": value})
    return cleaned


def apply_confirmed_corrections(words: list[dict], corrections=None) -> list[dict]:
    """Apply exact, display-only corrections keyed to canonical word IDs.

    A correction is accepted only when the current source word matches the
    manifest.  The source ASR/canonical cache and all timestamps remain intact.
    """
    by_id = {str(row.get("word_id")): row for row in corrections or []
             if isinstance(row, dict) and row.get("word_id")}
    corrected = []
    for row in words or []:
        item = dict(row)
        correction = by_id.get(str(item.get("word_id")))
        if not correction or str(item.get("w") or "") != str(correction.get("source_text") or ""):
            corrected.append(item)
            continue
        action = str(correction.get("action") or "replace")
        if action == "remove":
            continue
        replacement = correction.get("display_text")
        if not isinstance(replacement, str) or not replacement.strip():
            corrected.append(item)
            continue
        item["w"] = replacement
        item["display_correction"] = {
            "version": CORRECTION_VERSION,
            "correction_id": correction.get("correction_id"),
            "provenance": correction.get("provenance"),
            "source_text": correction.get("source_text"),
        }
        corrected.append(item)
    return corrected


def review_suspect_words(words: list[dict], *, language: str = "") -> dict:
    """Conservative display-text triage; suspicion is not a correction.

    Single-letter Russian function words are valid. Other isolated Cyrillic
    letters may be a name/initial or a damaged ASR fragment and require audio
    verification. Never delete or replace them based on spelling alone.
    """
    russian = str(language or "").lower().split("-")[0] in {"ru", "rus"}
    findings = []
    allowed = set("авикосуябж")
    for row in words or []:
        if not isinstance(row, dict):
            continue
        raw = str(row.get("w") or "").strip()
        token = raw.strip(" .,!?:;…—-«»\"()")
        reason = None
        if _MARKERS.search(raw):
            reason = "asr_marker_visible"
        elif russian and len(token) == 1 and _TOKEN.fullmatch(token) and token.lower() not in allowed:
            reason = "isolated_cyrillic_letter"
        elif "\ufffd" in raw:
            reason = "unicode_replacement_character"
        if reason:
            findings.append({"kind": reason, "text": raw, "word_id": row.get("word_id"),
                             "start": row.get("s"), "end": row.get("e"),
                             "required_action": "verify_against_source_audio"})
    return {"version": "caption-semantic-triage-v2",
            "status": "REVIEW_REQUIRED" if findings else "NO_MECHANICAL_FLAGS",
            "findings": findings, "audio_review_windows": audio_review_windows(words, findings),
            "semantic_acceptance": "NOT_RUN", "listening_acceptance": "NOT_RUN",
            "automatic_rewrites": 0}


def audio_review_windows(words, findings=()):
    """Export bounded output-time phrases for local listening/re-recognition.

    Even a fluent-looking phrase may be wrong. Mechanical flags prioritize
    windows but never eliminate the requirement to compare speech and text.
    No confidence is invented and no word is rewritten.
    """
    flagged_ids = {str(row["word_id"]) for row in findings if row.get("word_id")}
    flagged_times = {(row.get("start"), row.get("end")) for row in findings}
    windows, group = [], []
    def flush():
        if not group:
            return
        reasons = set()
        for row in group:
            if (str(row.get("word_id") or "") in flagged_ids or
                    (row.get("s"), row.get("e")) in flagged_times):
                reasons.add("mechanical_flag")
            if row.get("conflicting_alternatives"):
                reasons.add("asr_alternatives")
            confidence = row.get("confidence")
            if (type(confidence) in (float, int) and math.isfinite(confidence) and
                    0 <= confidence < .6):
                reasons.add("low_reported_confidence")
        windows.append({
            "start": group[0]["s"], "end": max(row["e"] for row in group),
            "text": " ".join(str(row.get("w") or "") for row in group),
            "word_ids": [str(row.get("word_id") or "") for row in group],
            "source_words": [{key: row.get(key) for key in
                              ("word_id", "w", "s", "e", "source_s", "source_e", "source_segment")}
                             for row in group],
            "priority": "HIGH" if reasons else "NORMAL",
            "reasons": sorted(reasons), "status": "NOT_RUN",
        })
        group.clear()
    rows = []
    for row in words or []:
        if not isinstance(row, dict):
            continue
        try:
            start, end = float(row["s"]), float(row["e"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
            continue
        rows.append({**row, "s": start, "e": end})
    for row in sorted(rows, key=lambda row: (row["s"], row["e"])):
        if group and (row["e"] - group[0]["s"] > 5.0 or
                      row["s"] - group[-1]["e"] > .8 or
                      row.get("source_segment") != group[-1].get("source_segment")):
            flush()
        group.append(row)
        if str(row.get("w") or "").endswith((".", "!", "?", "…")):
            flush()
    flush()
    return windows
