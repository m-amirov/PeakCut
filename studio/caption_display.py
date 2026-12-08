"""Display-only subtitle cleanup; never modifies source ASR or audio."""
from __future__ import annotations

import re

VERSION = "caption-display-v3"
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


def cache_version(*, preserve_profanity: bool = False) -> str:
    """Return a policy-specific cache marker so old display text cannot leak."""
    return f"{VERSION}:story-preserve-profanity" if preserve_profanity else f"{VERSION}:legacy-censored"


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
