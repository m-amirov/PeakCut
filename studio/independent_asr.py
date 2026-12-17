"""Optional offline Whisper verifier; never modifies canonical speech."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import re
import unicodedata

VERSION = "independent-asr-v1"
MAX_WINDOWS = 12
MAX_SECONDS = 240.0
REQUIRED_MODEL_FILES = ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json")


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def model_manifest(path):
    root = Path(path).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("local_ct2_model_directory_required")
    if any(not (root / name).is_file() for name in REQUIRED_MODEL_FILES):
        raise ValueError("local_ct2_model_incomplete_no_download")
    return root, {p.name: file_sha(p) for p in sorted(root.iterdir()) if p.is_file()}


def load_model(path, device="cpu"):
    root, files = model_manifest(path)
    sizes = {name: (root / name).stat().st_size for name in files}
    if device not in ("cpu", "cuda"):
        raise ValueError("unsupported_asr_device")
    # No model IDs, fallback downloads, remote transcription or implicit
    # dependency installation. Keep these flags for the dedicated CLI process.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        import ctranslate2
        import faster_whisper
    except ImportError as exc:
        raise ValueError("optional_whisper_dependencies_missing") from exc
    compute = "int8_float16" if device == "cuda" else "int8"
    supported = ctranslate2.get_supported_compute_types(device)
    if compute not in supported:
        raise ValueError("whisper_compute_type_unsupported")
    model = faster_whisper.WhisperModel(str(root), device=device, compute_type=compute,
                                        local_files_only=True, cpu_threads=4, num_workers=1)
    return model, {"engine":"faster-whisper","device":device,"compute_type":compute,
                   "faster_whisper_version":getattr(faster_whisper,"__version__","unknown"),
                   "ctranslate2_version":ctranslate2.__version__,"files_sha256":files,
                   "files_size_bytes":sizes,
                   "beam_size":5,"condition_on_previous_text":False,"vad_filter":False}


def recognize(model, wav, language, start, end):
    segments, _ = model.transcribe(str(wav), language=language, task="transcribe",
                                   beam_size=5, temperature=0.0, word_timestamps=True,
                                   condition_on_previous_text=False, vad_filter=False)
    result = []
    for segment in segments:
        for word in segment.words or []:
            s,e = float(word.start)+start, float(word.end)+start
            text = str(word.word).strip()
            if text and math.isfinite(s+e) and start <= s < e and s < end:
                result.append({"w":text,"s":round(s,3),"e":round(min(e,end),3),
                               "model_probability":float(word.probability)})
    return result


def normalized_words(value):
    value = unicodedata.normalize("NFKC", value).casefold().replace("ё","е")
    return re.findall(r"[^\W_]+", value, flags=re.UNICODE)


def distance(a,b):
    previous = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row = [i]
        for j,y in enumerate(b,1):
            row.append(min(row[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous = row
    return previous[-1]


def score(reference, hypothesis):
    a,b = normalized_words(reference), normalized_words(hypothesis)
    ca,cb = "".join(a),"".join(b)
    return {"word_errors":distance(a,b),"reference_words":len(a),
            "character_errors":distance(ca,cb),"reference_characters":len(ca)}


def aggregate(rows):
    totals = {k:sum(r[k] for r in rows) for k in
              ("word_errors","reference_words","character_errors","reference_characters")}
    return {**totals,
            "wer":totals["word_errors"]/totals["reference_words"] if totals["reference_words"] else None,
            "cer":totals["character_errors"]/totals["reference_characters"] if totals["reference_characters"] else None}
