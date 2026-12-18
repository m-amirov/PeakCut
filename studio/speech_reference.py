"""Offline blind reference collection and scoring of saved ASR hypotheses."""
from __future__ import annotations

import html
import json
import wave
from pathlib import Path

from . import independent_asr as asr

VERSION = "speech-reference-v1"
HYPOTHESES = ("canonical", "pass_1", "pass_2", "whisper")


def crop_core(source, target, context_start, start, end):
    """Copy exact PCM samples from the bound context WAV, without resampling."""
    with wave.open(str(source), "rb") as src:
        rate = src.getframerate()
        if (rate, src.getnchannels(), src.getsampwidth()) != (16000, 1, 2):
            raise ValueError("reference_audio_format")
        first = round((start-context_start)*rate)
        last = round((end-context_start)*rate)
        if not 0 <= first < last <= src.getnframes():
            raise ValueError("reference_core_outside_audio")
        src.setpos(first)
        data = src.readframes(last-first)
        if len(data) != 2*(last-first):
            raise ValueError("reference_audio_truncated")
        with wave.open(str(target), "wb") as out:
            out.setparams(src.getparams())
            out.writeframes(data)
    return (last-first)/rate


def select_rows(report, indices=None):
    rows = report["windows"]
    by_index = {row["index"]:row for row in rows}
    if len(by_index) != len(rows):
        raise ValueError("duplicate_independent_window")
    selected = list(by_index) if indices is None else list(indices)
    if (not selected or len(selected)>asr.MAX_WINDOWS or
            len(set(selected))!=len(selected) or
            any(type(i) is not int or i not in by_index for i in selected)):
        raise ValueError("reference_window_selection")
    return [by_index[i] for i in selected]


def score_saved(report, reference, report_sha, audit_sha):
    if (reference.get("version")!=VERSION or
            reference.get("report_sha256")!=report_sha or
            reference.get("audit_sha256")!=audit_sha or
            report.get("audit_sha256")!=audit_sha):
        raise ValueError("reference_report_binding")
    items = reference.get("windows")
    if not isinstance(items,list) or not items:
        raise ValueError("reference_windows_required")
    rows = select_rows(report,[r["index"] for r in items])
    metrics={k:[] for k in HYPOTHESES}
    details=[]
    for row, item in zip(rows,items):
        text = item.get("text")
        if (item.get("human_listened") is not True or
                not isinstance(text,str) or len(text)>4000 or
                not isinstance(item.get("evidence"),str) or not item["evidence"].strip() or
                item.get("start")!=row["start"] or item.get("end")!=row["end"] or
                item.get("audio_sha256")!=row["audio_sha256"] or
                (not text.strip() and item.get("no_speech") is not True) or
                (text.strip() and item.get("no_speech") is True)):
            raise ValueError("reference_unverified_or_mismatched")
        scores={k:asr.score(text," ".join(w["w"] for w in row["hypotheses"][k]))
                for k in HYPOTHESES}
        for k,v in scores.items():
            metrics[k].append(v)
        details.append({"index":row["index"],"scores":scores})
    return {"version":VERSION,"status":"SCORED_USER_ATTESTED_REFERENCE",
            "report_sha256":report_sha,"audit_sha256":audit_sha,
            "reference_window_count":len(details),"windows":details,
            "metrics":{k:asr.aggregate(v) for k,v in metrics.items()},
            "listening_status":"USER_ATTESTED","semantic_acceptance":"NOT_RUN",
            "automatic_rewrites":0}


def review_html(manifest):
    """Local-only page. No ASR text is shown before reference collection."""
    payload = json.dumps(manifest,ensure_ascii=False,allow_nan=False).replace("<","\\u003c")
    cards=[]
    for row in manifest["windows"]:
        i=row["index"]
        cards.append(f"""<section>
<h2>Фрагмент {i+1} · {row['start']:.3f}–{row['end']:.3f} с</h2>
<p>Контекст (до и после реплики):</p>
<audio controls preload="none" src="{html.escape(row['context_file'],quote=True)}"></audio>
<p>Точный интервал для записи:</p>
<audio controls preload="none" src="{html.escape(row['core_file'],quote=True)}"></audio>
<label>Что действительно слышно в точном интервале
<textarea id="t{i}" rows="3" maxlength="4000"></textarea></label>
<label><input id="n{i}" type="checkbox"> В интервале действительно нет речи (не отмечать для неразборчивой речи)</label>
<label><input id="c{i}" type="checkbox"> Прослушал и подтверждаю транскрипцию</label>
</section>""")
    return """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PeakCut — проверка речи</title>
<style>body{font:16px system-ui,sans-serif;max-width:760px;margin:32px auto;padding:0 16px;color:#222}
section{border-top:1px solid #ccc;padding:16px 0}label{display:block;margin:10px 0}
textarea{display:block;width:100%;box-sizing:border-box;font:inherit;margin-top:8px}
audio{max-width:100%}button{padding:10px 14px;font:inherit}small{color:#555}</style></head>
<body><h1>Проверка распознавания речи</h1>
<p>Прослушайте контекст, затем запишите только слова из точного интервала.
Неразборчивые фрагменты лучше пропустить. Не угадывайте.
Можно сохранить только часть ответов. Гипотезы ASR намеренно скрыты.</p>
<label>Имя или обозначение проверяющего <input id="reviewer" maxlength="100"></label>
"""+"".join(cards)+"""<button id="save">Скачать reference.json</button>
<p id="message" role="status"></p><script type="application/json" id="data">"""+payload+"""</script>
<script>
const m=JSON.parse(document.getElementById('data').textContent);
const el=id=>document.getElementById(id);
el('save').onclick=()=>{
 const reviewer=el('reviewer').value.trim(),windows=[];
 if(!reviewer){el('message').textContent='Укажите проверяющего.';return;}
 for(const r of m.windows){
  const i=r.index;if(!el('c'+i).checked)continue;
  const text=el('t'+i).value.trim(),no_speech=el('n'+i).checked;
  if((!text&&!no_speech)||(text&&no_speech)){
   el('message').textContent='Проверьте текст или отметку отсутствия речи: '+(i+1);return;
  }
  windows.push({index:i,start:r.start,end:r.end,audio_sha256:r.audio_sha256,
   human_listened:true,text,no_speech,evidence:reviewer+'; core '+r.start+'–'+r.end});
 }
 if(!windows.length){el('message').textContent='Нет подтвержденных интервалов.';return;}
 const data={version:m.version,audit_sha256:m.audit_sha256,report_sha256:m.report_sha256,windows};
 const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download='reference.json';a.click();
 el('message').textContent='Подготовлено интервалов: '+windows.length;
};
</script></body></html>"""
