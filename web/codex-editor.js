/* Standalone Codex Video Editor UI.  It intentionally has no connection to
   the legacy Cinematic Edit state or its automatic Director worker. */
(function () {
  const state = { options: null, jobs: [], loading: false, error: "", mounted: false, draft: null, repairId: "" };
  const escLocal = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
  const ru = (r, e) => (typeof UI_LOCALE !== "undefined" && UI_LOCALE === "ru" ? r : e);
  const active = job => ["queued", "running", "waiting_approval", "cancelling"].includes(job?.status);
  const date = value => value ? new Date(Number(value) * 1000).toLocaleString(typeof UI_LOCALE !== "undefined" && UI_LOCALE === "ru" ? "ru-RU" : "en-US", {hour:"2-digit", minute:"2-digit", second:"2-digit"}) : "—";
  const duration = value => `${Math.round(Number(value) || 0)} ${ru("с", "s")}`;

  function style() {
    if (document.getElementById("codex-editor-style")) return;
    const node = document.createElement("style"); node.id = "codex-editor-style";
    node.textContent = `.cde-grid{display:grid;grid-template-columns:minmax(280px,420px) minmax(0,1fr);gap:18px}.cde-card{background:var(--card,#fff);border:1px solid var(--line,#ddd);border-radius:12px;padding:18px}.cde-card h2,.cde-card h3{margin:0 0 8px}.cde-note{color:var(--muted,#666);font-size:13px;line-height:1.45}.cde-warning{border-left:3px solid #bd7d1f;background:#fff8e8;padding:10px 12px;margin:12px 0;font-size:13px}.cde-fields{display:grid;gap:12px}.cde-fields label{display:grid;gap:5px;font-size:13px}.cde-fields input,.cde-fields select,.cde-fields textarea{width:100%;box-sizing:border-box}.cde-range{display:grid;grid-template-columns:1fr 1fr;gap:10px}.cde-actions{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}.cde-job{margin-bottom:14px}.cde-job-head{display:flex;justify-content:space-between;gap:12px;align-items:start}.cde-job-status{font-size:12px;color:var(--muted,#666)}.cde-progress{height:7px;background:#eee;border-radius:4px;overflow:hidden;margin:12px 0}.cde-progress i{display:block;height:100%;background:#2865b8}.cde-gates{display:flex;gap:7px;flex-wrap:wrap;margin:10px 0}.cde-gate{font-size:11px;border:1px solid #ccc;border-radius:99px;padding:3px 7px}.cde-gate.pass{border-color:#468f59;color:#276236}.cde-gate.blocked{border-color:#b24b4b;color:#8e2525}.cde-output{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;margin-top:12px}.cde-output video{width:100%;max-height:300px;background:#111;border-radius:6px}.cde-log{max-height:180px;overflow:auto;background:#151515;color:#ddd;padding:9px;font:11px/1.35 ui-monospace,monospace;white-space:pre-wrap}.cde-small{font-size:12px;color:var(--muted,#666)}.cde-repair{border-left:3px solid #2865b8;background:#f4f8ff;padding:10px 12px;margin-top:12px}.cde-repair textarea{min-height:80px;width:100%;box-sizing:border-box;resize:vertical}@media(max-width:850px){.cde-grid{grid-template-columns:1fr}}`;
    document.head.appendChild(node);
  }

  async function loadOptions() {
    state.loading = true;
    try { state.options = await api("/api/codex-editor/options"); state.error = ""; }
    catch (error) { state.error = error.message; }
    finally { state.loading = false; }
  }

  async function refresh() {
    if (typeof S === "undefined" || S.view !== "codex" || !document.getElementById("codex-editor")) return;
    try {
      const result = await api("/api/codex-editor/jobs");
      state.jobs = result.jobs || [];
      render();
    } catch (error) { state.error = error.message; render(); }
  }

  function formHtml() {
    const options = state.options || {};
    const sources = options.sources || [];
    const music = (options.music || []).filter(x => x.eligible);
    const draft = state.draft || {};
    const value = (name, fallback) => escLocal(draft[name] ?? fallback);
    const selected = (name, optionValue) => draft[name] === optionValue ? " selected" : "";
    return `<form id="cde-form" class="cde-card">
      <h2>${ru("Новый ролик в Codex Video Editor", "New Codex Video Editor production")}</h2>
      <p class="cde-note">${ru("Codex принимает редакционные решения. PeakCut выполняет проверяемые операции локально: детекторы, ASR, FFmpeg, Signature V4.4 и музыкальную библиотеку.", "Codex makes editorial decisions. PeakCut executes verifiable local tools: detectors, ASR, FFmpeg, Signature V4.4 and the music library.")}</p>
      ${options.adapter?.available ? `<p class="cde-small">Codex: ${escLocal(options.adapter.version || "installed")} · app-server/stdio</p>` : `<div class="cde-warning">${escLocal(options.adapter?.error || ru("Локальный Codex недоступен.", "Local Codex is unavailable."))}</div>`}
      <div class="cde-fields">
        <label>${ru("Фильм из PeakCut", "Film from PeakCut")}<select name="source_id"><option value="">${ru("Выберите сохранённый исходник", "Choose a saved source")}</option>${sources.map(x => `<option value="${escLocal(x.id)}"${selected("source_id", x.id)}>${escLocal(x.name)} · ${duration(x.duration)}</option>`).join("")}</select></label>
        <label>${ru("Или загрузите фильм", "Or upload a film")}<input name="video" type="file" accept="video/*"></label>
        <label>${ru("Количество самостоятельных клипов", "Standalone clip count")}<input name="count" type="number" min="1" max="${options.limits?.max_clips || 6}" value="${value("count", "1")}"></label>
        <div class="cde-range"><label>${ru("Минимум, секунд", "Minimum, seconds")}<input name="min_duration" type="number" min="30" max="60" value="${value("min_duration", "30")}"></label><label>${ru("Максимум, секунд", "Maximum, seconds")}<input name="max_duration" type="number" min="30" max="60" value="${value("max_duration", "60")}"></label></div>
        <label>${ru("Музыкальное сопровождение", "Music accompaniment")}<select name="music_source"><option value="library"${selected("music_source", "library")}>${ru("Подтверждённый трек библиотеки", "Verified library track")}</option><option value="original_audio"${selected("music_source", "original_audio")}>${ru("Только исходный звук", "Original audio only")}</option><option value="none"${selected("music_source", "none")}>${ru("Без музыки (явный отказ)", "No music (explicit opt-out)")}</option></select></label>
        <label>${ru("Трек", "Track")}<select name="music_track_id">${music.length ? music.map(x => `<option value="${escLocal(x.id)}"${selected("music_track_id", x.id)}>${escLocal(x.title || x.id)}${x.artist ? ` · ${escLocal(x.artist)}` : ""}</option>`).join("") : `<option value="">${ru("Нет eligible-треков", "No eligible tracks")}</option>`}</select></label>
        <label>${ru("Язык речи", "Spoken language")}<input name="language" value="${value("language", "en")}" maxlength="20"></label>
        <label>${ru("Номер аудиодорожки", "Audio track ordinal")}<input name="audio_ordinal" type="number" min="0" value="${value("audio_ordinal", "0")}"></label>
      </div>
      <div class="cde-warning">${ru("Экспорт технически исправного MP4 не требует художественной или слуховой приёмки. Публикация не запускается автоматически; предупреждения и незаполненные gates сохраняются.", "Technical MP4 export does not require artistic or listening acceptance. Publication never starts automatically; warnings and incomplete gates are preserved.")}</div>
      <div class="cde-actions"><button class="btn primary" type="submit" ${options.adapter?.available ? "" : "disabled"}>${ru("Запустить производство", "Start production")}</button></div>
    </form>`;
  }

  function gate(name, value) { const status = String(value || "NOT_RUN"); return `<span class="cde-gate ${status === "PASS" ? "pass" : status === "BLOCKED" ? "blocked" : ""}">${escLocal(name)}: ${escLocal(status)}</span>`; }

  function jobHtml(job) {
    const logs = (job.logs || []).slice(-12).map(x => `[${date(x.at)}] ${x.text}`).join("\n");
    const outputs = (job.outputs || []).map(x => `<div><video controls preload="metadata" src="${escLocal(x.url)}"></video><div class="cde-small">${escLocal(x.clip)} / ${escLocal(x.revision)} · ${duration(x.duration)}</div></div>`).join("");
    const approval = job.pending_approval ? `<div class="cde-warning"><b>${ru("Codex ждёт разрешения", "Codex is waiting for approval")}</b><br>${escLocal(job.pending_approval.summary || "Command/file approval")}<div class="cde-actions"><button class="btn" data-cde-action="approve" data-id="${escLocal(job.id)}" data-decision="accept">${ru("Разрешить", "Allow")}</button><button class="btn" data-cde-action="approve" data-id="${escLocal(job.id)}" data-decision="decline">${ru("Отклонить", "Decline")}</button></div></div>` : "";
    const controls = active(job) ? `<button class="btn" data-cde-action="cancel" data-id="${escLocal(job.id)}">${ru("Отменить", "Cancel")}</button>` : `<button class="btn" data-cde-action="resume" data-id="${escLocal(job.id)}">${ru("Возобновить из кэша", "Resume from cache")}</button><button class="btn" data-cde-action="repair" data-id="${escLocal(job.id)}">${ru("Точечное исправление", "Targeted repair")}</button>`;
    const repair = state.repairId === job.id ? `<div class="cde-repair"><label>${ru("Подтверждённый дефект", "Confirmed defect")}<textarea name="repair_instruction" data-cde-repair-input="${escLocal(job.id)}" placeholder="${ru("Например: проверить framing review-required на clip-02 и исправить только подтверждённые crop-дефекты.", "For example: inspect the review-required framing on clip-02 and fix only confirmed crop defects.")}"></textarea></label><label>${ru("Клип (необязательно)", "Clip (optional)")}<input name="repair_clip_id" data-cde-repair-clip="${escLocal(job.id)}" placeholder="clip-01"></label><div class="cde-actions"><button class="btn primary" data-cde-action="submit-repair" data-id="${escLocal(job.id)}">${ru("Запустить исправление", "Start repair")}</button><button class="btn" data-cde-action="cancel-repair" data-id="${escLocal(job.id)}">${ru("Отмена", "Cancel")}</button></div></div>` : "";
    const usage = job.token_usage || {};
    const tokenTotal = usage.total_tokens ?? usage.total;
    const tokenText = tokenTotal != null ? `${tokenTotal} tokens` : (usage.input_tokens != null || usage.output_tokens != null ? `${usage.input_tokens ?? 0}+${usage.output_tokens ?? 0} tokens` : "—");
    return `<article class="cde-card cde-job"><div class="cde-job-head"><div><h3>${escLocal(job.source?.name || job.id)}</h3><div class="cde-job-status">${escLocal(job.stage || job.status)} · ${Math.round(Number(job.progress) || 0)}% · ${date(job.updated || job.created)}</div></div><b>${escLocal(job.status)}</b></div><div class="cde-progress"><i style="width:${Math.max(0, Math.min(100, Number(job.progress) || 0))}%"></i></div>${approval}<div class="cde-gates">${gate("technical", job.technical_acceptance)}${gate("artistic", job.artistic_acceptance)}${gate("semantic", job.semantic_acceptance)}${gate("listening", job.listening_acceptance)}${gate("publication", job.publication_acceptance)}</div><p class="cde-small">${ru("Общее время", "Total time")}: ${Number(job.elapsed_seconds || 0).toFixed(1)}s · ${ru("Прогресс", "Progress")}: ${escLocal(job.progress_source || "event") } · ${escLocal(tokenText)}</p><p class="cde-small">${ru("Этапы", "Stages")}: ${Object.entries(job.stage_times || {}).map(([k, v]) => `${escLocal(k)} ${Number(v.seconds || 0).toFixed(1)}s`).join(" · ") || "—"}</p>${job.error ? `<div class="cde-warning">${escLocal(job.error)}</div>` : ""}${job.warnings?.length ? `<div class="cde-warning">${job.warnings.map(x => escLocal(x)).join("<br>")}</div>` : ""}<div class="cde-actions">${controls}</div>${repair}${outputs ? `<div class="cde-output">${outputs}</div>` : ""}<details><summary>${ru("Логи и события", "Logs and events")}</summary><pre class="cde-log">${escLocal(logs || ru("Пока нет событий.", "No events yet."))}</pre></details></article>`;
  }

  function render() {
    const root = document.getElementById("codex-editor");
    if (!root || typeof S === "undefined" || S.view !== "codex") return;
    const currentForm = root.querySelector("#cde-form");
    if (currentForm) {
      state.draft = {};
      for (const [key, value] of new FormData(currentForm).entries()) {
        if (typeof value === "string") state.draft[key] = value;
      }
    }
    style();
    root.innerHTML = `<div class="cde-grid"><div>${formHtml()}</div><div><div class="cde-card"><h2>${ru("Производства Codex", "Codex productions")}</h2><p class="cde-note">${ru("Исходные ролики и все ревизии сохраняются. Остановка не удаляет уже созданные артефакты.", "Source videos and every revision are preserved. Cancelling does not delete completed artifacts.")}</p>${state.error ? `<div class="cde-warning">${escLocal(state.error)}</div>` : ""}</div>${state.jobs.length ? state.jobs.map(jobHtml).join("") : `<div class="cde-card cde-note">${ru("Производств пока нет.", "No productions yet.")}</div>`}</div></div>`;
    const form = document.getElementById("cde-form");
    form?.addEventListener("submit", submit);
    root.querySelectorAll("[data-cde-action]").forEach(button => button.addEventListener("click", action));
  }

  async function submit(event) {
    event.preventDefault();
    const form = event.currentTarget, data = new FormData(form), file = data.get("video");
    const settings = {};
    ["count", "min_duration", "max_duration", "music_source", "music_track_id", "language", "audio_ordinal"].forEach(k => settings[k] = data.get(k));
    if (settings.music_source !== "library") settings.music_track_id = "";
    try {
      state.loading = true;
      const body = new FormData(); body.append("source_id", data.get("source_id") || ""); body.append("options", JSON.stringify(settings));
      if (file && file.size) body.append("video", file, file.name);
      await api("/api/codex-editor/jobs", {method:"POST", body});
      state.draft = null;
      toast(ru("Производство Codex запущено.", "Codex production started."), "ok");
      await refresh();
    } catch (error) { state.error = error.message; render(); }
    finally { state.loading = false; }
  }

  async function action(event) {
    const button = event.currentTarget, id = button.dataset.id, actionName = button.dataset.cdeAction;
    try {
      if (actionName === "cancel") await api(`/api/codex-editor/jobs/${encodeURIComponent(id)}/cancel`, {method:"POST"});
      if (actionName === "resume") await api(`/api/codex-editor/jobs/${encodeURIComponent(id)}/resume`, {method:"POST"});
      if (actionName === "approve") await api(`/api/codex-editor/jobs/${encodeURIComponent(id)}/approval`, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({decision:button.dataset.decision})});
      if (actionName === "repair") {
        state.repairId = id;
        render();
        return;
      }
      if (actionName === "cancel-repair") { state.repairId = ""; render(); return; }
      if (actionName === "submit-repair") {
        const root = document.getElementById("codex-editor");
        const instruction = root.querySelector(`[data-cde-repair-input="${CSS.escape(id)}"]`)?.value?.trim() || "";
        const clipId = root.querySelector(`[data-cde-repair-clip="${CSS.escape(id)}"]`)?.value?.trim() || "";
        if (!instruction) { state.error = ru("Укажите подтверждённый дефект.", "Enter a confirmed defect."); render(); return; }
        await api(`/api/codex-editor/jobs/${encodeURIComponent(id)}/repair`, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({instruction, clip_id:clipId})});
        state.repairId = "";
      }
      await refresh();
    } catch (error) { state.error = error.message; render(); }
  }

  window.CodexEditorUI = { mount: async function () { state.mounted = true; style(); render(); await loadOptions(); render(); await refresh(); }, render, refresh,
    hasActive: () => state.jobs.some(active) };
})();
