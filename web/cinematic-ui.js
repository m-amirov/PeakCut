/* Small, framework-free state boundary for the Cinematic form.
 * Rendering and API actions remain in index.html; this module owns only the
 * browser state that must survive a redraw of the form. */
(function (root) {
  "use strict";

  function captureForm(container) {
    const state = {};
    if (!container) return state;
    container.querySelectorAll("input[id], select[id], textarea[id]").forEach(function (element) {
      state[element.id] = {
        node: element.type === "file" ? element : null,
        type: element.type,
        value: element.value,
        checked: element.checked,
      };
    });
    return state;
  }

  function restoreForm(container, state) {
    if (!container || !state) return;
    Object.entries(state).forEach(function (entry) {
      const current = container.querySelector("#" + CSS.escape(entry[0]));
      const saved = entry[1];
      if (!current) return;
      if (saved.node && current.type === "file") {
        current.replaceWith(saved.node);
      } else if (saved.type === "checkbox" || saved.type === "radio") {
        current.checked = !!saved.checked;
      } else if (saved.value !== undefined && (current.tagName !== "SELECT" ||
                 Array.from(current.options).some(option => option.value === saved.value))) {
        current.value = saved.value;
      }
    });
  }


  // Preserve unchanged cards, including their live media elements and controls.
  // Cache rendered markup, not outerHTML of the live DOM (user state can differ).
  const renderedCards = new WeakMap();

  function mediaRevision(job) {
    const files = job.files || {};
    return JSON.stringify([job.status, job.finished_at || "", files.video || "", files.draft || ""]);
  }

  function patchCard(oldCard, newCard, previous, revision) {
    const oldPreview = oldCard.firstElementChild;
    const newPreview = newCard.firstElementChild;
    const oldInfo = oldCard.lastElementChild;
    const newInfo = newCard.lastElementChild;
    if (!previous || previous.revision !== revision || !oldPreview || !newPreview ||
        !oldInfo || !newInfo || oldPreview === oldInfo || newPreview === newInfo) {
      oldCard.replaceWith(newCard);
      return newCard;
    }
    const before = document.createElement("template");
    before.innerHTML = previous.markup.trim();
    const beforeCard = before.content.firstElementChild;
    if (beforeCard.firstElementChild.outerHTML !== newPreview.outerHTML) oldPreview.replaceWith(newPreview);
    const saved = captureForm(oldInfo);
    const openDetails = new Map(Array.from(oldInfo.querySelectorAll("details"), node =>
      [node.querySelector("summary")?.textContent || "", node.open]));
    const priorChildren = Array.from(beforeCard.lastElementChild.children);
    const nextChildren = Array.from(newInfo.children);
    const liveChildren = Array.from(oldInfo.children);
    if (priorChildren.length === nextChildren.length && liveChildren.length === nextChildren.length) {
      nextChildren.forEach((node, i) => {
        if (priorChildren[i].outerHTML !== node.outerHTML) liveChildren[i].replaceWith(node);
      });
      restoreForm(oldInfo, saved);
      oldInfo.querySelectorAll("details").forEach(node => {
        const key = node.querySelector("summary")?.textContent || "";
        if (openDetails.has(key)) node.open = openDetails.get(key);
      });
    } else {
      restoreForm(newInfo, saved);
      newInfo.querySelectorAll("details").forEach(node => {
        const key = node.querySelector("summary")?.textContent || "";
        if (openDetails.has(key)) node.open = openDetails.get(key);
      });
      oldInfo.replaceWith(newInfo);
    }
    return oldCard;
  }

  function reconcileJobs(container, jobs, render, emptyMarkup) {
    if (!container) return;
    if (!Array.isArray(jobs)) throw new TypeError("Expected a cinematic jobs array");
    if (!jobs.length) {
      if (container.querySelector("[data-job-id]") || !container.children.length) container.innerHTML = emptyMarkup;
      return;
    }
    const existing = new Map(Array.from(container.children)
      .filter(node => node.hasAttribute("data-job-id")).map(node => [node.dataset.jobId, node]));
    const keep = new Set();
    jobs.forEach((job, index) => {
      const id = String(job.id);
      if (keep.has(id)) return;
      keep.add(id);
      const markup = render(job);
      const revision = mediaRevision(job);
      let card = existing.get(id);
      const previous = card && renderedCards.get(card);
      if (!previous || previous.markup !== markup || previous.revision !== revision) {
        const template = document.createElement("template");
        template.innerHTML = markup.trim();
        const next = template.content.firstElementChild;
        if (!next || next.dataset.jobId !== id) throw new Error("Missing cinematic card key");
        card = card ? patchCard(card, next, previous, revision) : next;
        renderedCards.set(card, {markup, revision});
      }
      if (container.children[index] !== card) container.insertBefore(card, container.children[index] || null);
    });
    Array.from(container.children).forEach(node => {
      if (!keep.has(node.dataset.jobId)) node.remove();
    });
  }

  root.CinematicUI = Object.freeze({captureForm, restoreForm, reconcileJobs});
})(window);
