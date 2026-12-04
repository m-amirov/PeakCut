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
      } else if (saved.value !== undefined) {
        current.value = saved.value;
      }
    });
  }

  root.CinematicUI = Object.freeze({captureForm, restoreForm});
})(window);
