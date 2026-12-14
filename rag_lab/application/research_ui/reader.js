// Progressive local controls. No storage, networking or HTML parsing.
(() => {
  "use strict";
  const filter = document.querySelector("#filter");
  if (!filter) return;
  const choices = [...document.querySelectorAll(".choices label")].map(label => ({
    label, box: label.querySelector("input"),
    text: label.textContent.trim(),
    terms: (label.textContent + " " + label.dataset.search).normalize("NFKC").toLowerCase()
  }));
  const scope = document.querySelector(".scope");
  const summary = document.querySelector("#matches");
  const question = document.querySelector("#question");
  const query = document.querySelector("#query");
  function refresh() {
    const words = filter.value.normalize("NFKC").toLowerCase().split(/\s+/).filter(Boolean);
    const chosen = choices.filter(item => item.box.checked);
    let matches = 0;
    for (const item of choices) {
      const match = words.every(word => item.terms.includes(word));
      item.label.hidden = !match && !item.box.checked;
      item.box.disabled = chosen.length >= 6 && !item.box.checked;
      if (match) matches++;
    }
    summary.textContent = matches + " matching · " + chosen.length + " selected" +
      (chosen.length === 6 ? " (limit reached)" : "");
    scope.replaceChildren();
    for (const item of chosen) {
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = item.text + " ×";
      remove.setAttribute("aria-label", "Remove " + item.text);
      remove.addEventListener("click", () => {
        item.box.checked = false;
        refresh();
        question.focus();
      });
      scope.append(remove);
    }
    const edit = document.createElement("a");
    edit.href = "#papers";
    edit.textContent = chosen.length ? "Change papers" : "All " + choices.length + " papers";
    edit.addEventListener("click", () => filter.focus());
    scope.append(edit);
  }
  filter.oninput = refresh;
  for (const {box} of choices) box.addEventListener("change", refresh);
  document.querySelector("#filter-tools").hidden = false;
  for (const button of document.querySelectorAll("button[data-use]")) {
    button.hidden = false;
    button.addEventListener("click", () => {
      question.value = button.dataset.use === "again"
        ? document.querySelector(".question h2").textContent : button.value;
      question.focus();
      if (button.dataset.use === "ask") query.requestSubmit();
    });
  }
  question.addEventListener("keydown", e => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !e.isComposing) {
      e.preventDefault();
      query.requestSubmit();
    }
  });
  const submit = query.querySelector("button");
  const progress = document.querySelector("#progress");
  let slow;
  function reset() {
    clearTimeout(slow);
    query.removeAttribute("aria-busy");
    submit.textContent = "Search";
    submit.disabled = false;
    progress.textContent = "";
  }
  query.addEventListener("submit", event => {
    if (submit.disabled) {
      event.preventDefault();
      return;
    }
    submit.disabled = true;
    query.setAttribute("aria-busy", "true");
    submit.textContent = "Searching…";
    slow = setTimeout(() => {
      progress.textContent = "Waiting for local results. You only need to submit once.";
    }, 1000);
  });
  window.addEventListener("keydown", e => {
    if (e.key === "Escape" && submit.disabled) reset();
  });
  window.addEventListener("pageshow", () => {
    reset();
    refresh();
  });
  refresh();
})();
