/* AutoML lab page: Data -> Configure -> Run -> Inspect -> Compare.
 *
 * Everything shown here comes from the lab API. Text from CSV files, logs and the LLM is
 * untrusted, so el() always adds it as plain text (textContent), never as HTML. */
(function () {
  "use strict";

  const S = { library: null, name: "", step: 1, datasets: [], preview: null, split: null, splits: [],
              controls: null, runs: [], runId: null, run: null, events: [], poll: null, picked: new Set() };
  const STEPS = ["Data", "Configure", "Run", "Inspect", "Compare"];
  const ACTIVE = ["queued", "running"];

  // ------------------------------------------------------------- helpers
  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.className = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else if (value === true) node.setAttribute(key, "");
      else node.setAttribute(key, value);
    }
    for (const child of children.flat(Infinity)) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  async function api(path, options) {
    const response = await fetch(path, options);
    const type = response.headers.get("content-type") || "";
    const body = type.includes("json") ? await response.json() : await response.text();
    if (!response.ok) {
      const detail = body && body.detail;
      throw new Error(typeof detail === "string" ? detail
        : Array.isArray(detail) ? detail.map(d => d.msg).join("; ") : "Request failed (" + response.status + ")");
    }
    return body;
  }
  const post = (path, body) => api(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });

  function num(value, digits) {
    if (typeof value !== "number" || !isFinite(value)) return "not available";
    return value.toFixed(digits === undefined ? 4 : digits);
  }
  function show(value) {
    if (value === null || value === undefined) return "not available";
    if (typeof value === "number") return Number.isInteger(value) ? String(value) : num(value);
    return typeof value === "object" ? JSON.stringify(value) : String(value);
  }

  const CARD = "bg-white border border-slate-200 rounded-xl p-4 space-y-3";
  const INPUT = "w-full h-9 px-2.5 rounded border border-slate-300 bg-white text-xs text-slate-900";
  const BUTTON = "btn-control px-3 py-1.5 rounded-lg border border-slate-300 bg-white text-xs font-medium text-slate-700";
  const PRIMARY = "btn-control px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold";

  const card = (title, ...body) => el("div", { class: CARD },
    el("h3", { class: "text-sm font-semibold text-slate-900" }, title), body);
  const note = (text, warn) => el("p", {
    class: warn ? "text-xs p-2 rounded border border-amber-200 bg-amber-50 text-amber-900"
                : "text-xs text-slate-600" }, text);
  function field(label, input, help) {
    return el("label", { class: "block text-xs space-y-1" },
      el("span", { class: "block font-semibold text-slate-700" }, label), input,
      help ? el("span", { class: "block text-slate-500" }, help) : null);
  }
  function table(headers, rows) {
    return el("div", { class: "overflow-x-auto border border-slate-200 rounded-lg max-h-96" },
      el("table", { class: "w-full text-left border-collapse text-xs" },
        el("thead", {}, el("tr", { class: "bg-slate-50 border-b border-slate-200 text-slate-600" },
          headers.map(h => el("th", { class: "py-2 px-3 font-semibold" }, h)))),
        el("tbody", {}, rows.map(r => el("tr", { class: "border-b border-slate-200 align-top text-slate-700" },
          r.map(c => el("td", { class: "py-1.5 px-3" }, c instanceof Node ? c : show(c))))))));
  }
  const SOURCE_STYLE = {
    library: "bg-blue-50 text-blue-800 border-blue-200",
    measured: "bg-emerald-50 text-emerald-800 border-emerald-200",
    derived: "bg-amber-50 text-amber-800 border-amber-200",
  };
  const badge = (text, style) => el("span", {
    class: "inline-block px-2 py-0.5 rounded border font-mono text-[10px] font-semibold " +
      (style || "bg-slate-100 text-slate-700 border-slate-200") }, text);

  function fail(error) {
    const box = document.getElementById("lab-error");
    if (!box) return;
    box.textContent = error ? error.message || String(error) : "";
    box.classList.toggle("hidden", !error);
  }
  // Run an action, and show its error instead of hiding it.
  const act = fn => async (...args) => {
    fail(null);
    try { await fn(...args); } catch (e) { fail(e); }
  };

  // ---------------------------------------------------------------- page
  function render() {
    const root = document.getElementById("lab-root");
    if (!root) return;
    const errorText = (document.getElementById("lab-error") || {}).textContent || "";
    root.replaceChildren(
      el("div", { class: "flex flex-wrap gap-2", role: "tablist" }, STEPS.map((name, i) =>
        el("button", {
          class: i + 1 === S.step ? PRIMARY : BUTTON, role: "tab",
          "aria-selected": String(i + 1 === S.step), onclick: act(() => go(i + 1)),
        }, (i + 1) + ". " + name))),
      el("div", { id: "lab-error", role: "alert",
        class: "text-xs p-3 rounded border border-red-200 bg-red-50 text-red-800" + (errorText ? "" : " hidden") },
        errorText),
      el("div", { class: "space-y-4" }, [viewData, viewConfigure, viewRun, viewInspect, viewCompare][S.step - 1]()));
  }

  async function go(step) {
    S.step = step;
    if (step >= 3) S.runs = (await api("/api/runs")).runs;
    if (step === 4 && S.runId) S.run = await api("/api/runs/" + S.runId);
    render();
  }

  async function open(library, name) {
    S.library = library;
    S.name = name;
    S.controls = null;
    fail(null);
    try {
      const results = await Promise.all([
        api("/api/libraries/" + library + "/controls"), api("/api/datasets"), api("/api/splits"), api("/api/runs")]);
      if (S.library !== library) return; // another library was opened while loading
      [S.controls, { datasets: S.datasets }, { splits: S.splits }, { runs: S.runs }] = results;
      if (!S.preview) await loadPreview("synthetic:" + library);
      else render();
    } catch (e) { render(); fail(e); }
  }

  // ------------------------------------------------------------- 1. data
  async function loadPreview(ref, rows, seed) {
    const query = new URLSearchParams({ ref, seed: String(seed === undefined ? 42 : seed) });
    if (rows) query.set("rows", rows);
    S.preview = await api("/api/datasets/preview?" + query);
    S.preview.seed = seed === undefined ? 42 : seed;
    S.preview.requested = rows || null;
    render();
  }

  function viewData() {
    const p = S.preview;
    const picker = el("select", { class: INPUT, onchange: act(e => loadPreview(e.target.value)) },
      S.datasets.map(d => el("option", { value: d.ref, selected: p && p.ref === d.ref },
        (d.kind === "upload" ? "Your CSV: " : "Synthetic: ") + d.name)));
    const file = el("input", { type: "file", accept: ".csv,text/csv", class: "text-xs", onchange: act(async e => {
      const chosen = e.target.files[0];
      if (!chosen) return;
      const saved = await api("/api/datasets/upload?name=" + encodeURIComponent(chosen.name),
        { method: "POST", headers: { "Content-Type": "text/csv" }, body: chosen });
      S.datasets = (await api("/api/datasets")).datasets;
      await loadPreview(saved.ref);
    }) });
    const parts = [card("Choose your data",
      el("div", { class: "grid grid-cols-1 md:grid-cols-2 gap-3" },
        field("Dataset", picker, "For synthetic data, we know which columns affect the target, so you can check what a model learned."),
        field("Or upload a CSV", file, "UTF-8, up to 50 MB and 50,000 rows. Text such as NA counts as missing. It stays on this PC.")),
      S.splits.length ? field("Or use an existing split", el("select", { class: INPUT, onchange: act(e => {
        S.split = S.splits.find(s => s.id === e.target.value) || null;
        if (S.split) return go(2);
      }) }, el("option", { value: "" }, "Choose a split..."), S.splits.map(s =>
        el("option", { value: s.id, selected: S.split && S.split.id === s.id },
          s.id + " - " + s.dataset_name + " / " + s.target + " / " + s.rows.train + "+" + s.rows.test + " rows")))) : null)];
    if (!p) return parts;

    const rows = el("input", { type: "number", class: INPUT, value: p.requested || p.rows, min: 50, max: 50000 });
    const seed = el("input", { type: "number", class: INPUT, value: p.seed, min: 0, max: 999999 });
    const target = el("select", { class: INPUT }, p.columns.map(c =>
      el("option", { value: c.name, selected: c.name === p.target }, c.name)));
    const task = el("select", { class: INPUT }, ["binary", "multiclass", "regression"].map(t =>
      el("option", { value: t }, t)));
    const suggest = () => {
      const column = p.columns.find(c => c.name === target.value);
      if (column && column.suggested_task) task.value = column.suggested_task;
    };
    target.addEventListener("change", suggest);
    suggest();
    const size = el("input", { type: "number", class: INPUT, value: 0.2, min: 0.1, max: 0.5, step: 0.05 });
    const drops = p.columns.map(c => ({ name: c.name, box: el("input", { type: "checkbox", checked: c.likely_id }) }));

    parts.push(card("Check the columns (" + p.rows + " rows)",
      table(["Drop", "Column", "Type", "Missing", "Different values", "Range or note"], p.columns.map((c, i) => [
        drops[i].box, c.name, c.kind, c.missing, c.unique,
        c.likely_id ? badge("looks like an ID", SOURCE_STYLE.derived)
          : c.min !== undefined ? num(c.min, 2) + " to " + num(c.max, 2) : ""])),
      el("details", { class: "text-xs" }, el("summary", { class: "cursor-pointer text-slate-600" }, "Show 20 rows"),
        table(p.columns.map(c => c.name), p.sample.map(r => p.columns.map(c => r[c.name] === null ? "(missing)" : r[c.name]))))));

    parts.push(card("Create a locked train/test split",
      el("div", { class: "grid grid-cols-2 md:grid-cols-5 gap-3" },
        field("Target", target), field("Task", task), field("Rows", rows), field("Test share", size),
        field("Seed", seed, "For the data and split")),
      note("The test rows stay locked away until training has finished. Every run on this split uses the same rows, so you can compare them. A simple baseline model starts automatically."),
      el("div", { class: "flex gap-2" },
        el("button", { class: BUTTON, onclick: act(() =>
          loadPreview(p.ref, Number(rows.value), Number(seed.value))) }, "Reload preview"),
        el("button", { class: PRIMARY, onclick: act(async () => {
          const count = Number(rows.value);
          const made = await post("/api/splits", {
            dataset: p.ref, target: target.value, task: task.value,
            drop: drops.filter(d => d.box.checked && d.name !== target.value).map(d => d.name),
            rows: p.ref.startsWith("upload:") && count === p.rows && !p.requested ? null : count,
            test_size: Number(size.value), seed: Number(seed.value),
          });
          S.split = made.split;
          S.splits = (await api("/api/splits")).splits;
          await go(2);
        }) }, "Create split and continue"))));
    return parts;
  }

  function splitSummary() {
    const s = S.split;
    return card("Split " + s.id,
      note(s.dataset_name + " - predict " + s.target + " (" + s.task + ") - " + s.rows.train + " training rows, " +
        s.rows.test + " test rows"),
      s.task === "binary" ? note("ROC AUC and F1 use '" + s.classes[1] + "' as the positive class.") : null,
      s.dropped.length ? note("Dropped: " + s.dropped.join(", ")) : null,
      s.notes.map(n => note(n, true)));
  }

  // -------------------------------------------------------- 2. configure
  function viewConfigure() {
    if (!S.split) return [note("Create or choose a split in step 1 first.", true)];
    if (!S.controls) return [note("Loading the settings...")];
    const { lab, schema } = S.controls;
    if (!schema) return [splitSummary(), card(S.name + " isn't available", note(lab.reason, true))];
    if (!schema.tasks.includes(S.split.task)) {
      return [splitSummary(), note(S.name + " doesn't support " + S.split.task + " in the lab.", true)];
    }
    const usable = (c, option) => !(c.option_tasks && c.option_tasks[option]) ||
      c.option_tasks[option].includes(S.split.task);
    const readers = {};
    const inputs = schema.controls.map(c => {
      const label = o => (c.option_labels && c.option_labels[o]) || o;
      let input;
      if (c.type === "bool") {
        input = el("input", { type: "checkbox", checked: c.default });
        readers[c.name] = () => input.checked;
      } else if (c.type === "choice") {
        const options = c.options.filter(o => usable(c, o));
        input = el("select", { class: INPUT }, options.map(o =>
          el("option", { value: o, selected: o === c.default }, label(o))));
        readers[c.name] = () => c.options.find(o => String(o) === input.value);
      } else if (c.type === "multi") {
        const boxes = c.options.filter(o => usable(c, o)).map(o =>
          ({ o, box: el("input", { type: "checkbox", checked: c.default.includes(o) }) }));
        input = el("div", { class: "space-y-1" }, boxes.map(b =>
          el("div", {}, el("label", { class: "inline-flex gap-2 text-slate-700" }, b.box, label(b.o)))));
        readers[c.name] = () => boxes.filter(b => b.box.checked).map(b => b.o);
        return el("div", { class: "text-xs space-y-1" },
          el("div", { class: "font-semibold text-slate-700" }, c.label), input,
          el("div", { class: "text-slate-500" }, c.help));
      } else {
        input = el("input", { type: "number", class: INPUT, value: c.default, min: c.min, max: c.max,
                              step: c.type === "int" ? 1 : "any" });
        readers[c.name] = () => {
          if (input.value.trim() === "") throw new Error(c.label + " needs a value.");
          return Number(input.value);
        };
      }
      const range = c.min !== undefined ? " (" + c.min + " to " + c.max + ")" : "";
      return field(c.label, input, c.help + range);
    });
    return [splitSummary(), card(schema.title + " settings",
      el("div", {}, badge(lab.testing, lab.testing === "tested" ? SOURCE_STYLE.measured : SOURCE_STYLE.derived)),
      (schema.notes || []).map(n => note(n)),
      el("div", { class: "grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4" }, inputs),
      el("button", { class: PRIMARY, onclick: act(async () => {
        const controls = {};
        for (const [name, read] of Object.entries(readers)) controls[name] = read();
        const run = await post("/api/runs", { library: S.library, split_id: S.split.id, controls });
        await watch(run.id);
      }) }, "Start training on the CPU"))];
  }

  // -------------------------------------------------------------- 3. run
  async function watch(id) {
    clearTimeout(S.poll);
    S.runId = id;
    S.run = null;
    S.events = [];
    await go(3);
    const tick = async () => {
      if (S.runId !== id) return;
      let again = true;
      try {
        const last = S.events.length ? S.events[S.events.length - 1].n : 0;
        const update = await api("/api/runs/" + id + "/events?after=" + last);
        if (S.runId !== id) return;
        S.events.push(...update.events);
        const before = S.runs.find(r => r.id === id);
        const changed = !before || before.state !== update.state;
        if (changed) S.runs = (await api("/api/runs")).runs;
        again = ACTIVE.includes(update.state);
        if (!again) S.run = await api("/api/runs/" + id);
        if (S.step === 3 && (changed || update.events.length || !again)) render();
        else if (S.step === 4 && !again) render();
      } catch (e) { fail(e); }
      if (again && S.runId === id) S.poll = setTimeout(tick, 1000);
    };
    tick();
  }

  function runTable(withCheckbox) {
    const rows = S.runs.filter(r => !S.split || r.split_id === S.split.id);
    if (!rows.length) return note("There are no runs on this split yet.");
    return table([withCheckbox ? "Compare" : "Run", "Library", "State", "Started", "Details"], rows.map(r => [
      withCheckbox
        ? el("input", { type: "checkbox", checked: S.picked.has(r.id), disabled: r.state !== "succeeded",
            "aria-label": "Compare run " + r.id,
            onchange: e => e.target.checked ? S.picked.add(r.id) : S.picked.delete(r.id) })
        : el("button", { class: "font-mono text-blue-600 underline", onclick: act(() => watch(r.id)) }, r.id),
      r.library, r.state, r.started || "waiting", r.error || r.id]));
  }

  function eventList() {
    if (!S.events.length) return note("There are no events yet.");
    return table(["Time", "Source", "What happened", "Evidence"], S.events.map(e => [
      num(e.elapsed_s, 1) + " s", badge(e.source, SOURCE_STYLE[e.source]),
      el("div", {}, e.message, e.rule ? el("div", { class: "text-slate-500" }, "Rule: " + e.rule) : null,
        Object.keys(e.data).length ? el("details", {}, el("summary", { class: "cursor-pointer text-slate-500" }, "Details"),
          el("pre", { class: "whitespace-pre-wrap font-mono text-[11px]" }, JSON.stringify(e.data, null, 1))) : null),
      e.evidence ? fileButton(e.evidence) : "our measurement"]));
  }

  function viewRun() {
    const current = S.runs.find(r => r.id === S.runId);
    return [
      current ? card("Run " + current.id + " - " + current.library,
        el("div", {}, badge(current.state)),
        current.error ? note(current.error, true) : null,
        note("Source labels: 'library' comes from the library's logs or API, 'measured' comes from our own measurements, and 'derived' follows the rule shown. A library's search can't be paused midway, but you can cancel it."),
        el("div", { class: "flex gap-2" },
          ACTIVE.includes(current.state)
            ? el("button", { class: BUTTON, onclick: act(() => post("/api/runs/" + current.id + "/cancel")) }, "Cancel run")
            : el("button", { class: PRIMARY, onclick: act(() => go(4)) }, "Inspect this run")),
        eventList()) : note("Start a run in step 2, or choose one below."),
      card("Runs" + (S.split ? " on split " + S.split.id : ""), note("Only one job uses the CPU at a time. The others wait."), runTable(false)),
    ];
  }

  // ---------------------------------------------------------- 4. inspect
  function fileButton(name) {
    const id = S.runId;
    return el("button", { class: "font-mono text-blue-600 underline", onclick: act(async () => {
      const text = await api("/api/runs/" + id + "/files/" + encodeURIComponent(name));
      const box = document.getElementById("lab-file");
      if (!box) { await go(4); return fileButton(name).click(); }
      box.replaceChildren(card("Raw file: " + name,
        el("pre", { class: "max-h-96 overflow-auto p-3 rounded bg-slate-900 text-slate-100 text-[11px] whitespace-pre-wrap" },
          typeof text === "string" ? text : JSON.stringify(text, null, 2))));
      box.scrollIntoView({ block: "nearest" });
    }) }, name);
  }

  function anyTable(rows) {
    const columns = [...new Set(rows.flatMap(r => Object.keys(r)))];
    return table(columns, rows.map(r => columns.map(c => r[c])));
  }

  function viewInspect() {
    if (!S.run) return [note("Choose a finished run in step 3 first."), card("Runs", runTable(false))];
    const { status, config, result, trace, error, files } = S.run;
    const parts = [card("Run " + status.id + " - " + status.library,
      el("div", {}, badge(status.state)),
      el("details", { class: "text-xs" }, el("summary", { class: "cursor-pointer" }, "Settings used"),
        el("pre", { class: "font-mono text-[11px] whitespace-pre-wrap" }, JSON.stringify(config.controls, null, 2))),
      el("div", { class: "text-xs flex flex-wrap gap-3" }, el("span", {}, "Raw files:"), files.map(fileButton))),
      el("div", { id: "lab-file" })];
    if (!result) {
      parts.push(card("No scores",
        note(status.error || "This run hasn't produced a result. Runs that fail or are cancelled never show scores.", true),
        error ? el("pre", { class: "max-h-80 overflow-auto text-[11px] whitespace-pre-wrap" }, error.traceback) : null));
      return parts;
    }
    parts.push(card("Test results",
      table(["Metric", "Score"], Object.entries(result.test_scores).map(([k, v]) =>
        [k + (k === result.primary_metric ? " (main metric)" : ""), num(v)])),
      note("Training took " + num(result.timing.fit_seconds, 1) + " s" +
        (result.timing.requested_seconds ? " (time limit setting: " + result.timing.requested_seconds + " s)" : "") +
        ". Predicting " + result.timing.test_rows + " test rows took " +
        num(result.timing.test_predict_seconds * 1000, 1) + " ms. Python " + result.environment.python + ", CPU only.")));

    parts.push(card("How the library got here",
      trace.validation ? note("Validation method: " + trace.validation + ". " + (trace.loss_meaning || "")) : null,
      trace.chosen_trial !== undefined && trace.chosen_trial !== null ? note("Chosen trial: " + trace.chosen_trial) : null,
      Object.entries(trace).filter(([, v]) => Array.isArray(v) && v.length && typeof v[0] === "object").map(([k, v]) =>
        el("div", { class: "space-y-1" }, el("h4", { class: "text-xs font-semibold text-slate-700" },
          k.replace(/_/g, " ") + " (" + v.length + ")"), anyTable(v))),
      el("h4", { class: "text-xs font-semibold text-slate-700" }, "Final model: " + trace.final_model.name),
      el("pre", { class: "max-h-60 overflow-auto text-[11px] whitespace-pre-wrap" }, trace.final_model.description || ""),
      (trace.not_available || []).map(n => note("Not available: " + n, true))));

    const signal = S.split && S.split.id === status.split_id ? S.split.known_signal : null;
    const label = name => !signal ? "" : signal.used_in_formula.includes(name) ? "used in the formula"
      : signal.related_columns.includes(name) ? "related to a formula column" : "not used in the formula";
    const importance = result.explanation;
    parts.push(card("What the final model uses (permutation importance)",
      note("Each column was shuffled " + importance.repeats + " times on " + importance.rows_used +
        " test rows. The number shows how much worse " + importance.metric +
        " became. Values near zero may be noise, and related columns can hide each other. This isn't SHAP, and it doesn't prove cause and effect."),
      table(["Column", "Importance", "Variation (std)", signal ? "In the synthetic formula?" : ""],
        importance.features.map(f => [f.feature, num(f.importance), num(f.std), label(f.feature)]))));

    const predictBox = el("div", { class: "space-y-3" }, note("Loading the columns..."));
    parts.push(card("Try a prediction", predictBox));
    api("/api/splits/" + status.split_id).then(split => buildPredict(predictBox, status.id, split))
      .catch(e => predictBox.replaceChildren(note(e.message, true)));
    parts.push(card("Trace", eventList()));
    return parts;
  }

  function buildPredict(box, runId, split) {
    const inputs = split.features.map(f => ({ name: f.name, input: el("input", {
      class: INPUT, type: f.kind === "numeric" ? "number" : "text", step: "any", value: f.typical }) }));
    const output = el("div", { class: "space-y-2" });
    box.replaceChildren(
      note("The boxes start with typical training values. Leave one empty to make it missing. The saved model is loaded in a new process."),
      el("div", { class: "grid grid-cols-2 md:grid-cols-4 gap-3" }, inputs.map(i => field(i.name, i.input))),
      el("button", { class: PRIMARY, onclick: act(async () => {
        output.replaceChildren(note("Loading the saved model..."));
        try {
          const r = await post("/api/runs/" + runId + "/predict", {
            inputs: Object.fromEntries(inputs.map(i => [i.name, i.input.value])) });
          output.replaceChildren(
            el("div", { class: "text-sm font-bold text-slate-900" }, split.target + ": " + show(r.prediction)),
            r.probabilities ? table(["Class", "Model probability"],
              Object.entries(r.probabilities).map(([k, v]) => [k, num(v)])) : "",
            note("Measured: startup and model loading " + r.startup_ms + " ms, prediction " + r.predict_ms + " ms."),
            note("What-if: each value is replaced with its typical training value, one at a time. A positive effect means your value raised the prediction for '" +
              r.what_if.explains + "'. This isn't SHAP."),
            table(["Column", "Typical value", "Effect"],
              r.what_if.changes.map(c => [c.feature, c.typical_value, num(c.effect)])));
        } catch (e) {
          output.replaceChildren();
          throw e;
        }
      }) }, "Predict"), output);
  }

  // ---------------------------------------------------------- 5. compare
  function viewCompare() {
    const output = el("div", { class: "space-y-3" });
    return [card("Compare runs on the same split",
      note(S.split ? "Showing runs on split " + S.split.id + "."
                   : "Showing runs from every split. Only runs on the same split can be compared."),
      runTable(true),
      el("button", { class: PRIMARY, onclick: act(async () => {
        output.replaceChildren();
        const ids = [...S.picked].filter(id => !S.split || S.runs.some(r => r.id === id && r.split_id === S.split.id));
        const c = await api("/api/compare?ids=" + ids.join(","));
        const metrics = Object.keys(c.runs[0].test_scores);
        output.replaceChildren(
          note("Sorted by " + c.primary_metric + " (" + (c.higher_is_better ? "higher" : "lower") + " is better)."),
          table(["Run", "Library", ...metrics, "Training (s)", "Settings"], c.runs.map(r => [
            r.run_id, r.library, ...metrics.map(m => num(r.test_scores[m])), num(r.timing.fit_seconds, 1),
            el("details", {}, el("summary", { class: "cursor-pointer" }, "Show"),
              el("pre", { class: "text-[11px] whitespace-pre-wrap" }, JSON.stringify(r.controls, null, 1)))])),
          note(c.warning, true));
      }) }, "Compare selected runs"), output)];
  }

  window.Lab = { open };
})();
