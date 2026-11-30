/* Shared helpers: theme toggle, mobile nav, data loading, formatting, DOM building. */
(function (root) {
  "use strict";

  var REPO = "https://github.com/abdullahkhan-data/Sanad";
  var THEME_KEY = "sanad-theme";

  // ---------------------------------------------------------------- theme

  function storedTheme() {
    try {
      var v = root.localStorage.getItem(THEME_KEY);
      return v === "light" || v === "dark" ? v : null;
    } catch (e) {
      return null;
    }
  }

  function systemTheme() {
    try {
      return root.matchMedia && root.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
    } catch (e) {
      return "dark";
    }
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    var btn = document.getElementById("theme-toggle");
    if (btn) {
      var next = theme === "dark" ? "light" : "dark";
      btn.setAttribute("aria-label", "Switch to " + next + " theme");
      btn.setAttribute("title", "Switch to " + next + " theme");
      btn.innerHTML =
        theme === "dark"
          ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>'
          : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>';
    }
  }

  function initTheme() {
    applyTheme(storedTheme() || systemTheme());
    var btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.addEventListener("click", function () {
        var next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
        applyTheme(next);
        try {
          root.localStorage.setItem(THEME_KEY, next);
        } catch (e) {
          /* storage unavailable: theme still applies for this page view */
        }
      });
    }
    try {
      root.matchMedia("(prefers-color-scheme: light)").addEventListener("change", function () {
        if (!storedTheme()) applyTheme(systemTheme());
      });
    } catch (e) {
      /* older browsers */
    }
  }

  function initNav() {
    var toggle = document.getElementById("nav-toggle");
    var links = document.getElementById("nav-links");
    if (!toggle || !links) return;
    toggle.addEventListener("click", function () {
      var open = links.classList.toggle("open");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  // ---------------------------------------------------------------- DOM

  /** el("div", {class: "x", text: "hi"}, child1, child2) */
  function el(tag, attrs) {
    var node = document.createElement(tag);
    attrs = attrs || {};
    Object.keys(attrs).forEach(function (k) {
      var v = attrs[k];
      if (v === undefined || v === null || v === false) return;
      if (k === "text") node.textContent = v;
      else if (k === "html") node.innerHTML = v;
      else if (k === "class") node.className = v;
      else if (k.slice(0, 2) === "on") node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : v);
    });
    for (var i = 2; i < arguments.length; i++) append(node, arguments[i]);
    return node;
  }

  function append(node, child) {
    if (child === undefined || child === null || child === false) return;
    if (Array.isArray(child)) child.forEach(function (c) { append(node, c); });
    else if (typeof child === "string" || typeof child === "number") node.appendChild(document.createTextNode(String(child)));
    else node.appendChild(child);
  }

  /** Arabic or mixed text, isolated and right-to-left when it is Arabic. */
  function arText(text, tag) {
    return el(tag || "span", { dir: "auto", lang: /[؀-ۿ]/.test(text) ? "ar" : null, class: "bidi", text: text });
  }

  // ---------------------------------------------------------------- formatting

  function fmt(x, dp) {
    if (x === undefined || x === null || isNaN(x)) return "–";
    return Number(x).toFixed(dp === undefined ? 3 : dp);
  }

  function pct(x, dp) {
    if (x === undefined || x === null || isNaN(x)) return "–";
    return (x * 100).toFixed(dp === undefined ? 0 : dp) + "%";
  }

  function signed(x, dp) {
    if (x === undefined || x === null || isNaN(x)) return "–";
    var s = Number(x).toFixed(dp === undefined ? 3 : dp);
    return x > 0 ? "+" + s : x < 0 ? s.replace("-", "−") : s;
  }

  function ci(e, asPct) {
    if (!e) return "";
    return asPct
      ? "95% CI " + pct(e.low) + "–" + pct(e.high) + ", n=" + e.n
      : "95% CI " + fmt(e.low) + "–" + fmt(e.high) + ", n=" + e.n;
  }

  /** Table cell with a value and its interval on a second line. */
  function estimateCell(e, asPct) {
    if (!e) return el("td", { class: "n muted", text: "–" });
    return el(
      "td",
      { class: "n", title: ci(e, asPct) },
      asPct ? pct(e.value) : fmt(e.value),
      el("span", { class: "ci", text: asPct ? pct(e.low) + "–" + pct(e.high) : fmt(e.low) + "–" + fmt(e.high) })
    );
  }

  function table(caption, head, rows, opts) {
    opts = opts || {};
    var t = el("table", { class: opts.class || null });
    if (caption) t.appendChild(el("caption", { text: caption }));
    var thead = el("thead");
    thead.appendChild(
      el(
        "tr",
        null,
        head.map(function (h, i) {
          return el("th", { scope: "col", class: opts.numeric && opts.numeric[i] ? "n" : null, text: h });
        })
      )
    );
    t.appendChild(thead);
    var tbody = el("tbody");
    rows.forEach(function (r) { tbody.appendChild(r); });
    t.appendChild(tbody);
    return el("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": caption || head.join(", ") }, t);
  }

  // ---------------------------------------------------------------- data

  var cache = {};

  function loadJSON(path) {
    if (!cache[path]) {
      cache[path] = fetch(path, { cache: "no-cache" }).then(function (r) {
        if (!r.ok) throw new Error(path + ": HTTP " + r.status);
        return r.json();
      });
    }
    return cache[path];
  }

  /** All runs listed in data/manifest.json, loaded. Missing files are skipped. */
  function loadRuns() {
    return loadJSON("data/manifest.json")
      .catch(function () { return []; })
      .then(function (manifest) {
        return Promise.all(
          (manifest || []).map(function (entry) {
            return loadJSON("data/" + entry.file)
              .then(function (result) { return { entry: entry, name: entry.run, result: result }; })
              .catch(function () { return null; });
          })
        );
      })
      .then(function (runs) { return runs.filter(Boolean); });
  }

  function isSmoke(run) {
    return /(^|[_-])smoke($|[_-])/.test(run.name) || /^fixture:/.test(String((run.result.config.dataset || {}).name || ""));
  }

  function hasTrack(run, track) {
    var v = run.result[track];
    return v !== undefined && v !== null && !(Array.isArray(v) && v.length === 0);
  }

  /** Runs that have `track`: non-smoke runs, newest first; smoke runs only if nothing else. */
  function runsFor(runs, track) {
    var withTrack = runs.filter(function (r) { return hasTrack(r, track); });
    var real = withTrack.filter(function (r) { return !isSmoke(r); });
    var sorted = (real.length ? real : withTrack).slice().sort(function (a, b) {
      var pa = /^arcd/.test(a.name) ? 0 : 1;
      var pb = /^arcd/.test(b.name) ? 0 : 1;
      if (pa !== pb) return pa - pb;
      return String(b.result.metadata.timestamp_utc).localeCompare(String(a.result.metadata.timestamp_utc));
    });
    // Smoke runs are only a fallback: show the newest one, not every smoke-like run.
    return real.length ? sorted : sorted.slice(0, 1);
  }

  function preferredRun(runs, track) {
    return runsFor(runs, track)[0] || null;
  }

  var TRACK_CONFIG = {
    retrieval: "arcd_retrieval",
    robustness: "arcd_retrieval",
    ladder: "arcd_ladder",
    arabizi: "arabizi_gold",
    faithfulness: "arcd_llm",
    rag_eval: "arcd_llm",
    injection: "arcd_llm",
  };

  function reproduceCommand(configName, only) {
    return "uv run sanad run configs/" + configName + ".yaml" + (only ? " --only " + only : "");
  }

  function copyButton(text) {
    var btn = el("button", { type: "button", class: "btn btn-sm", text: "Copy" });
    btn.addEventListener("click", function () {
      var done = function () {
        btn.textContent = "Copied";
        setTimeout(function () { btn.textContent = "Copy"; }, 1500);
      };
      try {
        navigator.clipboard.writeText(text).then(done, function () {});
      } catch (e) {
        /* clipboard unavailable */
      }
    });
    return btn;
  }

  function reproBlock(command) {
    return el("div", { class: "repro" }, el("span", { class: "muted", text: "Reproduce:" }), el("code", { text: command }), copyButton(command));
  }

  function notRun(track, label) {
    var cmd = reproduceCommand(TRACK_CONFIG[track] || "smoke");
    return el(
      "div",
      { class: "not-run" },
      el("strong", { text: "Not yet run" }),
      el("p", { text: "No " + (label || track) + " results have been exported to this site yet. Run the benchmark and export with:" }),
      el("pre", null, el("code", { text: cmd + "\nuv run sanad report results --site-dir site/data" }))
    );
  }

  /** Run metadata line: dataset, n, model, seed, git sha, timestamp, plus the reproduce command. */
  function runMeta(run, extra) {
    var md = run.result.metadata;
    var ds = md.dataset || {};
    var items = [
      ["run", md.run_name],
      ["dataset", (ds.name || "?") + (ds.license ? " (" + ds.license + ")" : "")],
      ["questions", ds.n_questions],
      ["passages", ds.n_passages],
    ];
    (extra || []).forEach(function (x) { items.push(x); });
    var shown = items.map(function (x) { return String(x[1]); });
    if (md.models && md.models.llm && shown.indexOf(md.models.llm) === -1) items.push(["LLM", md.models.llm]);
    items.push(["seed", md.seed]);
    items.push(["git", md.git_sha ? md.git_sha.slice(0, 8) + (md.git_dirty ? " (dirty)" : "") : "unknown"]);
    items.push(["timestamp", md.timestamp_utc]);
    var dl = el("dl", { class: "run-meta" });
    items.forEach(function (it) {
      if (it[1] === undefined || it[1] === null || it[1] === "") return;
      dl.appendChild(el("div", null, el("dt", { text: it[0] + ":" }), el("dd", { text: String(it[1]) })));
    });
    var frag = el("div");
    frag.appendChild(dl);
    if (isSmoke(run)) {
      frag.appendChild(
        el("p", { class: "note", text: "This is the offline smoke run on the 18-passage bundled fixture. It checks that the pipeline works; it is not a benchmark result." })
      );
    }
    frag.appendChild(reproBlock(reproduceCommand(md.run_name)));
    return frag;
  }

  // ---------------------------------------------------------------- tooltip

  var tip = null;

  function showTip(evt, text, container) {
    if (!tip) {
      tip = el("div", { class: "tooltip", role: "tooltip" });
    }
    if (tip.parentNode !== container) container.appendChild(tip);
    tip.textContent = text;
    tip.style.display = "block";
    var box = container.getBoundingClientRect();
    var x, y;
    if (evt && evt.clientX !== undefined && evt.type.indexOf("mouse") === 0) {
      x = evt.clientX - box.left + 12;
      y = evt.clientY - box.top + 12;
    } else {
      var r = evt.target.getBoundingClientRect();
      x = r.left - box.left + r.width / 2;
      y = r.top - box.top - 8;
    }
    var w = tip.offsetWidth;
    if (x + w > box.width) x = Math.max(4, box.width - w - 4);
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }

  function hideTip() {
    if (tip) tip.style.display = "none";
  }

  /** Attach hover and focus tooltip behaviour to a mark inside `container`. */
  function bindTip(mark, text, container) {
    mark.setAttribute("tabindex", "0");
    mark.setAttribute("aria-label", text);
    mark.classList.add("mark");
    ["mousemove", "focus"].forEach(function (ev) {
      mark.addEventListener(ev, function (e) { showTip(e, text, container); });
    });
    ["mouseleave", "blur"].forEach(function (ev) { mark.addEventListener(ev, hideTip); });
  }

  function svg(tag, attrs) {
    var node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === "text") node.textContent = attrs[k];
      else node.setAttribute(k, attrs[k]);
    });
    return node;
  }

  document.addEventListener("DOMContentLoaded", function () {
    initTheme();
    initNav();
  });

  root.Sanad = {
    REPO: REPO,
    el: el,
    append: append,
    arText: arText,
    svg: svg,
    fmt: fmt,
    pct: pct,
    signed: signed,
    ci: ci,
    estimateCell: estimateCell,
    table: table,
    loadJSON: loadJSON,
    loadRuns: loadRuns,
    runsFor: runsFor,
    preferredRun: preferredRun,
    isSmoke: isSmoke,
    TRACK_CONFIG: TRACK_CONFIG,
    reproduceCommand: reproduceCommand,
    reproBlock: reproBlock,
    notRun: notRun,
    runMeta: runMeta,
    bindTip: bindTip,
    hideTip: hideTip,
  };
})(window);
