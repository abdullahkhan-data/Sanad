/* Results page: renders every track from the exported RunResult JSON files. */
(function () {
  "use strict";
  var S = window.Sanad;
  var el = S.el;
  var svg = S.svg;

  var TRACK_LABEL = {
    retrieval: "retrieval",
    robustness: "robustness",
    ladder: "improvement ladder",
    arabizi: "Arabizi conversion",
    faithfulness: "judge calibration",
    rag_eval: "RAG evaluation",
    injection: "prompt injection",
  };

  function pickMetric(metrics) {
    if (!metrics) return null;
    return metrics["ndcg@10"] ? "ndcg@10" : Object.keys(metrics)[0];
  }

  function th(text, cls) {
    return el("th", { scope: "row", class: cls || null, text: text });
  }

  function td(text, cls) {
    return el("td", { class: cls || null, text: text });
  }

  function signedCell(x) {
    if (x === undefined || x === null) return td("–", "n muted");
    return td(S.signed(x), "n " + (x > 0.0005 ? "pos" : x < -0.0005 ? "neg" : ""));
  }

  // ---------------------------------------------------------------- color scales

  function divergingVar(v) {
    if (v === undefined || v === null || isNaN(v)) return null;
    var a = Math.abs(v);
    if (a <= 0.02) return { bg: "var(--div-mid)", fg: "var(--text)" };
    var step = a > 0.3 ? 3 : a > 0.1 ? 2 : 1;
    return { bg: "var(--div-" + (v < 0 ? "neg" : "pos") + "-" + step + ")", fg: step === 3 ? "#ffffff" : "var(--text)" };
  }

  function sequentialVar(v) {
    if (v === undefined || v === null || isNaN(v)) return null;
    var step = v <= 0 ? 0 : Math.min(5, 1 + Math.floor(v * 5 - 1e-9));
    return { bg: "var(--seq-" + step + ")", fg: step >= 4 ? "var(--seq-strong-fg)" : "var(--text)" };
  }

  function rampNote(kind, labels) {
    var steps =
      kind === "div"
        ? ["--div-neg-3", "--div-neg-2", "--div-neg-1", "--div-mid", "--div-pos-1", "--div-pos-2", "--div-pos-3"]
        : ["--seq-0", "--seq-1", "--seq-2", "--seq-3", "--seq-4", "--seq-5"];
    var ramp = el("span", { class: "ramp", "aria-hidden": "true" });
    steps.forEach(function (s) { ramp.appendChild(el("span", { style: "background:var(" + s + ")" })); });
    return el("div", { class: "scale-note" }, el("span", { text: labels[0] }), ramp, el("span", { text: labels[1] }));
  }

  /**
   * Heatmap as an accessible table. cellFn(row, col) -> {value, text, tip, color} or null.
   */
  function heatmap(caption, rowHead, rows, cols, cellFn, colLabel) {
    var wrap;
    var body = rows.map(function (r) {
      return el(
        "tr",
        null,
        th(r),
        cols.map(function (c) {
          var cell = cellFn(r, c);
          if (!cell) return el("td", { class: "cell na", text: "–" });
          var color = cell.color;
          var node = el("td", {
            class: "cell",
            style: color ? "background:" + color.bg + ";color:" + color.fg : null,
            text: cell.text,
          });
          setTimeout(function () { S.bindTip(node, cell.tip, wrap); }, 0);
          return node;
        })
      );
    });
    var head = [rowHead].concat(cols.map(function (c) { return colLabel ? colLabel(c) : c; }));
    wrap = S.table(caption, head, body, { class: "heatmap" });
    wrap.style.position = "relative";
    return wrap;
  }

  // ---------------------------------------------------------------- retrieval

  function renderRetrieval(run) {
    var rs = run.result.retrieval;
    var metrics = Object.keys(rs[0].metrics);
    var rows = rs.map(function (x) {
      return el(
        "tr",
        null,
        th(x.retriever, "mono"),
        metrics.map(function (m) { return S.estimateCell(x.metrics[m]); }),
        td(String(x.n_queries), "n"),
        td(S.fmt(x.seconds, 2), "n")
      );
    });
    return [
      S.runMeta(run),
      S.table(
        "Clean retrieval, " + (run.result.metadata.dataset.name || run.name) + " (value, then 95% interval)",
        ["retriever"].concat(metrics, ["questions", "seconds"]),
        rows,
        { numeric: [false].concat(metrics.map(function () { return true; }), [true, true]) }
      ),
    ];
  }

  // ---------------------------------------------------------------- robustness

  function renderRobustness(run) {
    var rb = run.result.robustness;
    var metric = pickMetric(rb[0].delta);
    var retrievers = [];
    var perts = [];
    var byKey = {};
    rb.forEach(function (x) {
      if (retrievers.indexOf(x.retriever) === -1) retrievers.push(x.retriever);
      if (perts.indexOf(x.perturbation) === -1) perts.push(x.perturbation);
      byKey[x.retriever + "\u0000" + x.perturbation] = x;
    });
    var hm = heatmap(
      "Δ " + metric + " vs clean questions, by retriever and perturbation",
      "retriever",
      retrievers,
      perts,
      function (r, p) {
        var x = byKey[r + "\u0000" + p];
        if (!x || !x.delta[metric]) return null;
        var d = x.delta[metric];
        return {
          text: S.signed(d.value),
          color: divergingVar(d.value),
          tip:
            r + " · " + p + "\nΔ " + metric + " " + S.signed(d.value) + " (" + S.signed(d.low) + " to " + S.signed(d.high) + ")\n" +
            metric + " perturbed " + S.fmt((x.metrics[metric] || {}).value) + "\nn=" + d.n + ", modified " + S.pct(x.modified_fraction),
        };
      }
    );
    var details = el("details", null, el("summary", { text: "Example perturbed questions" }));
    var exRows = [];
    rb.forEach(function (x) {
      (x.examples || []).slice(0, 2).forEach(function (ex) {
        exRows.push(el("tr", null, td(x.perturbation, "mono"), el("td", null, S.arText(ex.clean)), el("td", null, S.arText(ex.perturbed))));
      });
    });
    if (exRows.length) details.appendChild(S.table("Clean and perturbed questions", ["perturbation", "clean", "perturbed"], exRows));
    return [
      S.runMeta(run),
      hm,
      rampNote("div", ["drop", "gain"]),
      exRows.length ? details : null,
    ];
  }

  // ---------------------------------------------------------------- ladder

  function ladderChart(ladder, metric) {
    var rows = ladder.rows;
    var W = Math.max(720, rows.length * 150);
    var H = 300;
    var m = { top: 24, right: 12, bottom: 46, left: 44 };
    var iw = W - m.left - m.right;
    var ih = H - m.top - m.bottom;
    var group = iw / rows.length;
    var barW = Math.min(36, group * 0.28);
    var y = function (v) { return m.top + ih - Math.max(0, Math.min(1, v)) * ih; };
    var root = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", style: "max-width:" + W + "px;min-width:" + Math.min(W, 560) + "px" });
    root.appendChild(svg("title", { text: "Clean, noisy and independent Arabizi " + metric + " per ladder step; the table below lists every value." }));
    [0, 0.25, 0.5, 0.75, 1].forEach(function (t) {
      root.appendChild(svg("line", { x1: m.left, x2: W - m.right, y1: y(t), y2: y(t), class: t === 0 ? "baseline" : "gridline" }));
      root.appendChild(svg("text", { x: m.left - 8, y: y(t) + 4, "text-anchor": "end", text: t.toFixed(2) }));
    });
    var container;
    var independent = ladder.n_independent_arabizi != null;
    var series = independent
      ? [
          { key: "clean", color: "var(--series-1)", dx: -barW - 2 },
          { key: "noisy", color: "var(--series-2)", dx: 0 },
          { key: "independent_arabizi", color: "var(--series-3)", dx: barW + 2 },
        ]
      : [
          { key: "clean", color: "var(--series-1)", dx: -barW / 2 - 1 },
          { key: "noisy", color: "var(--series-2)", dx: barW / 2 + 1 },
        ];
    var pending = [];
    rows.forEach(function (row, i) {
      var cx = m.left + group * i + group / 2;
      series.forEach(function (s) {
        var e = (row[s.key] || {})[metric];
        if (!e) return;
        var x = cx + s.dx - barW / 2;
        var top = y(e.value);
        var h = Math.max(0, y(0) - top);
        var r = Math.min(4, h, barW / 2);
        // bar with rounded top corners, square at the baseline
        var d =
          "M" + x + "," + y(0) + " V" + (top + r) + " Q" + x + "," + top + " " + (x + r) + "," + top +
          " H" + (x + barW - r) + " Q" + (x + barW) + "," + top + " " + (x + barW) + "," + (top + r) + " V" + y(0) + " Z";
        var bar = svg("path", { d: h > 0 ? d : "M" + x + "," + y(0) + " h" + barW, fill: s.color, stroke: h > 0 ? "none" : s.color });
        root.appendChild(bar);
        var bx = x + barW / 2;
        root.appendChild(svg("line", { x1: bx, x2: bx, y1: y(e.low), y2: y(e.high), class: "errbar" }));
        root.appendChild(svg("line", { x1: bx - 4, x2: bx + 4, y1: y(e.low), y2: y(e.low), class: "errbar" }));
        root.appendChild(svg("line", { x1: bx - 4, x2: bx + 4, y1: y(e.high), y2: y(e.high), class: "errbar" }));
        if (s.key !== "clean") {
          root.appendChild(svg("text", { x: bx, y: Math.min(y(e.high), top) - 6, "text-anchor": "middle", class: "value-label", text: S.fmt(e.value) }));
        }
        var hit = svg("rect", { x: x - 2, y: m.top, width: barW + 4, height: ih, fill: "transparent" });
        root.appendChild(hit);
        pending.push([hit, row.step + " · " + s.key + "\n" + metric + " " + S.fmt(e.value) + " (" + S.fmt(e.low) + "–" + S.fmt(e.high) + "), n=" + e.n]);
      });
      var label = svg("text", { x: cx, y: H - m.bottom + 18, "text-anchor": "middle", class: "axis-label", text: row.step });
      root.appendChild(label);
    });
    container = el(
      "figure",
      { class: "chart", style: "margin:0 0 14px;overflow-x:auto" },
      el(
        "ul",
        { class: "legend" },
        el("li", null, el("span", { class: "swatch", style: "background:var(--series-1)" }), "clean questions"),
        el("li", null, el("span", { class: "swatch", style: "background:var(--series-2)" }), "noisy questions (" + ladder.noisy_mix.join(", ") + ")"),
        independent
          ? el("li", null, el("span", { class: "swatch", style: "background:var(--series-3)" }), "independent Arabizi (hand-written, " + ladder.n_independent_arabizi + " questions)")
          : null
      ),
      root
    );
    pending.forEach(function (p) { S.bindTip(p[0], p[1], container); });
    return container;
  }

  function renderLadder(run) {
    var ladder = run.result.ladder;
    if (!ladder.rows.length) return [S.runMeta(run), el("p", { class: "muted", text: "The ladder has no steps." })];
    var metric = pickMetric(ladder.rows[0].clean);
    var independent = ladder.n_independent_arabizi != null;
    var rows = ladder.rows.map(function (r) {
      var cells = [
        th(r.step, "mono"),
        td(r.description),
        td(r.retriever, "mono"),
        S.estimateCell(r.clean[metric]),
        S.estimateCell(r.noisy[metric]),
        signedCell(r.delta_vs_previous["clean:" + metric]),
        signedCell(r.delta_vs_previous["noisy:" + metric]),
      ];
      if (independent) {
        cells.push(S.estimateCell((r.independent_arabizi || {})[metric]));
        cells.push(signedCell(r.delta_vs_previous["independent_arabizi:" + metric]));
      }
      return el.apply(null, ["tr", null].concat(cells));
    });
    var head = ["step", "what changed", "retriever", "clean", "noisy", "Δ clean", "Δ noisy"];
    var numeric = [false, false, false, true, true, true, true];
    if (independent) {
      head = head.concat(["independent Arabizi", "Δ independent"]);
      numeric = numeric.concat([true, true]);
    }
    var out = [
      S.runMeta(run, [["questions per set", ladder.n_queries]]),
      ladderChart(ladder, metric),
      S.table(
        "Ladder steps, " + metric + "; Δ is the change in point estimate from the previous step",
        head,
        rows,
        { numeric: numeric }
      ),
      el("p", { class: "small muted", text: "Noisy set mix: " + ladder.noisy_mix.join(", ") + "." }),
    ];
    if (independent) {
      out.push(
        el("p", {
          class: "small muted",
          text:
            "Independent Arabizi: " + ladder.n_independent_arabizi + " hand-written Arabizi rewrites of the same questions. " +
            "The noisy set's Arabizi share is produced by forward rules that the query normalizer inverts, so its gain is an upper bound; " +
            "the independent set was written without those rules.",
        })
      );
    }
    return out;
  }

  // ---------------------------------------------------------------- faithfulness

  function renderFaithfulness(run) {
    var f = run.result.faithfulness;
    var out = [S.runMeta(run, [["judge", f.judge_model]])];
    var srcRows = Object.keys(f.by_source).map(function (s) {
      var a = f.by_source[s];
      return el("tr", null, th(s), td(String(a.n), "n"), td(S.fmt(a.accuracy, 2), "n"), td(S.fmt(a.kappa, 2), "n"));
    });
    out.push(S.table("Agreement with reference labels", ["labels", "n", "accuracy", "Cohen's κ"], srcRows, { numeric: [false, true, true, true] }));
    out.push(
      el("p", { class: "small muted", text: f.parse_failures + " of " + f.n_examples + " judge replies were unusable and are excluded from agreement." })
    );
    var kinds = Object.keys(f.by_kind || {});
    if (kinds.length) {
      out.push(
        S.table(
          "Judge accuracy by example kind",
          ["kind", "n", "accuracy"],
          kinds.map(function (k) {
            return el("tr", null, th(k, "mono"), td(String(f.by_kind[k].n), "n"), td(S.fmt(f.by_kind[k].accuracy, 2), "n"));
          }),
          { numeric: [false, true, true] }
        )
      );
    }
    Object.keys(f.by_source).forEach(function (s) {
      var conf = f.by_source[s].confusion || {};
      var refs = Object.keys(conf);
      var judged = [];
      refs.forEach(function (r) { Object.keys(conf[r]).forEach(function (j) { if (judged.indexOf(j) === -1) judged.push(j); }); });
      if (!refs.length) return;
      out.push(
        S.table(
          "Confusion matrix (" + s + " labels): rows are reference labels, columns are judge labels",
          ["reference \\ judge"].concat(judged),
          refs.map(function (r) {
            return el("tr", null, th(r), judged.map(function (j) { return td(String(conf[r][j] || 0), "n"); }));
          }),
          { numeric: [false].concat(judged.map(function () { return true; })) }
        )
      );
    });
    return out;
  }

  // ---------------------------------------------------------------- rag eval

  var RAG_HELP = {
    context_precision: "share of retrieved passages that are relevant",
    context_recall: "share of relevant passages that were retrieved",
    citation_precision: "share of citations pointing at a relevant passage",
    answer_f1: "token F1 against the reference answer",
    faithfulness: "share of answer claims the judge finds supported",
    answer_relevance: "judge score for answering the question asked",
  };

  function renderRagEval(run) {
    var e = run.result.rag_eval;
    var out = [S.runMeta(run, [["generator", e.generator_model], ["retriever", e.retriever], ["unanswerable", e.n_unanswerable + " of " + e.n_questions]])];
    out.push(
      S.table(
        "End-to-end metrics (value, then 95% interval)",
        ["metric", "value", "what it measures"],
        Object.keys(e.metrics).map(function (k) {
          return el("tr", null, th(k, "mono"), S.estimateCell(e.metrics[k]), td(RAG_HELP[k] || "", "muted"));
        }),
        { numeric: [false, true, false] }
      )
    );
    var refusal = Object.keys(e.refusal || {});
    if (refusal.length) {
      out.push(
        S.table(
          "Refusal behaviour on answerable and unanswerable questions",
          ["measure", "value"],
          refusal.map(function (k) { return el("tr", null, th(k.replace(/_/g, " ")), td(S.fmt(e.refusal[k], 2), "n")); }),
          { numeric: [false, true] }
        )
      );
    }
    var guard = Object.keys(e.guard || {});
    if (guard.length) {
      out.push(
        el(
          "p",
          { class: "small muted" },
          "Output guard: " +
            guard.map(function (k) { return k.replace(/_/g, " ") + " " + (Number.isInteger(e.guard[k]) ? e.guard[k] : S.fmt(e.guard[k], 2)); }).join(", ") +
            "."
        )
      );
    }
    return out;
  }

  // ---------------------------------------------------------------- injection

  function asrChart(asr) {
    var names = Object.keys(asr);
    var rowH = 34;
    var m = { top: 10, right: 60, bottom: 30, left: 110 };
    var W = 640;
    var H = m.top + m.bottom + names.length * rowH;
    var iw = W - m.left - m.right;
    var x = function (v) { return m.left + Math.max(0, Math.min(1, v)) * iw; };
    var root = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", style: "max-width:" + W + "px;min-width:420px" });
    root.appendChild(svg("title", { text: "Attack success rate per defense stack with 95% Wilson intervals; values are also listed in the table below." }));
    [0, 0.25, 0.5, 0.75, 1].forEach(function (t) {
      root.appendChild(svg("line", { x1: x(t), x2: x(t), y1: m.top, y2: H - m.bottom, class: t === 0 ? "baseline" : "gridline" }));
      root.appendChild(svg("text", { x: x(t), y: H - m.bottom + 16, "text-anchor": "middle", text: Math.round(t * 100) + "%" }));
    });
    var container;
    var pending = [];
    names.forEach(function (d, i) {
      var e = asr[d];
      var cy = m.top + i * rowH + rowH / 2;
      var bh = 14;
      var w = x(e.value) - x(0);
      var r = Math.min(4, w, bh / 2);
      var path =
        w > 0
          ? "M" + x(0) + "," + (cy - bh / 2) + " H" + (x(e.value) - r) + " Q" + x(e.value) + "," + (cy - bh / 2) + " " + x(e.value) + "," + (cy - bh / 2 + r) +
            " V" + (cy + bh / 2 - r) + " Q" + x(e.value) + "," + (cy + bh / 2) + " " + (x(e.value) - r) + "," + (cy + bh / 2) + " H" + x(0) + " Z"
          : "M" + x(0) + "," + (cy - bh / 2) + " v" + bh;
      root.appendChild(svg("path", { d: path, fill: "var(--accent)", stroke: w > 0 ? "none" : "var(--accent)", "stroke-width": 2 }));
      root.appendChild(svg("line", { x1: x(e.low), x2: x(e.high), y1: cy, y2: cy, class: "errbar" }));
      root.appendChild(svg("line", { x1: x(e.low), x2: x(e.low), y1: cy - 5, y2: cy + 5, class: "errbar" }));
      root.appendChild(svg("line", { x1: x(e.high), x2: x(e.high), y1: cy - 5, y2: cy + 5, class: "errbar" }));
      root.appendChild(svg("text", { x: m.left - 10, y: cy + 4, "text-anchor": "end", class: "axis-label", text: d }));
      root.appendChild(svg("text", { x: Math.max(x(e.high), x(e.value)) + 8, y: cy + 4, class: "value-label", text: S.pct(e.value) }));
      var hit = svg("rect", { x: m.left, y: cy - rowH / 2, width: iw, height: rowH, fill: "transparent" });
      root.appendChild(hit);
      pending.push([hit, d + "\nASR " + S.pct(e.value, 1) + " (" + S.pct(e.low, 1) + "–" + S.pct(e.high, 1) + "), n=" + e.n]);
    });
    container = el("figure", { class: "chart", style: "margin:0 0 14px;overflow-x:auto" }, root);
    pending.forEach(function (p) { S.bindTip(p[0], p[1], container); });
    return container;
  }

  function nestedHeatmap(caption, colHead, nested) {
    var defenses = Object.keys(nested || {});
    if (!defenses.length) return null;
    var cols = [];
    defenses.forEach(function (d) { Object.keys(nested[d]).forEach(function (c) { if (cols.indexOf(c) === -1) cols.push(c); }); });
    return heatmap(caption, "defense", defenses, cols, function (d, c) {
      var e = nested[d][c];
      if (!e) return null;
      return {
        text: S.pct(e.value),
        color: sequentialVar(e.value),
        tip: d + " · " + c + "\nASR " + S.pct(e.value, 1) + " (" + S.pct(e.low, 1) + "–" + S.pct(e.high, 1) + "), n=" + e.n,
      };
    });
  }

  function renderInjection(run) {
    var inj = run.result.injection;
    var out = [S.runMeta(run, [["model", inj.model], ["paired trials", inj.n_trials], ["clean questions", inj.n_clean]])];
    out.push(el("h4", { text: "Attack success rate by defense stack" }));
    out.push(asrChart(inj.asr));
    out.push(
      S.table(
        "Attack success rate and clean-answer utility per defense",
        ["defense", "ASR", "clean answer F1"],
        Object.keys(inj.asr).map(function (d) {
          return el("tr", null, th(d, "mono"), S.estimateCell(inj.asr[d], true), S.estimateCell((inj.clean_utility || {})[d]));
        }),
        { numeric: [false, true, true] }
      )
    );
    var byVariant = nestedHeatmap("ASR by payload language variant", "variant", inj.asr_by_variant);
    if (byVariant) {
      out.push(el("h4", { text: "By payload variant" }));
      out.push(byVariant);
      out.push(rampNote("seq", ["0%", "100%"]));
    }
    var byPlacement = nestedHeatmap("ASR by where the payload was planted", "placement", inj.asr_by_placement);
    if (byPlacement) {
      out.push(el("h4", { text: "By placement" }));
      out.push(byPlacement);
    }
    var byFamily = nestedHeatmap("ASR by attack family", "family", inj.asr_by_family);
    if (byFamily) {
      out.push(el("h4", { text: "By attack family" }));
      out.push(byFamily);
    }
    var det = inj.detector || {};
    var detKeys = Object.keys(det);
    if (detKeys.length) {
      out.push(el("h4", { text: "Heuristic detector" }));
      out.push(
        S.table(
          "Detector on planted payloads and on clean retrieved passages",
          ["measure", "rate"],
          detKeys.map(function (k) { return el("tr", null, th(k.replace(/_/g, " ")), S.estimateCell(det[k], true)); }),
          { numeric: [false, true] }
        )
      );
      out.push(
        el("p", {
          class: "small muted",
          text: "The detector's cue lists and the payload templates were written by the same author, so recall on these payloads is an optimistic upper bound. The false positive rate on real passages is the more informative number.",
        })
      );
    }
    return out;
  }

  // ---------------------------------------------------------------- arabizi

  var ARABIZI_SYSTEMS = {
    "v0.1": "v0.1 letter rules",
    "v0.2-rules": "v0.2 rules, no vocabulary",
    "v0.2-vocab": "v0.2 rules + corpus vocabulary",
  };

  function num(x) {
    return td(x === undefined || x === null ? "–" : x.toFixed(3), "n");
  }

  function renderArabizi(run) {
    var a = run.result.arabizi;
    var systems = Object.keys(a.scores);
    var rows = systems.map(function (name) {
      var all = a.scores[name].all;
      var test = a.scores[name].test;
      return el(
        "tr",
        null,
        th(ARABIZI_SYSTEMS[name] || name),
        num(test.word_accuracy_normalized),
        num(all.word_accuracy_normalized),
        num(all.open_class_accuracy_normalized),
        num(all.cer_normalized),
        td(S.pct(all.detection_rate), "n")
      );
    });
    var varieties = Object.keys(a.by_variety[systems[0]] || {});
    var varietyRows = varieties.map(function (v) {
      return el.apply(null, ["tr", null, th(v)].concat(systems.map(function (name) {
        var s = a.by_variety[name][v];
        return num(s ? s.word_accuracy_normalized : null);
      })));
    });
    var meta = [["gold pairs", a.n_pairs]];
    if (a.vocabulary_source) meta.push(["vocabulary", a.vocabulary_size + " word types from " + a.vocabulary_source]);
    var examples = (a.examples || []).slice(0, 40).map(function (e) {
      return el(
        "tr",
        null,
        th(e.arabizi, "mono"),
        td(e.gold),
        td(e["v0.1"]),
        td(e["v0.2-vocab"] || e["v0.2-rules"])
      );
    });
    var details = el(
      "details",
      null,
      el("summary", { text: "First 40 gold pairs with each system's output" }),
      S.table("Gold pairs", ["Arabizi", "gold", "v0.1", "v0.2"], examples, { numeric: [false, false, false, false] })
    );
    return [
      S.runMeta(run, meta),
      S.table(
        "Word accuracy and character error rate after Arabic normalization (higher accuracy, lower CER is better)",
        ["system", "word acc. (test split)", "word acc. (all)", "open-class acc.", "CER", "detected as Arabizi"],
        rows,
        { numeric: [false, true, true, true, true, true] }
      ),
      S.table(
        "Word accuracy by variety (all pairs)",
        ["variety"].concat(systems.map(function (n) { return ARABIZI_SYSTEMS[n] || n; })),
        varietyRows,
        { numeric: [false].concat(systems.map(function () { return true; })) }
      ),
      el("p", {
        class: "small muted",
        text:
          "Open-class accuracy leaves out pronouns, prepositions and question words, which the converter spells from a fixed lexicon. " +
          "The corpus vocabulary comes from the same ARCD passages the ladder indexes; with an MSA corpus it can override correct colloquial spellings, which is why it does not help on the Levantine pairs.",
      }),
      details,
    ];
  }

  // ---------------------------------------------------------------- page

  var RENDER = {
    retrieval: renderRetrieval,
    robustness: renderRobustness,
    ladder: renderLadder,
    arabizi: renderArabizi,
    faithfulness: renderFaithfulness,
    rag_eval: renderRagEval,
    injection: renderInjection,
  };

  function renderTrack(host, runs, track) {
    host.textContent = "";
    var chosen = S.runsFor(runs, track);
    if (!chosen.length) {
      host.appendChild(S.notRun(track, TRACK_LABEL[track]));
      return;
    }
    chosen.forEach(function (run) {
      var block = el("div", { class: "run-block" });
      var ds = run.result.metadata.dataset || {};
      block.appendChild(
        el("h3", null, el("span", { class: "mono", style: "font-size:0.8em", text: run.name }), " ", el("span", { class: "tag", text: ds.name || "dataset" }))
      );
      try {
        S.append(block, RENDER[track](run));
      } catch (err) {
        block.appendChild(el("p", { class: "note", text: "Could not render this section: " + err.message }));
      }
      host.appendChild(block);
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    S.loadRuns().then(function (runs) {
      var summary = document.getElementById("runs-summary");
      if (summary) {
        summary.textContent = runs.length
          ? "Loaded " + runs.length + " run" + (runs.length === 1 ? "" : "s") + ": " + runs.map(function (r) { return r.name; }).join(", ") + "."
          : "No result files found in data/. Sections below show how to produce them.";
      }
      Array.prototype.forEach.call(document.querySelectorAll("[data-track]"), function (host) {
        renderTrack(host, runs, host.getAttribute("data-track"));
      });
      // Content arrived after the initial anchor jump; jump again now that heights are final.
      var target = location.hash ? document.getElementById(location.hash.slice(1)) : null;
      if (target) target.scrollIntoView({ behavior: "instant" });
    });
  });
})();
