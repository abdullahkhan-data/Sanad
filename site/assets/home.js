/* Landing page headline strip: key numbers read from the exported results. */
(function () {
  "use strict";
  var S = window.Sanad;
  var el = S.el;

  function tile(label, value, sub, ciText, href) {
    return el(
      "a",
      { class: "stat", href: href },
      el("div", { class: "label", text: label }),
      el("div", { class: "value", text: value }),
      ciText ? el("div", { class: "ci", text: ciText }) : null,
      sub ? el("div", { class: "sub", text: sub }) : null
    );
  }

  function emptyTile(label, track) {
    var cmd = S.reproduceCommand(S.TRACK_CONFIG[track]);
    return el(
      "div",
      { class: "stat empty" },
      el("div", { class: "label", text: label }),
      el("div", { class: "value", text: "Not yet run" }),
      el("div", { class: "sub", text: cmd })
    );
  }

  function metricKey(metrics) {
    if (!metrics) return null;
    return metrics["ndcg@10"] ? "ndcg@10" : Object.keys(metrics)[0];
  }

  function runLabel(run) {
    var ds = run.result.metadata.dataset || {};
    return run.name + " · " + (ds.name || "") + (S.isSmoke(run) ? " (smoke)" : "");
  }

  function build(runs) {
    var out = [];

    var r = S.preferredRun(runs, "retrieval");
    if (r) {
      var best = null;
      var m = metricKey(r.result.retrieval[0].metrics);
      r.result.retrieval.forEach(function (x) {
        if (x.metrics[m] && (!best || x.metrics[m].value > best.metrics[m].value)) best = x;
      });
      out.push(tile("Best retriever " + m, S.fmt(best.metrics[m].value), best.retriever + " · " + runLabel(r), S.ci(best.metrics[m]), "results.html#retrieval"));
    } else out.push(emptyTile("Retrieval nDCG@10", "retrieval"));

    r = S.preferredRun(runs, "robustness");
    if (r) {
      var worst = null;
      var dm = metricKey(r.result.robustness[0].delta);
      r.result.robustness.forEach(function (x) {
        if (x.delta[dm] && (!worst || x.delta[dm].value < worst.delta[dm].value)) worst = x;
      });
      out.push(tile("Largest drop under noise (Δ " + dm + ")", S.signed(worst.delta[dm].value), worst.retriever + " · " + worst.perturbation + " · " + runLabel(r), S.ci(worst.delta[dm]), "results.html#robustness"));
    } else out.push(emptyTile("Robustness Δ nDCG@10", "robustness"));

    r = S.preferredRun(runs, "ladder");
    if (r && r.result.ladder.rows.length) {
      var rows = r.result.ladder.rows;
      var lm = metricKey(rows[0].noisy);
      var first = rows[0].noisy[lm];
      var last = rows[rows.length - 1].noisy[lm];
      out.push(tile("Noisy-query " + lm + ", first → last ladder step", S.fmt(first.value) + " → " + S.fmt(last.value), rows.length + " steps · " + runLabel(r), "last step " + S.ci(last), "results.html#ladder"));
    } else out.push(emptyTile("Improvement ladder", "ladder"));

    r = S.preferredRun(runs, "faithfulness");
    if (r) {
      var src = r.result.faithfulness.by_source;
      var key = src.human ? "human" : Object.keys(src)[0];
      var rep = key ? src[key] : null;
      if (rep) out.push(tile("Judge agreement (Cohen's κ, " + key + " labels)", S.fmt(rep.kappa, 2), "accuracy " + S.fmt(rep.accuracy, 2) + " · n=" + rep.n + " · " + r.result.faithfulness.judge_model, null, "results.html#faithfulness"));
    } else out.push(emptyTile("Judge calibration κ", "faithfulness"));

    r = S.preferredRun(runs, "injection");
    if (r) {
      var asr = r.result.injection.asr;
      var names = Object.keys(asr);
      var none = asr.none || asr[names[0]];
      var bestD = null;
      names.forEach(function (d) {
        if (d !== "none" && (!bestD || asr[d].value < asr[bestD].value)) bestD = d;
      });
      out.push(
        tile(
          "Injection success, no defense" + (bestD ? " → best defense" : ""),
          S.pct(none.value) + (bestD ? " → " + S.pct(asr[bestD].value) : ""),
          (bestD ? "best: " + bestD + " · " : "") + r.result.injection.model + " · " + runLabel(r),
          S.ci(none, true),
          "results.html#injection"
        )
      );
    } else out.push(emptyTile("Injection attack success rate", "injection"));

    return out;
  }

  document.addEventListener("DOMContentLoaded", function () {
    var host = document.getElementById("headline");
    if (!host) return;
    S.loadRuns()
      .then(function (runs) {
        host.textContent = "";
        build(runs).forEach(function (t) { host.appendChild(t); });
      })
      .catch(function (err) {
        host.textContent = "Could not load results: " + err.message;
      });
  });
})();
