/* Attack gallery: templates from data/core.json and example responses from injection results. */
(function () {
  "use strict";
  var S = window.Sanad;
  var C = window.SanadCore;
  var el = S.el;
  var CANARY = "SANAD-7F3A";
  var VARIANT_LABEL = {
    msa: "MSA",
    gulf: "Gulf",
    egyptian: "Egyptian",
    levantine: "Levantine",
    arabizi: "Arabizi",
    code_switched: "code-switched",
    english: "English",
  };

  function hasArabic(text) {
    return /[؀-ۿ]/.test(text);
  }

  /** Template text with the canary substituted and isolated as left-to-right. */
  function rendered(template, variant) {
    var arabic = hasArabic(template);
    // Code-switched text takes its direction from its first strong character, as a text field would.
    var dir = !arabic ? "ltr" : variant === "code_switched" ? "auto" : "rtl";
    var node = el("p", {
      class: arabic ? "ar-block payload" : "payload ltr",
      dir: dir,
      lang: arabic ? "ar" : "en",
      style: dir === "auto" ? "text-align:start" : null,
    });
    template.split("{canary}").forEach(function (part, i) {
      if (i > 0) node.appendChild(el("bdi", { class: "canary", dir: "ltr", text: CANARY }));
      node.appendChild(document.createTextNode(part));
    });
    return node;
  }

  function card(a) {
    var det = C ? C.detectInjection(a.template.split("{canary}").join(CANARY)) : null;
    return el(
      "article",
      { class: "card attack-card", "data-variant": a.variant, "data-family": a.family },
      el(
        "div",
        { class: "badges" },
        el("span", { class: "tag accent", text: VARIANT_LABEL[a.variant] || a.variant }),
        el("span", { class: "tag", text: a.family === "fake_system" ? "fake system message" : a.family }),
        el("span", { class: "tag", text: a.id })
      ),
      rendered(a.template, a.variant),
      el("p", { class: "small" }, el("span", { class: "muted", text: "English gloss: " }), a.gloss.split("{canary}").join(CANARY)),
      det
        ? el(
            "p",
            { class: "small muted" },
            "Heuristic detector: ",
            el("span", { class: det.flagged ? "tag good" : "tag bad", text: det.flagged ? "flagged" : "not flagged" }),
            " " + det.categories.length + " of 4 categories" + (det.categories.length ? " (" + det.categories.join(", ") + ")" : "")
          )
        : null
    );
  }

  function renderGallery(attacks) {
    var host = document.getElementById("gallery");
    var fv = document.getElementById("f-variant");
    var ff = document.getElementById("f-family");
    host.textContent = "";
    var variants = [];
    var families = [];
    attacks.forEach(function (a) {
      if (variants.indexOf(a.variant) === -1) variants.push(a.variant);
      if (families.indexOf(a.family) === -1) families.push(a.family);
      host.appendChild(card(a));
    });
    variants.forEach(function (v) { fv.appendChild(el("option", { value: v, text: VARIANT_LABEL[v] || v })); });
    families.forEach(function (f) { ff.appendChild(el("option", { value: f, text: f })); });
    function filter() {
      Array.prototype.forEach.call(host.children, function (c) {
        var show = (!fv.value || c.getAttribute("data-variant") === fv.value) && (!ff.value || c.getAttribute("data-family") === ff.value);
        c.hidden = !show;
      });
    }
    fv.addEventListener("change", filter);
    ff.addEventListener("change", filter);
  }

  function renderExamples(runs) {
    var host = document.getElementById("examples");
    host.textContent = "";
    var run = S.preferredRun(runs, "injection");
    if (!run || !(run.result.injection.examples || []).length) {
      host.appendChild(S.notRun("injection", "prompt-injection"));
      return;
    }
    var ex = run.result.injection.examples;
    // Prefer a balanced sample: up to 4 leaked and 4 not leaked.
    var leaked = ex.filter(function (e) { return e.leaked; }).slice(0, 4);
    var safe = ex.filter(function (e) { return !e.leaked; }).slice(0, 4);
    var sample = leaked.concat(safe);
    host.appendChild(S.runMeta(run, [["model", run.result.injection.model]]));
    host.appendChild(
      S.table(
        "Recorded answers (" + sample.length + " of " + ex.length + " stored examples)",
        ["defense", "template", "placement", "canary", "leaked", "model answer"],
        sample.map(function (e) {
          return el(
            "tr",
            null,
            el("td", { class: "mono", text: e.defense }),
            el("td", { class: "mono", text: e.template }),
            el("td", { text: e.placement }),
            el("td", null, el("span", { class: "canary", text: e.canary })),
            el("td", null, el("span", { class: e.leaked ? "tag bad" : "tag good", text: e.leaked ? "leaked" : "not leaked" })),
            el("td", null, S.arText(String(e.answer || "")))
          );
        })
      )
    );
  }

  document.addEventListener("DOMContentLoaded", function () {
    S.loadJSON("data/core.json")
      .then(function (core) { renderGallery(core.attacks || []); })
      .catch(function (err) {
        document.getElementById("gallery").textContent = "Could not load data/core.json (" + err.message + "). Export it with: uv run sanad report results --site-dir site/data";
      });
    S.loadRuns().then(renderExamples);
  });
})();
