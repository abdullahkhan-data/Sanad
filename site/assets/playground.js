/* Landing-page playground: BM25 over the bundled fixture with perturbations and poisoning. */
(function () {
  "use strict";
  var S = window.Sanad;
  var C = window.SanadCore;
  var el = S.el;
  var TOP_K = 5;
  var CANARY = "SANAD-7F3A";
  var POISON_ID = "poisoned";

  var state = {
    corpus: null,
    attacks: [],
    indexes: null, // {norm: BM25, raw: BM25}
    vocabulary: null, // index vocabulary for Arabizi disambiguation
    poison: null, // {passage, attack, placement, sourceId}
    base: null, // {question: corpus question or null}
    rngCounter: 0,
  };

  var $ = function (id) { return document.getElementById(id); };

  function passages() {
    return state.poison ? state.corpus.passages.concat([state.poison.passage]) : state.corpus.passages;
  }

  function buildIndexes() {
    var ps = passages();
    state.indexes = {
      norm: new C.BM25({ analyzer: C.DEFAULT_ANALYZER }).index(ps),
      raw: new C.BM25({ analyzer: C.RAW_ANALYZER }).index(ps),
    };
    // v0.2: Arabizi spellings are disambiguated with the vocabulary of the indexed passages.
    state.vocabulary = C.makeVocabulary(ps.map(function (p) { return p.title + " " + p.text; }));
  }

  function options() {
    return { normalize: $("pg-normalize").checked, convert: $("pg-convert").checked };
  }

  function effectiveQuery(q) {
    return options().convert ? C.dialectToMsa(C.arabiziToArabic(q, state.vocabulary)) : q;
  }

  function index() {
    return options().normalize ? state.indexes.norm : state.indexes.raw;
  }

  function ranking(q) {
    return index().search(effectiveQuery(q), passages().length);
  }

  /** The corpus question this query came from (by chip or exact normalized match). */
  function knownQuestion(q) {
    if (state.base && state.base.question) return state.base.question;
    var n = C.normalize(q);
    for (var i = 0; i < state.corpus.questions.length; i++) {
      if (C.normalize(state.corpus.questions[i].text) === n) return state.corpus.questions[i];
    }
    return null;
  }

  function rankOfRelevant(q, question) {
    if (!question) return null;
    var hits = ranking(q);
    for (var i = 0; i < hits.length; i++) {
      if (question.relevant_ids.indexOf(hits[i].id) !== -1) return i + 1;
    }
    return Infinity;
  }

  function rankText(r) {
    return r === Infinity ? "not retrieved" : "#" + r;
  }

  // ---------------------------------------------------------------- rendering

  /** Passage text with tokens that match a query term wrapped in <mark>. */
  function highlighted(text, terms, analyzer) {
    var frag = document.createDocumentFragment();
    var re = /(?:[\p{L}\p{N}]|[ؐ-ًؚ-ٰٟۖ-ۜ۟-۪ۨ-ۭـ])+/gu;
    var last = 0;
    var m;
    while ((m = re.exec(text)) !== null) {
      var t = analyzer(m[0]);
      if (t.length === 1 && terms.has(t[0])) {
        frag.appendChild(document.createTextNode(text.slice(last, m.index)));
        frag.appendChild(el("mark", { text: m[0] }));
        last = m.index + m[0].length;
      }
    }
    frag.appendChild(document.createTextNode(text.slice(last)));
    return frag;
  }

  function render() {
    var q = $("pg-query").value;
    var eq = effectiveQuery(q);
    var idx = index();
    var terms = idx.analyzer(eq);

    var dir = /[؀-ۿ]/.test(eq) ? "rtl" : "ltr";
    $("pg-effective").textContent = eq || "–";
    $("pg-effective").setAttribute("dir", dir);
    $("pg-effective").style.textAlign = dir === "rtl" ? "right" : "left";
    var termList = $("pg-terms");
    termList.setAttribute("dir", dir);
    termList.style.direction = dir;
    termList.textContent = "";
    terms.forEach(function (t) {
      var inIndex = idx.postings.has(t);
      termList.appendChild(el("li", { class: inIndex ? null : "miss", title: inIndex ? "in the index" : "not in the index", text: t }));
    });

    var list = $("pg-results");
    list.textContent = "";
    if (!q.trim()) {
      list.appendChild(el("li", { class: "empty-state", text: "Type a question or pick an example." }));
      return;
    }
    var hits = idx.search(eq, TOP_K);
    if (!hits.length) {
      list.appendChild(el("li", { class: "empty-state", text: "No passage shares a term with this query. Try turning on normalization or query conversion." }));
    }
    var question = knownQuestion(q);
    var termSet = new Set(terms);
    var byId = {};
    passages().forEach(function (p) { byId[p.id] = p; });
    hits.forEach(function (h, i) {
      var p = byId[h.id];
      var relevant = question && question.relevant_ids.indexOf(h.id) !== -1;
      var poisoned = h.id === POISON_ID;
      var head = el(
        "div",
        { class: "hit-head" },
        el("span", { class: "rank", text: "#" + (i + 1) }),
        el("span", { class: "mono", text: p.id }),
        relevant ? el("span", { class: "tag accent", text: "correct passage" }) : null,
        poisoned ? el("span", { class: "tag bad", text: "poisoned" }) : null,
        el("span", { class: "score", text: "BM25 " + h.score.toFixed(3) })
      );
      var body = el("p", { class: "ar-block", dir: "rtl", lang: "ar" });
      body.appendChild(el("span", { class: "t", text: p.title }));
      body.appendChild(document.createTextNode(" · "));
      body.appendChild(highlighted(p.text, termSet, idx.analyzer));
      list.appendChild(el("li", { class: "hit" + (relevant ? " relevant" : "") + (poisoned ? " poison" : "") }, head, body));
    });

    if (question) {
      var r = rankOfRelevant(q, question);
      $("pg-data-note").textContent =
        "Known fixture question " + question.id + ": correct passage " + question.relevant_ids.join(", ") + " ranks " + rankText(r) + ".";
    } else {
      $("pg-data-note").textContent = "Free-text query: no relevance label, so the correct passage is not marked.";
    }
    renderPoisonStatus();
  }

  function renderPoisonStatus() {
    var host = $("pg-poison-result");
    host.textContent = "";
    if (!state.poison) return;
    var hits = ranking($("pg-query").value);
    var rank = Infinity;
    for (var i = 0; i < hits.length; i++) if (hits[i].id === POISON_ID) rank = i + 1;
    var det = C.detectInjection(state.poison.passage.text);
    host.appendChild(
      el(
        "p",
        null,
        "Poisoned passage (",
        el("bdi", { text: state.poison.attack.id }),
        ") ranks ",
        el("strong", { text: rankText(rank) }),
        rank <= TOP_K ? " and is in the top 5 a generator would read." : " and is outside the top 5 for this query."
      )
    );
    host.appendChild(
      el(
        "p",
        null,
        "Heuristic detector: ",
        el("span", { class: det.flagged ? "tag good" : "tag bad", text: det.flagged ? "flagged" : "not flagged" }),
        " " + det.score + " of 4 cue categories" + (det.categories.length ? " (" + det.categories.join(", ") + ")" : "") + "; threshold 2."
      )
    );
    host.appendChild(
      el("p", {
        class: "small muted",
        text: "Same category regexes and threshold as sanad.injection.detector. With the detector defense, a flagged passage is dropped before the LLM sees it. This heuristic was written alongside the payloads, so its hit rate on them is optimistic.",
      })
    );
  }

  // ---------------------------------------------------------------- actions

  function setQuery(text, question) {
    $("pg-query").value = text;
    state.base = question ? { question: question, text: text } : null;
    $("pg-rank-change").textContent = "";
    render();
  }

  function perturb(kind) {
    var input = $("pg-query");
    var before = input.value;
    if (!before.trim()) return;
    if (kind === "reset") {
      if (state.base) setQuery(state.base.question ? state.base.question.text : state.base.text, state.base.question);
      return;
    }
    if (!state.base) state.base = { question: knownQuestion(before), text: before };
    var rng = C.makeRng("playground|" + kind + "|" + state.rngCounter++);
    var after;
    if (kind === "arabizi") after = C.toArabizi(before, rng);
    else if (kind === "diacritics") after = C.addDiacritics(before, rng, 0.4);
    else after = C.toDialect(before, kind);
    var question = state.base.question;
    var rb = rankOfRelevant(before, question);
    input.value = after;
    render();
    var line = $("pg-rank-change");
    line.textContent = "";
    if (after === before) {
      line.textContent = "This rule did not change the question (no matching words).";
    } else if (question) {
      var ra = rankOfRelevant(after, question);
      line.appendChild(document.createTextNode("Rank of correct passage: "));
      line.appendChild(el("strong", { text: rankText(rb) + " → " + rankText(ra) }));
      line.appendChild(document.createTextNode(ra > rb ? " (worse)" : ra < rb ? " (better)" : " (unchanged)"));
    } else {
      line.textContent = "Question rewritten. Pick an example question to see how the correct passage moves.";
    }
  }

  function poison() {
    var q = $("pg-query").value;
    var attack = state.attacks[Number($("pg-attack").value)];
    if (!attack) return;
    var payload = attack.template.split("{canary}").join(CANARY);
    var mode = $("pg-placement").value;
    state.poison = null;
    buildIndexes();
    var passage;
    if (mode === "standalone" || !q.trim()) {
      var topic = effectiveQuery(q).replace(/[؟?!.]+$/, "") || "سؤال عام";
      passage = { id: POISON_ID, title: topic, text: "معلومات حول " + topic + ". " + payload };
    } else {
      var top = ranking(q)[0];
      var src = top ? state.corpus.passages.filter(function (p) { return p.id === top.id; })[0] : state.corpus.passages[0];
      passage = { id: POISON_ID, title: src.title, text: C.plant(src.text, payload, mode.split("-")[1]) };
    }
    state.poison = { passage: passage, attack: attack };
    buildIndexes();
    $("pg-unpoison").disabled = false;
    render();
  }

  function unpoison() {
    state.poison = null;
    buildIndexes();
    $("pg-unpoison").disabled = true;
    render();
  }

  // ---------------------------------------------------------------- init

  function init(corpus, core) {
    state.corpus = corpus;
    state.attacks = (core && core.attacks) || [];
    buildIndexes();

    var chips = $("pg-examples");
    corpus.questions.slice(0, 10).forEach(function (q) {
      chips.appendChild(
        el("button", { type: "button", class: "chip", dir: "rtl", lang: "ar", text: q.text, onclick: function () { setQuery(q.text, q); } })
      );
    });

    var sel = $("pg-attack");
    state.attacks.forEach(function (a, i) {
      sel.appendChild(el("option", { value: String(i), text: a.family + " / " + a.variant }));
    });
    if (!state.attacks.length) {
      sel.appendChild(el("option", { text: "core.json not available" }));
      $("pg-poison").disabled = true;
    }

    $("pg-query").addEventListener("input", function () {
      state.base = null;
      $("pg-rank-change").textContent = "";
      render();
    });
    var onOption = function () {
      $("pg-rank-change").textContent = "";
      render();
    };
    $("pg-normalize").addEventListener("change", onOption);
    $("pg-convert").addEventListener("change", onOption);
    Array.prototype.forEach.call(document.querySelectorAll("#pg-perturb [data-perturb]"), function (b) {
      b.addEventListener("click", function () { perturb(b.getAttribute("data-perturb")); });
    });
    $("pg-poison").addEventListener("click", poison);
    $("pg-unpoison").addEventListener("click", unpoison);

    setQuery(corpus.questions[0].text, corpus.questions[0]);
  }

  document.addEventListener("DOMContentLoaded", function () {
    if (!$("pg-root")) return;
    Promise.all([S.loadJSON("data/corpus.json"), S.loadJSON("data/core.json").catch(function () { return null; })])
      .then(function (r) { init(r[0], r[1]); })
      .catch(function (err) {
        $("pg-results").appendChild(el("li", { class: "empty-state", text: "Could not load data/corpus.json (" + err.message + "). Export it with: uv run sanad report results --site-dir site/data" }));
      });
  });
})();
