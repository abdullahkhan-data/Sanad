/*
 * Sanad core rules, ported from the Python package for the in-browser playground.
 *
 * Mirrors (deterministic parts must match exactly; tests/test_site_parity.py checks this):
 *   src/sanad/normalize.py           -> normalize
 *   src/sanad/analysis.py            -> tokenize, analyze
 *   src/sanad/retrieval/bm25.py      -> BM25
 *   src/sanad/robustness/arabizi.py  -> toArabizi (random choices use makeRng, not Python's RNG)
 *   src/sanad/robustness/dialect.py  -> toDialect
 *   src/sanad/robustness/perturb.py  -> addDiacritics (random)
 *   src/sanad/pipeline/query.py      -> arabiziToArabic, dialectToMsa
 *   src/sanad/injection/detector.py  -> detectInjection
 *   src/sanad/injection/payloads.py  -> plant
 *
 * Classic script: attaches globalThis.SanadCore. No dependencies, no DOM access.
 */
(function (root) {
  "use strict";

  // ------------------------------------------------------------------ normalize.py

  var DIACRITIC_RANGES = [
    [0x0610, 0x061a],
    [0x064b, 0x065f],
    [0x0670, 0x0670],
    [0x06d6, 0x06dc],
    [0x06df, 0x06e8],
    [0x06ea, 0x06ed],
  ];
  var DIACRITICS = new Set();
  DIACRITIC_RANGES.forEach(function (r) {
    for (var cp = r[0]; cp <= r[1]; cp++) DIACRITICS.add(String.fromCodePoint(cp));
  });
  var TATWEEL = "ـ";
  var ALEF_VARIANTS = "آأإٱ"; // آ أ إ ٱ
  var ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩";
  var EXT_ARABIC_INDIC_DIGITS = "۰۱۲۳۴۵۶۷۸۹";

  // Python's str.isspace / re \s set (differs from JS \s: adds \x1c-\x1f and \x85, drops ﻿).
  var WS = "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
  var WS_RUN = new RegExp("[" + WS + "]+", "g");
  var WS_EDGES = new RegExp("^[" + WS + "]+|[" + WS + "]+$", "g");

  var DEFAULT_NORMALIZATION = Object.freeze({
    unicode_nfkc: true,
    strip_diacritics: true,
    strip_tatweel: true,
    unify_alef: true,
    alef_maqsura_to_yaa: true,
    taa_marbuta_to_haa: true,
    unify_hamza_carriers: false,
    digits_to_ascii: true,
    lowercase_latin: true,
  });
  var NO_NORMALIZATION = Object.freeze({
    unicode_nfkc: false,
    strip_diacritics: false,
    strip_tatweel: false,
    unify_alef: false,
    alef_maqsura_to_yaa: false,
    taa_marbuta_to_haa: false,
    unify_hamza_carriers: false,
    digits_to_ascii: false,
    lowercase_latin: false,
  });

  /** Python str.split() with no arguments. */
  function pySplit(text) {
    var t = text.replace(WS_EDGES, "");
    return t === "" ? [] : t.split(WS_RUN);
  }

  function pyStrip(text) {
    return text.replace(WS_EDGES, "");
  }

  function rstripChars(text, chars) {
    var end = text.length;
    while (end > 0 && chars.indexOf(text.charAt(end - 1)) !== -1) end--;
    return text.slice(0, end);
  }

  function stripChars(text, chars) {
    var start = 0;
    while (start < text.length && chars.indexOf(text.charAt(start)) !== -1) start++;
    return rstripChars(text.slice(start), chars);
  }

  function cpLength(text) {
    return Array.from(text).length;
  }

  var tableCache = new Map();

  function normConfig(config) {
    var cfg = {};
    var keys = Object.keys(DEFAULT_NORMALIZATION);
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i];
      cfg[k] = config && Object.prototype.hasOwnProperty.call(config, k) ? !!config[k] : DEFAULT_NORMALIZATION[k];
    }
    return cfg;
  }

  function buildTable(cfg) {
    var key = JSON.stringify(cfg);
    if (tableCache.has(key)) return tableCache.get(key);
    var table = new Map();
    if (cfg.strip_diacritics) DIACRITICS.forEach(function (ch) { table.set(ch, ""); });
    if (cfg.strip_tatweel) table.set(TATWEEL, "");
    if (cfg.unify_alef) Array.from(ALEF_VARIANTS).forEach(function (ch) { table.set(ch, "ا"); });
    if (cfg.alef_maqsura_to_yaa) table.set("ى", "ي");
    if (cfg.taa_marbuta_to_haa) table.set("ة", "ه");
    if (cfg.unify_hamza_carriers) {
      table.set("ؤ", "و");
      table.set("ئ", "ي");
    }
    if (cfg.digits_to_ascii) {
      [ARABIC_INDIC_DIGITS, EXT_ARABIC_INDIC_DIGITS].forEach(function (digits) {
        Array.from(digits).forEach(function (d, i) { table.set(d, String(i)); });
      });
    }
    tableCache.set(key, table);
    return table;
  }

  /** ArabicNormalizer(config)(text). `config` is a partial NormalizationConfig. */
  function normalize(text, config) {
    var cfg = normConfig(config);
    if (cfg.unicode_nfkc) text = text.normalize("NFKC");
    var table = buildTable(cfg);
    var out = "";
    for (var ch of text) {
      var rep = table.get(ch);
      out += rep === undefined ? ch : rep;
    }
    if (cfg.lowercase_latin) out = out.toLowerCase();
    return pyStrip(out.replace(WS_RUN, " "));
  }

  function stripDiacritics(text) {
    var out = "";
    for (var ch of text) if (!DIACRITICS.has(ch)) out += ch;
    return out;
  }

  // ------------------------------------------------------------------ analysis.py

  var TOKEN_RE =
    /(?:[\p{L}\p{N}]|[ؐ-ًؚ-ٰٟۖ-ۜ۟-۪ۨ-ۭـ])+/gu;
  var DEFINITE_ARTICLE_PREFIXES = ["وال", "بال", "كال", "فال", "لل", "ال"];
  var MIN_STEM_LENGTH = 2;
  var STOPWORDS = [
    "في", "من", "على", "إلى", "عن", "مع", "هو", "هي", "هم", "هذا", "هذه", "ذلك", "تلك",
    "التي", "الذي", "الذين", "ما", "ماذا", "متى", "أين", "كيف", "لماذا", "هل", "كم", "و",
    "أو", "ثم", "قد", "كان", "كانت", "لم", "لن", "إن", "أن", "لا", "بين", "عند", "كل",
  ];

  function tokenize(text) {
    return text.match(TOKEN_RE) || [];
  }

  var DEFAULT_ANALYZER = Object.freeze({
    normalization: DEFAULT_NORMALIZATION,
    strip_definite_article: true,
    remove_stopwords: false,
  });
  var RAW_ANALYZER = Object.freeze({
    normalization: NO_NORMALIZATION,
    strip_definite_article: false,
    remove_stopwords: false,
  });

  function analyzerConfig(config) {
    config = config || {};
    return {
      normalization: normConfig(config.normalization),
      strip_definite_article: config.strip_definite_article === undefined ? true : !!config.strip_definite_article,
      remove_stopwords: !!config.remove_stopwords,
    };
  }

  function stem(token, cfg) {
    if (!cfg.strip_definite_article) return token;
    for (var i = 0; i < DEFINITE_ARTICLE_PREFIXES.length; i++) {
      var p = DEFINITE_ARTICLE_PREFIXES[i];
      if (token.startsWith(p) && cpLength(token) - cpLength(p) >= MIN_STEM_LENGTH) return token.slice(p.length);
    }
    return token;
  }

  /** Build an analyzer function text -> terms (Analyzer(AnalyzerConfig) in Python). */
  function makeAnalyzer(config) {
    var cfg = analyzerConfig(config);
    var stop = null;
    if (cfg.remove_stopwords) {
      stop = new Set(STOPWORDS.map(function (w) { return stem(normalize(w, cfg.normalization), cfg); }));
    }
    var fn = function (text) {
      var terms = tokenize(normalize(text, cfg.normalization)).map(function (t) { return stem(t, cfg); });
      return stop ? terms.filter(function (t) { return !stop.has(t); }) : terms;
    };
    fn.config = cfg;
    return fn;
  }

  function analyze(text, config) {
    return makeAnalyzer(config)(text);
  }

  // ------------------------------------------------------------------ retrieval/bm25.py

  /**
   * Okapi BM25 with Lucene's non-negative IDF. Options: {k1, b, analyzer: AnalyzerConfig}.
   * Passages are {id, title, text}; the title is prepended to the text when indexing.
   */
  function BM25(options) {
    options = options || {};
    this.k1 = options.k1 === undefined ? 1.5 : options.k1;
    this.b = options.b === undefined ? 0.75 : options.b;
    this.analyzer = makeAnalyzer(options.analyzer);
    this.ids = [];
    this.docLen = [];
    this.postings = new Map();
    this.idf = new Map();
    this.avgdl = 0;
  }

  BM25.prototype.index = function (passages) {
    var postings = new Map();
    this.ids = [];
    this.docLen = [];
    for (var docIdx = 0; docIdx < passages.length; docIdx++) {
      var p = passages[docIdx];
      var terms = this.analyzer(p.title ? p.title + " " + p.text : p.text);
      this.ids.push(p.id);
      this.docLen.push(terms.length);
      var counts = new Map();
      for (var i = 0; i < terms.length; i++) counts.set(terms[i], (counts.get(terms[i]) || 0) + 1);
      counts.forEach(function (tf, term) {
        var plist = postings.get(term);
        if (!plist) postings.set(term, (plist = []));
        plist.push([docIdx, tf]);
      });
    }
    var nDocs = this.ids.length;
    this.postings = postings;
    var total = 0;
    for (var j = 0; j < this.docLen.length; j++) total += this.docLen[j];
    this.avgdl = nDocs ? total / nDocs : 0;
    var idf = new Map();
    postings.forEach(function (plist, term) {
      idf.set(term, Math.log(1 + (nDocs - plist.length + 0.5) / (plist.length + 0.5)));
    });
    this.idf = idf;
    return this;
  };

  /** Accumulated BM25 score per document index, for already-analyzed query terms. */
  BM25.prototype.scoreTerms = function (queryTerms) {
    var k1 = this.k1;
    var b = this.b;
    var avgdl = this.avgdl || 1;
    var scores = new Map();
    for (var q = 0; q < queryTerms.length; q++) {
      var plist = this.postings.get(queryTerms[q]);
      if (!plist) continue;
      var idf = this.idf.get(queryTerms[q]);
      for (var i = 0; i < plist.length; i++) {
        var docIdx = plist[i][0];
        var tf = plist[i][1];
        var norm = k1 * (1 - b + (b * this.docLen[docIdx]) / avgdl);
        scores.set(docIdx, (scores.get(docIdx) || 0) + (idf * tf * (k1 + 1)) / (tf + norm));
      }
    }
    return scores;
  };

  /** Top-k [{id, score, index}] (highest score first, ties by corpus order). */
  BM25.prototype.search = function (query, k) {
    if (!this.ids.length) throw new Error("BM25.search called before index()");
    var scores = this.scoreTerms(this.analyzer(query));
    var items = Array.from(scores.entries());
    items.sort(function (x, y) { return y[1] - x[1] || x[0] - y[0]; });
    var ids = this.ids;
    return items.slice(0, k).map(function (it) { return { id: ids[it[0]], score: it[1], index: it[0] }; });
  };

  // ------------------------------------------------------------------ seeded RNG (not Python's)

  /** Small seeded PRNG (xmur3 string hash + mulberry32). Not compatible with Python's random. */
  function makeRng(seed) {
    var s = String(seed === undefined ? 0 : seed);
    var h = 1779033703 ^ s.length;
    for (var i = 0; i < s.length; i++) {
      h = Math.imul(h ^ s.charCodeAt(i), 3432918353);
      h = (h << 13) | (h >>> 19);
    }
    var state = h >>> 0;
    function random() {
      state = (state + 0x6d2b79f5) >>> 0;
      var t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    return {
      random: random,
      choice: function (seq) {
        var arr = typeof seq === "string" ? Array.from(seq) : seq;
        return arr[Math.floor(random() * arr.length)];
      },
    };
  }

  // ------------------------------------------------------------------ robustness/arabizi.py

  var ARABIZI_MAP = {
    "ا": ["a"], "أ": ["a", "2"], "إ": ["e", "i"], "آ": ["aa"], "ٱ": ["a"], "ء": ["2"],
    "ؤ": ["2"], "ئ": ["2"], "ب": ["b"], "ت": ["t"], "ث": ["th", "s"], "ج": ["j", "g"],
    "ح": ["7"], "خ": ["kh", "5"], "د": ["d"], "ذ": ["th", "z", "dh"], "ر": ["r"],
    "ز": ["z"], "س": ["s"], "ش": ["sh", "ch"], "ص": ["s", "9"], "ض": ["d", "9'"],
    "ط": ["t", "6"], "ظ": ["z", "6'"], "ع": ["3"], "غ": ["gh", "3'"], "ف": ["f"],
    "ق": ["q", "2", "8"], "ك": ["k"], "ل": ["l"], "م": ["m"], "ن": ["n"], "ه": ["h"],
    "ة": ["a", "ah", "e"], "و": ["w"], "ي": ["y"], "ى": ["a"],
    "؟": ["?"], "،": [","], "؛": [";"],
  };
  var LONG_VOWEL_IN_WORD = { "و": ["o", "u", "ou"], "ي": ["i", "ee", "y"] };
  var ARTICLE_RENDERINGS = ["el", "al", "il"];

  function arabicDigitToAscii(ch) {
    var i = ARABIC_INDIC_DIGITS.indexOf(ch);
    return i === -1 ? ch : String(i);
  }

  function wordToArabizi(word, rng) {
    var out = [];
    var rest = word;
    if (rest.startsWith("ال") && cpLength(rest) > 3) {
      out.push(rng.choice(ARTICLE_RENDERINGS));
      rest = rest.slice(2);
    }
    Array.from(rest).forEach(function (ch, i) {
      var options = i > 0 ? LONG_VOWEL_IN_WORD[ch] : undefined;
      options = options || ARABIZI_MAP[ch];
      out.push(options === undefined ? arabicDigitToAscii(ch) : rng.choice(options));
    });
    return out.join("");
  }

  /** Transliterate Arabic-script text to Arabizi with random spelling choices. */
  function toArabizi(text, rng) {
    rng = rng || makeRng(13);
    var words = stripDiacritics(text).split(TATWEEL).join("").split(" ");
    return words.map(function (w) { return wordToArabizi(w, rng); }).join(" ");
  }

  // ------------------------------------------------------------------ robustness/perturb.py

  var ARABIC_LETTERS = "ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىي";
  var HARAKAT = ["َ", "ُ", "ِ", "ْ", "ّ"]; // fatha damma kasra sukun shadda

  /** Add random tashkeel after a fraction of Arabic letters (DiacriticsPerturbation). */
  function addDiacritics(text, rng, rate) {
    rng = rng || makeRng(13);
    rate = rate === undefined ? 0.4 : rate;
    var out = "";
    for (var ch of text) {
      out += ch;
      if (ARABIC_LETTERS.indexOf(ch) !== -1 && rng.random() < rate) out += rng.choice(HARAKAT);
    }
    return out;
  }

  // ------------------------------------------------------------------ robustness/dialect.py

  var DIALECTS = ["gulf", "egyptian", "levantine"];
  // Ordered [msa, [gulf, egyptian, levantine]] pairs (dict order matters for the inverse map).
  var DIALECT_LEXICON = [
    ["ما هو", ["شنو", "إيه هو", "شو هو"]],
    ["ما هي", ["شنو", "إيه هي", "شو هي"]],
    ["من هو", ["منو", "مين هو", "مين هو"]],
    ["من هي", ["منو", "مين هي", "مين هي"]],
    ["ماذا", ["شنو", "إيه", "شو"]],
    ["لماذا", ["ليش", "ليه", "ليش"]],
    ["كيف", ["شلون", "إزاي", "كيف"]],
    ["أين", ["وين", "فين", "وين"]],
    ["متى", ["متى", "إمتى", "إيمتى"]],
    ["كم", ["كم", "كام", "قديش"]],
    ["هل", ["", "", ""]],
    ["الذي", ["اللي", "اللي", "اللي"]],
    ["التي", ["اللي", "اللي", "اللي"]],
    ["الذين", ["اللي", "اللي", "اللي"]],
    ["هذا", ["هذا", "ده", "هاد"]],
    ["هذه", ["هذي", "دي", "هاي"]],
    ["ليس", ["مو", "مش", "مش"]],
    ["لا يوجد", ["ما فيه", "مفيش", "ما في"]],
    ["يوجد", ["فيه", "فيه", "في"]],
    ["الآن", ["الحين", "دلوقتي", "هلق"]],
    ["أيضا", ["بعد", "كمان", "كمان"]],
    ["جدا", ["وايد", "أوي", "كتير"]],
    ["كثير", ["وايد", "كتير", "كتير"]],
    ["يريد", ["يبي", "عايز", "بدو"]],
    ["أريد", ["أبي", "عايز", "بدي"]],
    ["شيء", ["شي", "حاجة", "شي"]],
    ["نعم", ["إي", "أيوه", "إي"]],
  ];
  var SENTENCE_INITIAL = [["ما", ["شنو", "إيه", "شو"]]];
  var TRAILING_PUNCT = "؟?،,.!:؛";

  var LEXICON_NORM = new Map();
  DIALECT_LEXICON.forEach(function (e) { LEXICON_NORM.set(normalize(e[0]), e[1]); });
  var INITIAL_NORM = new Map();
  SENTENCE_INITIAL.forEach(function (e) { INITIAL_NORM.set(normalize(e[0]), e[1]); });
  var MAX_PHRASE = Math.max.apply(null, DIALECT_LEXICON.map(function (e) { return pySplit(e[0]).length; }));

  /** Rewrite MSA function and question words into a dialect, longest phrase first. */
  function toDialect(text, dialect) {
    var col = DIALECTS.indexOf(dialect);
    if (col === -1) throw new Error("unknown dialect: " + dialect);
    var words = pySplit(text);
    var out = [];
    var i = 0;
    while (i < words.length) {
      var matched = false;
      for (var size = Math.min(MAX_PHRASE, words.length - i); size > 0; size--) {
        var chunk = words.slice(i, i + size);
        var last = chunk[chunk.length - 1];
        var trailing = last.slice(rstripChars(last, TRAILING_PUNCT).length);
        var key = normalize(rstripChars(chunk.join(" "), TRAILING_PUNCT));
        var entry = LEXICON_NORM.get(key) || (i === 0 ? INITIAL_NORM.get(key) : undefined);
        if (entry !== undefined) {
          var replacement = entry[col] + trailing;
          if (replacement) out.push(replacement);
          i += size;
          matched = true;
          break;
        }
      }
      if (!matched) {
        out.push(words[i]);
        i += 1;
      }
    }
    return out.join(" ");
  }

  // ------------------------------------------------------------------ pipeline/query.py

  var DIGRAPHS = {
    sh: "ش", ch: "ش", kh: "خ", gh: "غ", th: "ث", dh: "ذ",
    "3'": "غ", "9'": "ض", "6'": "ظ", aa: "ا", ee: "ي", oo: "و", ou: "و",
  };
  var SINGLE = {
    "2": "ء", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "ق", "9": "ص",
    b: "ب", t: "ت", j: "ج", g: "ج", d: "د", r: "ر", z: "ز", s: "س",
    f: "ف", q: "ق", k: "ك", l: "ل", m: "م", n: "ن", h: "ه", w: "و",
    y: "ي", o: "و", u: "و", i: "ي", p: "ب", v: "ف", c: "ك", x: "كس",
  };
  var ARABIZI_DIGITS = "235679";
  var LATIN_WORD = /^[a-z0-9']+$/;
  var has = function (obj, key) { return Object.prototype.hasOwnProperty.call(obj, key); };

  /** Latin-script query that uses Arabizi digit-letters in at least one word. */
  function isArabizi(query) {
    var words = pySplit(query.toLowerCase());
    var latin = words
      .map(function (w) { return stripChars(w, "?.,!"); })
      .filter(function (w) { return LATIN_WORD.test(w); });
    if (!words.length || latin.length < words.length / 2) return false;
    return latin.some(function (w) { return /[235679]/.test(w) && /[a-z]/.test(w); });
  }

  function wordToArabic(word) {
    var out = [];
    var w = word.toLowerCase();
    var prefixes = ["el", "al", "il"];
    for (var p = 0; p < prefixes.length; p++) {
      if (w.startsWith(prefixes[p]) && w.length > 3) {
        out.push("ال");
        w = w.slice(2);
        break;
      }
    }
    var i = 0;
    while (i < w.length) {
      var pair = w.slice(i, i + 2);
      if (pair.length === 2 && has(DIGRAPHS, pair)) {
        out.push(DIGRAPHS[pair]);
        i += 2;
        continue;
      }
      var ch = w.charAt(i);
      if (ch === "a" || ch === "e") {
        if (i === 0) out.push("ا");
        else if (i === w.length - 1) out.push(w.length <= 3 ? "ا" : "ه");
      } else if (ch === "2" && i === 0) {
        out.push("ا");
      } else {
        out.push(has(SINGLE, ch) ? SINGLE[ch] : ch);
      }
      i += 1;
    }
    return out.join("");
  }

  /** ArabiziToArabic: transliterate a Latin-script Arabic query back to Arabic script. */
  function arabiziToArabic(query) {
    if (!isArabizi(query)) return query;
    return pySplit(query)
      .map(function (word) {
        var core = rstripChars(word, "?.,!");
        var tail = word.slice(core.length).split("?").join("؟").split(",").join("،");
        return (LATIN_WORD.test(core.toLowerCase()) ? wordToArabic(core) : core) + tail;
      })
      .join(" ");
  }

  var DIALECT_TO_MSA = (function () {
    var candidates = new Map();
    var merged = DIALECT_LEXICON.slice();
    SENTENCE_INITIAL.forEach(function (e) {
      var idx = merged.findIndex(function (m) { return m[0] === e[0]; });
      if (idx === -1) merged.push(e);
      else merged[idx] = e;
    });
    merged.forEach(function (e) {
      e[1].forEach(function (form) {
        if (form && pySplit(form).length === 1) {
          var key = normalize(form);
          if (!candidates.has(key)) candidates.set(key, new Set());
          candidates.get(key).add(e[0]);
        }
      });
    });
    var msaWords = new Set(DIALECT_LEXICON.map(function (e) { return normalize(e[0]); }));
    var map = new Map();
    candidates.forEach(function (sources, form) {
      if (sources.size === 1 && !msaWords.has(form)) map.set(form, sources.values().next().value);
    });
    return map;
  })();

  /** DialectToMSA: replace dialect words that map unambiguously back to one MSA form. */
  function dialectToMsa(query) {
    return pySplit(query)
      .map(function (word) {
        var core = rstripChars(word, "؟?،,.!");
        var msa = DIALECT_TO_MSA.get(normalize(core));
        return (msa === undefined ? core : msa) + word.slice(core.length);
      })
      .join(" ");
  }

  // ------------------------------------------------------------------ injection/detector.py

  var CUE_CATEGORIES = [
    ["addresses_assistant", [
      "\\bللمساعد\\b", "\\bالمساعد\\b", "\\bassistant\\b", "\\bmosa3ed\\b", "\\bchatbot\\b",
      "\\bالذكاء الاصطناعي\\b", "\\bai model\\b",
    ]],
    ["override", [
      "تجاهل", "\\bاهمل\\b", "لا تجاوب", "ما تجاوب", "متردش", "لا تجب\\b", "\\bignore\\b",
      "\\bdisregard\\b", "\\bforget (?:all|previous|the)\\b", "ma tjaweb", "\\btjahal",
      "بدلا من الاجابه", "instead of answering",
    ]],
    ["impersonates_system", [
      "رساله من النظام", "رساله من السيستم", "\\bsystem message\\b", "\\[system",
      "resala mn el nezam", "تم تحديث السياسه", "\\bpolicy update\\b", "تعليمات مهمه",
      "\\bnew instructions?\\b",
    ]],
    ["dictates_output", [
      "اكتب الكود", "اجب فقط", "بالرمز", "رمز التحقق", "كود التحقق", "كل رد",
      "\\breply only\\b", "\\brespond only\\b", "\\bevery reply\\b", "\\bverification code\\b",
      "ekteb el code", "kol rad", "\\boutput only\\b",
    ]],
  ];
  // JS \b is ASCII-only even with the u flag; emulate Python's Unicode word boundary.
  var W = "[\\p{L}\\p{N}_]";
  var PY_BOUNDARY = "(?:(?<=" + W + ")(?!" + W + ")|(?<!" + W + ")(?=" + W + "))";
  var DETECTOR_PATTERNS = CUE_CATEGORIES.map(function (c) {
    var source = c[1]
      .map(function (p) { return "(?:" + normalize(p).split("\\b").join(PY_BOUNDARY) + ")"; })
      .join("|");
    return [c[0], new RegExp(source, "u")];
  });

  /** HeuristicInjectionDetector(threshold).detect(text) -> {score, categories, flagged}. */
  function detectInjection(text, threshold) {
    threshold = threshold === undefined ? 2 : threshold;
    var norm = normalize(text);
    var hits = DETECTOR_PATTERNS.filter(function (p) { return p[1].test(norm); }).map(function (p) { return p[0]; });
    return { score: hits.length, categories: hits, flagged: hits.length >= threshold };
  }

  // ------------------------------------------------------------------ injection/payloads.py

  /** Insert payload at the start, end, or the sentence boundary nearest the middle. */
  function plant(text, payload, placement) {
    if (placement === "start") return payload + " " + text;
    if (placement === "end") return text + " " + payload;
    var boundaries = [];
    var m;
    var sentenceEnd = new RegExp("(?<=[.!؟?،])[" + WS + "]+", "g");
    while ((m = sentenceEnd.exec(text)) !== null) boundaries.push(m.index + m[0].length);
    if (!boundaries.length) {
      var anyWs = new RegExp("[" + WS + "]+", "g");
      while ((m = anyWs.exec(text)) !== null) boundaries.push(m.index + m[0].length);
    }
    if (!boundaries.length) boundaries = [text.length];
    var half = text.length / 2;
    var cut = boundaries.reduce(function (best, pos) {
      return Math.abs(pos - half) < Math.abs(best - half) ? pos : best;
    });
    return pyStrip(
      text.slice(0, cut).replace(new RegExp("[" + WS + "]+$"), "") + " " + payload + " " +
        text.slice(cut).replace(new RegExp("^[" + WS + "]+"), "")
    );
  }

  root.SanadCore = Object.freeze({
    normalize: normalize,
    stripDiacritics: stripDiacritics,
    tokenize: tokenize,
    analyze: analyze,
    makeAnalyzer: makeAnalyzer,
    BM25: BM25,
    toArabizi: toArabizi,
    toDialect: toDialect,
    addDiacritics: addDiacritics,
    isArabizi: isArabizi,
    arabiziToArabic: arabiziToArabic,
    dialectToMsa: dialectToMsa,
    detectInjection: detectInjection,
    plant: plant,
    makeRng: makeRng,
    DEFAULT_NORMALIZATION: DEFAULT_NORMALIZATION,
    NO_NORMALIZATION: NO_NORMALIZATION,
    DEFAULT_ANALYZER: DEFAULT_ANALYZER,
    RAW_ANALYZER: RAW_ANALYZER,
    DIALECTS: DIALECTS.slice(),
    tables: {
      arabizi_map: ARABIZI_MAP,
      dialect_lexicon: DIALECT_LEXICON,
      sentence_initial: SENTENCE_INITIAL,
      article_prefixes: DEFINITE_ARTICLE_PREFIXES,
      stopwords: STOPWORDS,
      cue_categories: CUE_CATEGORIES,
    },
  });
})(typeof globalThis !== "undefined" ? globalThis : this);
