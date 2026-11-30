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
 *   src/sanad/pipeline/arabizi.py    -> isArabizi, convertArabizi, arabiziToArabic,
 *                                       makeVocabulary, arabiziCandidates
 *   src/sanad/pipeline/query.py      -> dialectToMsa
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

  // ------------------------------------------------------------------ pipeline/arabizi.py

  var MAX_COST = 3;
  var MAX_CANDIDATES = 400;
  var SCORE_SMOOTHING = 2;
  var has = function (obj, key) { return Object.prototype.hasOwnProperty.call(obj, key); };

  var LEXICON = {
    fi: "في", fe: "في", min: "من", mn: "من", men: "من", man: "من", "3an": "عن",
    "3ala": "على", "3la": "على", ila: "إلى", ela: "إلى", "ma3": "مع", "ma3a": "مع",
    hal: "هل", ma: "ما", la: "لا", lam: "لم", lan: "لن", an: "أن", anna: "أن",
    inna: "إن", aw: "أو", am: "أم", thumma: "ثم", bayn: "بين", bain: "بين",
    "ba3d": "بعد", qabl: "قبل", "3ind": "عند", "7atta": "حتى", kull: "كل", kol: "كل",
    kul: "كل", ya: "يا", itha: "إذا", iza: "إذا", idha: "إذا",
    ana: "أنا", huwa: "هو", howa: "هو", hua: "هو", hiya: "هي", hia: "هي",
    heya: "هي", hum: "هم", nahnu: "نحن", inta: "انت", enta: "انت", inti: "انتي",
    enti: "انتي", hatha: "هذا", haza: "هذا", hathihi: "هذه", hazihi: "هذه",
    hathih: "هذه", thalik: "ذلك", zalik: "ذلك", allathi: "الذي", allazi: "الذي",
    allati: "التي", allathina: "الذين", allazina: "الذين", illi: "اللي", elli: "اللي",
    da: "ده", di: "دي",
    mata: "متى", ayna: "أين", kam: "كم", kayfa: "كيف", kaifa: "كيف", kayf: "كيف",
    kaif: "كيف", limatha: "لماذا", limaza: "لماذا", lematha: "لماذا", matha: "ماذا",
    maza: "ماذا", ay: "أي", ayy: "أي", shu: "شو", shou: "شو", sho: "شو",
    wesh: "وش", wish: "وش", wain: "وين", wein: "وين", ween: "وين", fen: "فين",
    fein: "فين", feen: "فين", leh: "ليه", lesh: "ليش", leish: "ليش", eh: "إيه",
    eih: "إيه", ezzay: "إزاي", ezay: "إزاي", izzay: "إزاي",
    mish: "مش", mesh: "مش", mush: "مش", msh: "مش", mo: "مو", mu: "مو",
    keda: "كده", kida: "كده", kda: "كده",
    allah: "الله", ibn: "ابن", bin: "بن", abu: "أبو", abou: "أبو",
    inshallah: "إن شاء الله", mashallah: "ما شاء الله", bismillah: "بسم الله",
    wallah: "والله",
  };
  var PROCLITICS = {
    w: "و", wa: "و", we: "و", wi: "و", b: "ب", bi: "ب", be: "ب",
    li: "ل", le: "ل", f: "ف", fa: "ف", ka: "ك",
  };
  var ARTICLES = { el: 1, al: 1, il: 1, l: 1 };
  var ARTICLE_COMBOS = {
    wel: "وال", wil: "وال", wal: "وال", wl: "وال", bel: "بال", bil: "بال",
    bal: "بال", lel: "لل", lil: "لل",
  };
  var SPLIT_COMBOS = { fel: "في", fil: "في", "3al": "على" };
  var SUN_RENDERINGS = ["sh", "ch", "th", "dh", "6'", "9'", "t", "d", "r", "z", "s", "l", "n", "6", "9"];
  var CONSONANT_UNITS = [
    "3'", "7'", "6'", "9'", "sh", "ch", "kh", "gh", "th", "dh",
    "b", "t", "j", "g", "7", "5", "d", "r", "z", "s", "9", "6", "3", "8", "f", "v", "q",
    "k", "l", "m", "n", "h", "w", "y", "p", "x", "c", "2",
  ];
  var VOWEL_UNITS = ["aa", "ee", "ii", "oo", "ou", "uu", "a", "e", "i", "o", "u"];
  var CONSONANTS = {
    b: ["ب"], p: ["ب"], t: ["ت", "ط"], th: ["ث", "ذ", "ت"], j: ["ج"],
    g: ["ج", "ق", "غ"], "7": ["ح"], kh: ["خ"], "5": ["خ"], "7'": ["خ"],
    d: ["د", "ض", "ذ"], dh: ["ذ", "ض", "ظ"], r: ["ر"], z: ["ز", "ظ", "ذ"],
    s: ["س", "ص", "ث"], sh: ["ش"], ch: ["ش"], "9": ["ص", "ق"], "9'": ["ض"],
    "6": ["ط", "ظ"], "6'": ["ظ"], "3": ["ع"], "3'": ["غ"], gh: ["غ"], "8": ["غ", "ق"],
    f: ["ف"], v: ["ف"], q: ["ق"], k: ["ك", "ق"], l: ["ل"], m: ["م"],
    n: ["ن"], h: ["ه", "ح"], w: ["و"], y: ["ي"], x: ["كس"], c: ["ك", "س"],
  };
  var HAMZA_SEATS = ["ئ", "ؤ", "أ", "ء"];
  var I_CLASS = { i: 1, e: 1, ee: 1, ii: 1 };
  var U_CLASS = { o: 1, u: 1, oo: 1, ou: 1, uu: 1 };
  var INITIAL_VOWEL = {
    a: ["أ", "ع"], aa: ["آ", "عا"], e: ["ا", "ع"], i: ["ا", "ع"],
    ee: ["اي", "عي"], ii: ["اي", "عي"],
    o: ["أ", "أو", "ع", "عو"], u: ["أ", "أو", "ع", "عو"],
    oo: ["أو", "عو"], ou: ["أو", "عو"], uu: ["أو", "عو"],
  };
  var LONG_VOWEL = { aa: "ا", ee: "ي", ii: "ي", oo: "و", ou: "و", uu: "و" };
  var LATIN_PIECE = /^[a-z0-9'-]+$/;
  var HAS_LETTER = /[a-z]/;
  var ARABIZI_DIGIT_WORD = /[235679]/;
  var LEADING = "\"'(«[";
  var TRAILING = "?.,!;:\"')»]";
  var PUNCT = { "?": "؟", ",": "،", ";": "؛" };
  var NOT_MARKERS = { an: 1, am: 1, "in": 1, man: 1, men: 1, bin: 1, da: 1, di: 1, mo: 1, mu: 1, eh: 1 };

  function unit(key, vowel) { return { key: key, vowel: vowel }; }

  /** Split a Latin stem into consonant and vowel units, longest match first. */
  function parseUnits(stem) {
    var units = [];
    var i = 0;
    while (i < stem.length) {
      var u = null;
      var k;
      for (k = 0; k < VOWEL_UNITS.length; k++) {
        if (stem.startsWith(VOWEL_UNITS[k], i)) { u = unit(VOWEL_UNITS[k], true); break; }
      }
      for (k = 0; k < CONSONANT_UNITS.length; k++) {
        var key = CONSONANT_UNITS[k];
        if (stem.startsWith(key, i) && (u === null || key.length > u.key.length)) { u = unit(key, false); break; }
      }
      if (u === null) { i += 1; continue; }
      if ((u.key === "i" || u.key === "u") && units.length && (units[units.length - 1].key === "a" || units[units.length - 1].key === "e")) {
        var nxt = stem.slice(i + 1, i + 2);
        if (nxt === "" || "aeiou".indexOf(nxt) === -1) u = unit(u.key === "i" ? "y" : "w", false);
      }
      units.push(u);
      i += u.key.length;
    }
    var out = [];
    units.forEach(function (v) {
      var last = out.length ? out[out.length - 1] : null;
      if (last && !v.vowel && !last.vowel && last.key === v.key) return;
      if (last && !v.vowel && last.vowel && out.length > 1) {
        if ((v.key === "y" && (last.key === "i" || last.key === "e")) || (v.key === "w" && (last.key === "u" || last.key === "o"))) {
          out[out.length - 1] = v;
          return;
        }
      }
      out.push(v);
    });
    return out;
  }

  function vowelClass(u) {
    if (!u || !u.vowel) return "";
    if (has(I_CLASS, u.key)) return "i";
    if (has(U_CLASS, u.key)) return "u";
    return "a";
  }

  function hamzaOptions(prev, nxt, initial) {
    if (initial) return [vowelClass(nxt) === "i" ? "إ" : "أ", "ق"];
    if (!nxt) return ["ء", "ق", "أ", "ئ"];
    var a = vowelClass(prev);
    var b = vowelClass(nxt);
    var seat = a === "i" || b === "i" ? "ئ" : a === "u" || b === "u" ? "ؤ" : a === "a" || b === "a" ? "أ" : "ء";
    return [seat, "ق"].concat(HAMZA_SEATS.filter(function (s) { return s !== seat; }));
  }

  function isMafaail(units) {
    var shape = units.map(function (u) { return u.vowel ? "V" : "C"; }).join("");
    return shape === "CVCVCVC" && units[1].key === "a" && units[3].key === "a" && (units[5].key === "i" || units[5].key === "e");
  }

  function wordEnding(units, consonants) {
    var n = units.length;
    if (n < 2 || units[n - 1].vowel || (units[n - 2].key !== "a" && units[n - 2].key !== "e")) return null;
    var key = units[n - 1].key;
    var vowel = units[n - 2].key;
    if (key === "h" && consonants >= 3) return vowel === "a" ? ["ة", "ه", "اه", "ح", "اح"] : ["ة", "ه", "يه"];
    if (vowel !== "a" || n <= 3) return null;
    if (key === "t") return ["ة", "ت", "ات"];
    if (key === "n") return ["ان", "ا", "ن"];
    return null;
  }

  function finalVowel(units, consonants) {
    var n = units.length;
    var key = units[n - 1].key;
    var prev = units[n - 2].key;
    if (key === "a" || key === "aa") {
      if (prev === "2") return ["", "ا"];
      var alef = key === "aa" || consonants <= 1 || prev === "h";
      return alef ? ["ا", "ى", "ة", "ه"] : ["ة", "ا", "ى", "ه"];
    }
    if (key === "e") return consonants <= 1 ? ["ي", "ه", "ة"] : ["ة", "ه", "ي"];
    if (has(I_CLASS, key)) return ["ي", "ى"];
    return prev === "h" && (key === "u" || key === "o") ? ["", "و"] : ["و", "ه"];
  }

  function internalVowel(units, i, end, mafaail) {
    var key = units[i].key;
    var prev = units[i - 1].key;
    var nxt = units[i + 1].key;
    if (has(LONG_VOWEL, key)) return [LONG_VOWEL[key]];
    if (key === "a") {
      var after = i + 2 < units.length ? units[i + 2].key : "";
      var longA = (nxt === "2" && (after === "" || after === "i")) || (mafaail && i === 3);
      return longA ? ["ا", ""] : ["", "ا"];
    }
    if (key === "e" && !(mafaail && i === 5)) return ["", "ي", "ا"];
    var letter = key === "i" || key === "e" ? "ي" : "و";
    var finalSyllable = i === end - 2 && !units[end - 1].vowel && !mafaail;
    var glide = prev === "2" || prev === (letter === "ي" ? "y" : "w");
    return finalSyllable && !glide ? [letter, ""] : ["", letter];
  }

  /** Letter options per position; the first option of each is the rule-based default. */
  function lattice(stem) {
    var units = parseUnits(stem);
    var n = units.length;
    var consonants = units.filter(function (u) { return !u.vowel; }).length;
    var end = n;
    if (n >= 4 && !units[n - 1].vowel && ["a", "e", "i", "o", "u"].indexOf(units[n - 2].key) !== -1 &&
        (units[n - 1].key === "k" || (units[n - 1].key === "h" && ["i", "u", "o"].indexOf(units[n - 2].key) !== -1))) {
      end = n - 2;
    }
    var mafaail = isMafaail(units);
    var ending = wordEnding(units, consonants);
    var slots = [];
    units.forEach(function (u, i) {
      if (ending !== null && i >= n - 2) slots.push(i === n - 2 ? [""] : ending);
      else if (u.key === "2") slots.push(hamzaOptions(i > 0 ? units[i - 1] : null, i + 1 < n ? units[i + 1] : null, i === 0));
      else if (!u.vowel) slots.push(CONSONANTS[u.key]);
      else if (i === 0) slots.push(INITIAL_VOWEL[u.key]);
      else if (i === n - 1) slots.push(finalVowel(units, consonants));
      else slots.push(internalVowel(units, i, end, mafaail));
    });
    return slots;
  }

  /** All spellings with cost (sum of option indices) <= budget, sorted by cost (stable). */
  function enumerateSpellings(slots, budget) {
    var found = [];
    var letters = [];
    function walk(i, cost) {
      if (i === slots.length) { found.push([cost, letters.join("")]); return; }
      for (var index = 0; index < slots[i].length; index++) {
        if (cost + index > budget) break;
        letters.push(slots[i][index]);
        walk(i + 1, cost + index);
        letters.pop();
      }
    }
    walk(0, 0);
    return found
      .map(function (c, order) { return [c[0], order, c[1]]; })
      .sort(function (x, y) { return x[0] - y[0] || x[1] - y[1]; })
      .map(function (c) { return [c[0], c[2]]; });
  }

  function readings(piece, articlePending) {
    var plain = { prefix: "", stem: piece, cost: 0 };
    if (articlePending) return [plain];
    var sizes = [3, 2];
    for (var s = 0; s < sizes.length; s++) {
      var size = sizes[s];
      var head = piece.slice(0, size);
      var rest = piece.slice(size);
      var prefix = size === 3 ? (has(ARTICLE_COMBOS, head) ? ARTICLE_COMBOS[head] : null) : (has(ARTICLES, head) ? "ال" : null);
      if (prefix && rest.length >= 3 && HAS_LETTER.test(rest)) {
        return [{ prefix: prefix, stem: rest, cost: 0 }, { prefix: "", stem: piece, cost: 1 }];
      }
    }
    var first = piece.charAt(0);
    if (first === "a" || first === "e" || first === "i") {
      for (var k = 0; k < SUN_RENDERINGS.length; k++) {
        var sun = SUN_RENDERINGS[k];
        if (piece.startsWith(sun + sun, 1)) {
          var stem = piece.slice(1 + sun.length);
          if (stem.length >= 3) {
            if (first === "i") return [plain, { prefix: "ال", stem: stem, cost: 1 }];
            return [{ prefix: "ال", stem: stem, cost: 0 }, { prefix: "", stem: piece, cost: 1 }];
          }
        }
      }
    }
    return [plain];
  }

  function articlePending(prefix) {
    return prefix.indexOf("ال") !== -1 || prefix.endsWith("لل");
  }

  /** Candidate spellings for one Latin word as [cost, full, stem], cheapest first. */
  function arabiziCandidates(word, prefix) {
    prefix = prefix || "";
    var found = [];
    readings(word, articlePending(prefix)).forEach(function (r, rIndex) {
      var spellings = enumerateSpellings(lattice(r.stem), MAX_COST - r.cost).slice(0, MAX_CANDIDATES);
      spellings.forEach(function (c, order) {
        found.push([r.cost + c[0], rIndex * MAX_CANDIDATES + order, prefix + r.prefix + c[1], c[1]]);
      });
    });
    found.sort(function (x, y) { return x[0] - y[0] || x[1] - y[1]; });
    return found.map(function (c) { return [c[0], c[2], c[3]]; });
  }

  /** CorpusVocabulary: normalized token counts of the given texts; count(word) -> int. */
  function makeVocabulary(texts) {
    var counts = new Map();
    texts.forEach(function (text) {
      tokenize(normalize(text)).forEach(function (t) { counts.set(t, (counts.get(t) || 0) + 1); });
    });
    return {
      size: counts.size,
      count: function (word) { return counts.get(word) || 0; },
    };
  }

  function chooseSpelling(word, prefix, vocabulary) {
    if (!vocabulary) {
      var r = readings(word, articlePending(prefix))[0];
      return prefix + r.prefix + lattice(r.stem).map(function (opts) { return opts[0]; }).join("");
    }
    var bestFull = "";
    var bestCount = 0;
    var bestCost = 0;
    var seen = new Set();
    var cands = arabiziCandidates(word, prefix);
    for (var i = 0; i < cands.length; i++) {
      var cost = cands[i][0];
      var full = cands[i][1];
      var stem = cands[i][2];
      var key = normalize(full);
      if (seen.has(key)) continue;
      seen.add(key);
      var forms = new Set([key, normalize(stem)]);
      if (full.slice(0, full.length - stem.length).indexOf("ال") !== -1) forms.add(normalize("ال" + stem));
      var count = 0;
      forms.forEach(function (f) { count += vocabulary.count(f); });
      if (!bestFull) { bestFull = full; bestCount = count; bestCost = cost; continue; }
      if (count * (SCORE_SMOOTHING + bestCost) > bestCount * (SCORE_SMOOTHING + cost)) {
        bestFull = full; bestCount = count; bestCost = cost;
      }
    }
    return bestFull;
  }

  function splitPunct(token) {
    var start = 0;
    var end = token.length;
    while (start < end && LEADING.indexOf(token.charAt(start)) !== -1) start++;
    while (end > start && TRAILING.indexOf(token.charAt(end - 1)) !== -1) {
      if (token.charAt(end - 1) === "'" && end - 2 >= start && "3679".indexOf(token.charAt(end - 2)) !== -1) break;
      end--;
    }
    return [token.slice(0, start), token.slice(start, end), token.slice(end)];
  }

  function hyphenPieces(core) {
    return core.split("-").filter(function (p) { return p !== ""; });
  }

  /** Mostly-Latin query that uses Arabizi digit-letters or unmistakable Arabizi words. */
  function isArabizi(query) {
    var words = pySplit(query.toLowerCase());
    var latin = words
      .map(function (w) { return splitPunct(w)[1]; })
      .filter(function (c) { return c !== "" && LATIN_PIECE.test(c) && HAS_LETTER.test(c); });
    if (!words.length || latin.length < words.length / 2) return false;
    return latin.some(function (core) {
      if (ARABIZI_DIGIT_WORD.test(core)) return true;
      return hyphenPieces(core).some(function (p) {
        if (has(NOT_MARKERS, p)) return false;
        return has(LEXICON, p) || has(ARTICLES, p) || has(ARTICLE_COMBOS, p) || has(SPLIT_COMBOS, p);
      });
    });
  }

  function assimilatedArticle(piece, nxt) {
    var first = piece.charAt(0);
    if (piece.length < 2 || (first !== "a" && first !== "e" && first !== "i")) return false;
    var sun = piece.slice(1);
    return SUN_RENDERINGS.indexOf(sun) !== -1 && nxt.startsWith(sun) && nxt.length > sun.length;
  }

  function clitic(piece, nxt, joined) {
    if ((joined || !has(LEXICON, piece)) && assimilatedArticle(piece, nxt)) return ["", "ال"];
    if (has(ARTICLES, piece)) return ["", "ال"];
    if (has(ARTICLE_COMBOS, piece)) return ["", ARTICLE_COMBOS[piece]];
    if (has(SPLIT_COMBOS, piece)) return [SPLIT_COMBOS[piece], "ال"];
    if (has(PROCLITICS, piece)) return ["", PROCLITICS[piece]];
    return null;
  }

  /** ArabiziConverter: Latin-script text to Arabic script (no detection). */
  function convertArabizi(query, vocabulary) {
    var pieces = [];
    pySplit(query).forEach(function (token) {
      var parts = splitPunct(token);
      var lead = parts[0];
      var core = parts[1];
      var tail = parts[2];
      var low = core.toLowerCase();
      if (core !== "" && LATIN_PIECE.test(low) && HAS_LETTER.test(low)) {
        var ps = hyphenPieces(low);
        ps.forEach(function (part, j) {
          var last = j === ps.length - 1;
          pieces.push([j === 0 ? lead : "", part, last ? tail : "", !last, HAS_LETTER.test(part)]);
        });
      } else {
        pieces.push([lead, core, tail, false, false]);
      }
    });
    var out = [];
    var pending = "";
    var pendingLead = "";
    pieces.forEach(function (entry, idx) {
      var lead = entry[0];
      var piece = entry[1];
      var rawTail = entry[2];
      var tail = Array.from(rawTail).map(function (ch) { return has(PUNCT, ch) ? PUNCT[ch] : ch; }).join("");
      if (!entry[4]) {
        if (pending) { out.push(pendingLead + pending); pending = ""; pendingLead = ""; }
        out.push(lead + piece + tail);
        return;
      }
      var nxt = idx + 1 < pieces.length ? pieces[idx + 1] : null;
      if (nxt !== null && nxt[4] && !rawTail && !nxt[0]) {
        var c = clitic(piece, nxt[1], entry[3]);
        if (c !== null) {
          if (c[0]) { out.push(pendingLead + lead + pending + c[0]); pending = ""; pendingLead = ""; }
          else pendingLead += lead;
          pending += c[1];
          return;
        }
      }
      var text = has(LEXICON, piece) ? pending + LEXICON[piece] : chooseSpelling(piece, pending, vocabulary);
      out.push(pendingLead + lead + text + tail);
      pending = "";
      pendingLead = "";
    });
    if (pending) out.push(pendingLead + pending);
    return out.join(" ");
  }

  /** ArabiziToArabic: convert detected Arabizi queries; `vocabulary` from makeVocabulary(). */
  function arabiziToArabic(query, vocabulary) {
    return isArabizi(query) ? convertArabizi(query, vocabulary || null) : query;
  }

  // ------------------------------------------------------------------ pipeline/query.py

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
    convertArabizi: convertArabizi,
    arabiziCandidates: arabiziCandidates,
    makeVocabulary: makeVocabulary,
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
      arabizi_lexicon: LEXICON,
      dialect_lexicon: DIALECT_LEXICON,
      sentence_initial: SENTENCE_INITIAL,
      article_prefixes: DEFINITE_ARTICLE_PREFIXES,
      stopwords: STOPWORDS,
      cue_categories: CUE_CATEGORIES,
    },
  });
})(typeof globalThis !== "undefined" ? globalThis : this);
