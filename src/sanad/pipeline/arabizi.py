"""Arabizi (Latin-script chat Arabic) to Arabic script, with vocabulary disambiguation.

Arabizi has no standard spelling. Writers mark the article several ways (``el ma6ar``,
``al-ma6ar``, ``il-ma6ar``, assimilated ``esh-shams``), use digits for sounds Latin lacks
(``2`` ء, ``3`` ع, ``5`` خ, ``6`` ط, ``7`` ح, ``9`` ص/ق, with an apostrophe for the dotted
twin: ``3'`` غ, ``6'`` ظ, ``9'`` ض, ``7'`` خ) and write short vowels that Arabic script leaves out,
while writing long vowels with the same single letter (``ma6ar`` is مطار, not مطر). So one Latin
word maps to several plausible Arabic spellings.

The converter therefore works in two stages:

1. **Rules** segment each query into Arabic words (attaching ``w-``/``b-``/``l-`` and the article
   as Arabic does, splitting ``fil`` into في + ال) and expand every Latin word into a lattice of
   letter options, each ordered with a default first (short vowels dropped, ``s`` → س before ص).
2. **Disambiguation** enumerates candidate spellings in order of how many non-default choices
   they make (at most :data:`MAX_COST`), and picks the one that a :class:`Vocabulary` attests most,
   trading frequency against the number of non-default choices. Without a vocabulary, or when no
   candidate is attested, the all-default spelling is used.

A search system knows its own index, so :class:`CorpusVocabulary` builds the table from the
indexed passages. Everything is deterministic: integer scores, a fixed enumeration order and
ties broken by that order. ``site/assets/sanad-core.js`` ports this module and a parity test keeps
the two in sync.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from sanad.analysis import tokenize
from sanad.normalize import ArabicNormalizer

__all__ = [
    "LEXICON",
    "MAX_CANDIDATES",
    "MAX_COST",
    "SCORE_SMOOTHING",
    "ArabiziConverter",
    "CorpusVocabulary",
    "Vocabulary",
    "candidates",
    "is_arabizi",
    "legacy_arabizi_to_arabic",
]

#: Highest number of non-default letter choices a candidate may make.
MAX_COST = 3
#: Upper bound on candidates scored per word (the cheapest are kept).
MAX_CANDIDATES = 400
#: Score of a candidate is ``count / (SCORE_SMOOTHING + cost)``; larger values trust frequency more.
SCORE_SMOOTHING = 2

_NORM = ArabicNormalizer()


# --------------------------------------------------------------------------- vocabulary


@runtime_checkable
class Vocabulary(Protocol):
    """Word frequencies used to choose between candidate spellings."""

    def count(self, word: str) -> int:
        """Occurrences of ``word``, which is normalized with the default :class:`ArabicNormalizer`
        (unified alef and hamza-on-alef, ة→ه, ى→ي, no diacritics)."""
        ...


class CorpusVocabulary:
    """Token counts from a corpus, normalized the same way as candidate lookups.

    >>> CorpusVocabulary.from_texts(["وصلت الطائرة إلى المطار"]).count("المطار")
    1
    """

    def __init__(self, counts: Mapping[str, int]) -> None:
        self._counts = dict(counts)

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> CorpusVocabulary:
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(tokenize(_NORM(text)))
        return cls(counts)

    def count(self, word: str) -> int:
        return self._counts.get(word, 0)

    def __len__(self) -> int:
        return len(self._counts)


# --------------------------------------------------------------------------- tables

#: Closed-class words (pronouns, prepositions, question words, particles) with fixed spellings.
#: Content words are never listed here; they go through the rules and the vocabulary.
LEXICON: dict[str, str] = {
    # MSA prepositions, particles and conjunction-like words
    "fi": "في", "fe": "في", "min": "من", "mn": "من", "men": "من", "man": "من", "3an": "عن",
    "3ala": "على", "3la": "على", "ila": "إلى", "ela": "إلى", "ma3": "مع", "ma3a": "مع",
    "hal": "هل", "ma": "ما", "la": "لا", "lam": "لم", "lan": "لن", "an": "أن", "anna": "أن",
    "inna": "إن", "aw": "أو", "am": "أم", "thumma": "ثم", "bayn": "بين", "bain": "بين",
    "ba3d": "بعد", "qabl": "قبل", "3ind": "عند", "7atta": "حتى", "kull": "كل", "kol": "كل",
    "kul": "كل", "ya": "يا", "itha": "إذا", "iza": "إذا", "idha": "إذا",
    # pronouns and demonstratives
    "ana": "أنا", "huwa": "هو", "howa": "هو", "hua": "هو", "hiya": "هي", "hia": "هي",
    "heya": "هي", "hum": "هم", "nahnu": "نحن", "inta": "انت", "enta": "انت", "inti": "انتي",
    "enti": "انتي", "hatha": "هذا", "haza": "هذا", "hathihi": "هذه", "hazihi": "هذه",
    "hathih": "هذه", "thalik": "ذلك", "zalik": "ذلك", "allathi": "الذي", "allazi": "الذي",
    "allati": "التي", "allathina": "الذين", "allazina": "الذين", "illi": "اللي", "elli": "اللي",
    "da": "ده", "di": "دي",
    # question words, MSA and dialect
    "mata": "متى", "ayna": "أين", "kam": "كم", "kayfa": "كيف", "kaifa": "كيف", "kayf": "كيف",
    "kaif": "كيف", "limatha": "لماذا", "limaza": "لماذا", "lematha": "لماذا", "matha": "ماذا",
    "maza": "ماذا", "ay": "أي", "ayy": "أي", "shu": "شو", "shou": "شو", "sho": "شو",
    "wesh": "وش", "wish": "وش", "wain": "وين", "wein": "وين", "ween": "وين", "fen": "فين",
    "fein": "فين", "feen": "فين", "leh": "ليه", "lesh": "ليش", "leish": "ليش", "eh": "إيه",
    "eih": "إيه", "ezzay": "إزاي", "ezay": "إزاي", "izzay": "إزاي",
    # negation and dialect particles
    "mish": "مش", "mesh": "مش", "mush": "مش", "msh": "مش", "mo": "مو", "mu": "مو",
    "keda": "كده", "kida": "كده", "kda": "كده",
    # names and formulae with irregular spelling
    "allah": "الله", "ibn": "ابن", "bin": "بن", "abu": "أبو", "abou": "أبو",
    "inshallah": "إن شاء الله", "mashallah": "ما شاء الله", "bismillah": "بسم الله",
    "wallah": "والله",
}  # fmt: skip

#: Proclitics written as separate Latin words or hyphenated but attached in Arabic script.
_PROCLITICS = {
    "w": "و", "wa": "و", "we": "و", "wi": "و", "b": "ب", "bi": "ب", "be": "ب",
    "li": "ل", "le": "ل", "f": "ف", "fa": "ف", "ka": "ك",
}  # fmt: skip
_ARTICLES = frozenset({"el", "al", "il", "l"})
#: Proclitic + article in one Latin word (``wel``, ``bil``, ``lil``).
_ARTICLE_COMBOS = {
    "wel": "وال", "wil": "وال", "wal": "وال", "wl": "وال", "bel": "بال", "bil": "بال",
    "bal": "بال", "lel": "لل", "lil": "لل",
}  # fmt: skip
#: Preposition + article written as one Latin word but as two Arabic words.
_SPLIT_COMBOS = {"fel": "في", "fil": "في", "3al": "على"}

#: Latin renderings of the sun letters, which assimilate the article's lam (``esh-shams``).
_SUN_RENDERINGS = (
    "sh", "ch", "th", "dh", "6'", "9'", "t", "d", "r", "z", "s", "l", "n", "6", "9",
)  # fmt: skip

_CONSONANT_UNITS = (
    "3'", "7'", "6'", "9'", "sh", "ch", "kh", "gh", "th", "dh",
    "b", "t", "j", "g", "7", "5", "d", "r", "z", "s", "9", "6", "3", "8", "f", "v", "q",
    "k", "l", "m", "n", "h", "w", "y", "p", "x", "c", "2",
)  # fmt: skip
_VOWEL_UNITS = ("aa", "ee", "ii", "oo", "ou", "uu", "a", "e", "i", "o", "u")

#: Options per consonant, the default first. ``2`` (hamza) is resolved from context instead.
_CONSONANTS: dict[str, tuple[str, ...]] = {
    "b": ("ب",), "p": ("ب",), "t": ("ت", "ط"), "th": ("ث", "ذ", "ت"), "j": ("ج",),
    "g": ("ج", "ق", "غ"), "7": ("ح",), "kh": ("خ",), "5": ("خ",), "7'": ("خ",),
    "d": ("د", "ض", "ذ"), "dh": ("ذ", "ض", "ظ"), "r": ("ر",), "z": ("ز", "ظ", "ذ"),
    "s": ("س", "ص", "ث"), "sh": ("ش",), "ch": ("ش",), "9": ("ص", "ق"), "9'": ("ض",),
    "6": ("ط", "ظ"), "6'": ("ظ",), "3": ("ع",), "3'": ("غ",), "gh": ("غ",), "8": ("غ", "ق"),
    "f": ("ف",), "v": ("ف",), "q": ("ق",), "k": ("ك", "ق"), "l": ("ل",), "m": ("م",),
    "n": ("ن",), "h": ("ه", "ح"), "w": ("و",), "y": ("ي",), "x": ("كس",), "c": ("ك", "س"),
}  # fmt: skip
_HAMZA_SEATS = ("ئ", "ؤ", "أ", "ء")

_I_CLASS = frozenset({"i", "e", "ee", "ii"})
_U_CLASS = frozenset({"o", "u", "oo", "ou", "uu"})
_A_CLASS = frozenset({"a", "aa"})

#: Word-initial vowels: carried by alef (hamza forms are equal after normalization, so only one is
#: listed), or a dropped ع (``ali`` for علي, ``omar`` for عمر).
_INITIAL_VOWEL: dict[str, tuple[str, ...]] = {
    "a": ("أ", "ع"), "aa": ("آ", "عا"), "e": ("ا", "ع"), "i": ("ا", "ع"),
    "ee": ("اي", "عي"), "ii": ("اي", "عي"),
    "o": ("أ", "أو", "ع", "عو"), "u": ("أ", "أو", "ع", "عو"),
    "oo": ("أو", "عو"), "ou": ("أو", "عو"), "uu": ("أو", "عو"),
}  # fmt: skip
_LONG_VOWEL = {"aa": "ا", "ee": "ي", "ii": "ي", "oo": "و", "ou": "و", "uu": "و"}

_LATIN_PIECE = re.compile(r"^[a-z0-9'-]+$")
_HAS_LETTER = re.compile(r"[a-z]")
_ARABIZI_DIGIT_WORD = re.compile(r"[235679]")
_LEADING = "\"'(«["
_TRAILING = "?.,!;:\"')»]"
_PUNCT = {"?": "؟", ",": "،", ";": "؛"}
#: Lexicon words that are also common English (or Romance) words, so they do not mark a query
#: as Arabizi on their own.
_NOT_MARKERS = frozenset({"an", "am", "in", "man", "men", "bin", "da", "di", "mo", "mu", "eh"})


# --------------------------------------------------------------------------- lattice


@dataclass(frozen=True)
class _Unit:
    key: str
    vowel: bool


def _parse(stem: str) -> list[_Unit]:
    """Split a Latin stem into consonant and vowel units, longest match first."""
    units: list[_Unit] = []
    i = 0
    while i < len(stem):
        unit: _Unit | None = None
        for key in _VOWEL_UNITS:
            if stem.startswith(key, i):
                unit = _Unit(key, True)
                break
        for key in _CONSONANT_UNITS:
            if stem.startswith(key, i) and (unit is None or len(key) > len(unit.key)):
                unit = _Unit(key, False)
                break
        if unit is None:  # apostrophe or another stray character
            i += 1
            continue
        # A diphthong glide: "ai"/"ei" before a consonant or at the end is y, "au" is w.
        if unit.key in ("i", "u") and units and units[-1].key in ("a", "e"):
            nxt = stem[i + 1 : i + 2]
            if nxt == "" or nxt not in "aeiou":
                unit = _Unit("y" if unit.key == "i" else "w", False)
        units.append(unit)
        i += len(unit.key)
    out: list[_Unit] = []
    for unit in units:
        if out and not unit.vowel and out[-1] == unit:
            continue  # a doubled consonant is one letter with shadda, which is not written
        if out and not unit.vowel and out[-1].vowel and len(out) > 1:
            # A short vowel gliding into its own consonant: "iy" is ي, "uw" is و.
            prev = out[-1].key
            if (unit.key == "y" and prev in ("i", "e")) or (unit.key == "w" and prev in ("u", "o")):
                out[-1] = unit
                continue
        out.append(unit)
    return out


def _vowel_class(unit: _Unit | None) -> str:
    if unit is None or not unit.vowel:
        return ""
    if unit.key in _I_CLASS:
        return "i"
    if unit.key in _U_CLASS:
        return "u"
    return "a"


def _hamza_options(prev: _Unit | None, nxt: _Unit | None, initial: bool) -> tuple[str, ...]:
    """Hamza seat from the neighbouring vowels (kasra > damma > fatha), then ق: Egyptian and
    Levantine writers use 2 for the glottal stop that replaces ق (``2ahwa`` قهوة)."""
    if initial:
        return ("إ" if _vowel_class(nxt) == "i" else "أ", "ق")
    if nxt is None:
        return ("ء", "ق", "أ", "ئ")
    classes = {_vowel_class(prev), _vowel_class(nxt)}
    seat = "ئ" if "i" in classes else "ؤ" if "u" in classes else "أ" if "a" in classes else "ء"
    return (seat, "ق", *(s for s in _HAMZA_SEATS if s != seat))


def _is_mafaail(units: Sequence[_Unit]) -> bool:
    """C a C a C i C (``rawatib``, ``masajid``, ``qaba2il``): the broken plural مفاعل, whose second
    a is long and whose i is short."""
    shape = "".join("V" if u.vowel else "C" for u in units)
    keys = [u.key for u in units]
    return shape == "CVCVCVC" and keys[1] == keys[3] == "a" and keys[5] in ("i", "e")


def _ending(units: Sequence[_Unit], consonants: int) -> tuple[str, ...] | None:
    """Options for word endings that absorb the vowel before them: -ah/-eh, -at, -an."""
    n = len(units)
    if n < 2 or units[-1].vowel or units[-2].key not in ("a", "e"):
        return None
    key, vowel = units[-1].key, units[-2].key
    if key == "h" and consonants >= 3:
        # Final -ah/-eh is usually taa marbuta.
        return ("ة", "ه", "اه", "ح", "اح") if vowel == "a" else ("ة", "ه", "يه")
    if vowel != "a" or n <= 3:
        return None
    if key == "t":
        return ("ة", "ت", "ات")  # construct-state taa marbuta, a verb ending or a plural
    if key == "n":
        return ("ان", "ا", "ن")  # long a + n (رمضان) or an adverb's tanween (تقريبا)
    return None


def _final_vowel(units: Sequence[_Unit], consonants: int) -> tuple[str, ...]:
    key, prev = units[-1].key, units[-2].key
    if key in ("a", "aa"):
        if prev == "2":
            return ("", "ا")  # the hamza already ends the word: سماء
        alef = key == "aa" or consonants <= 1 or prev == "h"  # includes the suffix -ha: أهدافها
        return ("ا", "ى", "ة", "ه") if alef else ("ة", "ا", "ى", "ه")
    if key == "e":
        return ("ي", "ه", "ة") if consonants <= 1 else ("ة", "ه", "ي")
    if key in _I_CLASS:
        return ("ي", "ى")
    # The suffix -hu is written ه alone: اختاره.
    return ("", "و") if prev == "h" and key in ("u", "o") else ("و", "ه")


def _internal_vowel(units: Sequence[_Unit], i: int, end: int, mafaail: bool) -> tuple[str, ...]:
    key, prev = units[i].key, units[i - 1].key
    nxt = units[i + 1].key
    if key in _LONG_VOWEL:
        return (_LONG_VOWEL[key],)
    if key == "a":
        # Long before a final hamza (سماء), a hamza + i (قائد), and in مفاعل plurals.
        after = units[i + 2].key if i + 2 < len(units) else ""
        long_a = (nxt == "2" and after in ("", "i")) or (mafaail and i == 3)
        return ("ا", "") if long_a else ("", "ا")
    if key == "e" and not (mafaail and i == 5):
        return ("", "ي", "ا")
    letter = "ي" if key in ("i", "e") else "و"
    final_syllable = i == end - 2 and not units[end - 1].vowel and not mafaail
    # Not a suffix vowel, nor after its own glide (طيب) or a hamza (طائف).
    glide = prev in ("2", "y" if letter == "ي" else "w")
    return (letter, "") if final_syllable and not glide else ("", letter)


def _lattice(stem: str) -> list[tuple[str, ...]]:
    """Letter options per position; the first option of each is the rule-based default."""
    units = _parse(stem)
    n = len(units)
    consonants = sum(not u.vowel for u in units)
    # Pronoun suffixes -ak/-ik/-uk and -ih/-uh: the suffix vowel is short, and the stem before it
    # keeps its own final-syllable vowel (شلونك, كيفك, والده).
    end = n
    if (
        n >= 4
        and not units[-1].vowel
        and units[-2].key in ("a", "e", "i", "o", "u")
        and (units[-1].key == "k" or (units[-1].key == "h" and units[-2].key in ("i", "u", "o")))
    ):
        end = n - 2
    mafaail = _is_mafaail(units)
    ending = _ending(units, consonants)
    slots: list[tuple[str, ...]] = []
    for i, unit in enumerate(units):
        if ending is not None and i >= n - 2:
            slots.append(("",) if i == n - 2 else ending)
        elif unit.key == "2":
            prev = units[i - 1] if i > 0 else None
            slots.append(_hamza_options(prev, units[i + 1] if i + 1 < n else None, i == 0))
        elif not unit.vowel:
            slots.append(_CONSONANTS[unit.key])
        elif i == 0:
            slots.append(_INITIAL_VOWEL[unit.key])
        elif i == n - 1:
            slots.append(_final_vowel(units, consonants))
        else:
            slots.append(_internal_vowel(units, i, end, mafaail))
    return slots


def _enumerate(slots: Sequence[tuple[str, ...]], budget: int) -> list[tuple[int, str]]:
    """All spellings whose cost (sum of option indices) is at most ``budget``, as
    ``(cost, spelling)`` sorted by cost; equal costs keep lexicographic order of the choices."""
    found: list[tuple[int, str]] = []

    def walk(i: int, cost: int, letters: list[str]) -> None:
        if i == len(slots):
            found.append((cost, "".join(letters)))
            return
        for index, option in enumerate(slots[i]):
            if cost + index > budget:
                break
            letters.append(option)
            walk(i + 1, cost + index, letters)
            letters.pop()

    walk(0, 0, [])
    found.sort(key=lambda c: c[0])  # stable
    return found


# --------------------------------------------------------------------------- segmentation


@dataclass(frozen=True)
class _Reading:
    prefix: str
    stem: str
    cost: int


def _readings(piece: str, article_pending: bool = False) -> list[_Reading]:
    """Alternative segmentations of one Latin piece into (attached article, stem).

    ``elbait``/``wilawlad`` carry the article; ``essalam``/``ennas`` carry an assimilated one. The
    unsegmented reading is always kept as an alternative, and no article is read into a word that
    already follows one (``bel albaniyya``)."""
    plain = _Reading("", piece, 0)
    if article_pending:
        return [plain]
    for size in (3, 2):  # article combos: wel-, bil-, lil- ... then el-, al-, il-
        head, rest = piece[:size], piece[size:]
        prefix = _ARTICLE_COMBOS.get(head) if size == 3 else ("ال" if head in _ARTICLES else None)
        if prefix and len(rest) >= 3 and _HAS_LETTER.search(rest):
            return [_Reading(prefix, rest, 0), _Reading("", piece, 1)]
    if piece[:1] in ("a", "e", "i"):
        for sun in _SUN_RENDERINGS:
            if piece.startswith(sun + sun, 1):
                rest = piece[1 + len(sun) :]
                if len(rest) >= 3:
                    article = _Reading("ال", rest, 0)
                    # Word-initial itt-/idd-/izz- is mostly a form-VIII noun (اتحاد, ازدهار).
                    if piece[0] == "i":
                        return [plain, _Reading("ال", rest, 1)]
                    return [article, _Reading("", piece, 1)]
    return [plain]


def candidates(word: str, prefix: str = "") -> list[tuple[int, str, str]]:
    """Candidate spellings for one Latin word as ``(cost, full_word, stem)``, cheapest first.

    ``prefix`` is Arabic already attached in front (proclitics and the article)."""
    found: list[tuple[int, int, str, str]] = []
    for r_index, reading in enumerate(_readings(word, "ال" in prefix or prefix.endswith("لل"))):
        budget = MAX_COST - reading.cost
        slots = _lattice(reading.stem)
        for order, (cost, stem) in enumerate(_enumerate(slots, budget)[:MAX_CANDIDATES]):
            rank = r_index * MAX_CANDIDATES + order
            found.append((reading.cost + cost, rank, prefix + reading.prefix + stem, stem))
    found.sort(key=lambda c: (c[0], c[1]))
    return [(cost, full, stem) for cost, _, full, stem in found]


def _choose(word: str, prefix: str, vocabulary: Vocabulary | None) -> str:
    if vocabulary is None:
        reading = _readings(word, "ال" in prefix or prefix.endswith("لل"))[0]
        return prefix + reading.prefix + "".join(opts[0] for opts in _lattice(reading.stem))
    best_full = ""
    best_count = 0
    best_cost = 0
    seen: set[str] = set()
    for cost, full, stem in candidates(word, prefix):
        key = _NORM(full)
        if key in seen:
            continue
        seen.add(key)
        forms = {key, _NORM(stem)}
        if "ال" in full[: len(full) - len(stem)]:
            forms.add(_NORM("ال" + stem))
        count = sum(vocabulary.count(f) for f in forms)
        if not best_full:
            best_full, best_count, best_cost = full, count, cost
            continue
        # count / (SMOOTHING + cost) compared exactly in integers.
        if count * (SCORE_SMOOTHING + best_cost) > best_count * (SCORE_SMOOTHING + cost):
            best_full, best_count, best_cost = full, count, cost
    return best_full


# --------------------------------------------------------------------------- query level


def _split_punct(token: str) -> tuple[str, str, str]:
    start, end = 0, len(token)
    while start < end and token[start] in _LEADING:
        start += 1
    while end > start and token[end - 1] in _TRAILING:
        if token[end - 1] == "'" and end - 2 >= start and token[end - 2] in "3679":
            break  # 3' 6' 7' 9' are letters
        end -= 1
    return token[:start], token[start:end], token[end:]


def _pieces(core: str) -> list[str]:
    return [p for p in core.split("-") if p]


def is_arabizi(query: str) -> bool:
    """Mostly-Latin query that uses Arabizi digit-letters or unmistakable Arabizi words.

    >>> is_arabizi("wein el ma6ar?"), is_arabizi("shu ismak"), is_arabizi("Hello world")
    (True, True, False)
    """
    words = query.lower().split()
    cores = [_split_punct(w)[1] for w in words]
    latin = [c for c in cores if c and _LATIN_PIECE.match(c) and _HAS_LETTER.search(c)]
    if not words or len(latin) < len(words) / 2:
        return False
    for core in latin:
        if _ARABIZI_DIGIT_WORD.search(core):
            return True
        for piece in _pieces(core):
            if piece in _NOT_MARKERS:
                continue
            if piece in LEXICON or piece in _ARTICLES or piece in _ARTICLE_COMBOS:
                return True
            if piece in _SPLIT_COMBOS:
                return True
    return False


class ArabiziConverter:
    """Convert a Latin-script query to Arabic script (no Arabizi detection; see
    :func:`is_arabizi`).

    >>> from sanad.pipeline.arabizi import CorpusVocabulary
    >>> ArabiziConverter()("el ma6ar")
    'المطر'
    >>> ArabiziConverter(CorpusVocabulary({"المطار": 3}))("el ma6ar")
    'المطار'
    """

    def __init__(self, vocabulary: Vocabulary | None = None) -> None:
        self.vocabulary = vocabulary

    def word(self, piece: str, prefix: str = "") -> str:
        return _choose(piece, prefix, self.vocabulary)

    def __call__(self, query: str) -> str:
        # (lead, piece, tail, joined, latin): ``joined`` when a hyphen ties the piece to the next
        # one; non-Latin tokens (Arabic script, numbers) are kept verbatim.
        pieces: list[tuple[str, str, str, bool, bool]] = []
        for token in query.split():
            lead, core, tail = _split_punct(token)
            low = core.lower()
            if core and _LATIN_PIECE.match(low) and _HAS_LETTER.search(low):
                parts = _pieces(low)
                for j, part in enumerate(parts):
                    last = j == len(parts) - 1
                    lead_j, tail_j = (lead if j == 0 else ""), (tail if last else "")
                    pieces.append((lead_j, part, tail_j, not last, bool(_HAS_LETTER.search(part))))
            else:
                pieces.append((lead, core, tail, False, False))

        out: list[str] = []
        pending = ""  # proclitics and the article waiting for the next word
        pending_lead = ""  # opening punctuation that came with them
        for idx, (lead, piece, raw_tail, joined, latin) in enumerate(pieces):
            tail = "".join(_PUNCT.get(ch, ch) for ch in raw_tail)
            if not latin:
                if pending:
                    out.append(pending_lead + pending)
                    pending, pending_lead = "", ""
                out.append(lead + piece + tail)
                continue
            nxt = pieces[idx + 1] if idx + 1 < len(pieces) else None
            if nxt is not None and nxt[4] and not raw_tail and not nxt[0]:
                clitic = _clitic(piece, nxt[1], joined)
                if clitic is not None:
                    word, attach = clitic
                    if word:
                        out.append(pending_lead + lead + pending + word)
                        pending, pending_lead = "", ""
                    else:
                        pending_lead += lead
                    pending += attach
                    continue
            text = pending + LEXICON[piece] if piece in LEXICON else self.word(piece, pending)
            out.append(pending_lead + lead + text + tail)
            pending, pending_lead = "", ""
        if pending:
            out.append(pending_lead + pending)
        return " ".join(out)


def _clitic(piece: str, nxt: str, joined: bool) -> tuple[str, str] | None:
    """For a piece that attaches to the next word: ``(standalone word, Arabic to attach)``."""
    if (joined or piece not in LEXICON) and _assimilated_article(piece, nxt):
        return "", "ال"
    if piece in _ARTICLES:
        return "", "ال"
    if piece in _ARTICLE_COMBOS:
        return "", _ARTICLE_COMBOS[piece]
    if piece in _SPLIT_COMBOS:
        return _SPLIT_COMBOS[piece], "ال"
    if piece in _PROCLITICS:
        return "", _PROCLITICS[piece]
    return None


def _assimilated_article(piece: str, nxt: str) -> bool:
    """``esh`` before ``shams``, ``is`` before ``salam``: a vowel + sun letter that doubles the next
    word's first consonant is the article."""
    if len(piece) < 2 or piece[0] not in "aei":
        return False
    sun = piece[1:]
    return sun in _SUN_RENDERINGS and nxt.startswith(sun) and len(nxt) > len(sun)


# --------------------------------------------------------------------------- v0.1 baseline

_V01_DIGRAPHS = {
    "sh": "ش", "ch": "ش", "kh": "خ", "gh": "غ", "th": "ث", "dh": "ذ",
    "3'": "غ", "9'": "ض", "6'": "ظ", "aa": "ا", "ee": "ي", "oo": "و", "ou": "و",
}  # fmt: skip
_V01_SINGLE = {
    "2": "ء", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "ق", "9": "ص",
    "b": "ب", "t": "ت", "j": "ج", "g": "ج", "d": "د", "r": "ر", "z": "ز", "s": "س",
    "f": "ف", "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و",
    "y": "ي", "o": "و", "u": "و", "i": "ي", "p": "ب", "v": "ف", "c": "ك", "x": "كس",
}  # fmt: skip
_V01_LATIN_WORD = re.compile(r"^[a-z0-9']+$")


def _v01_word(word: str) -> str:
    out: list[str] = []
    w = word.lower()
    for prefix in ("el", "al", "il"):
        if w.startswith(prefix) and len(w) > 3:
            out.append("ال")
            w = w[2:]
            break
    i = 0
    while i < len(w):
        pair = w[i : i + 2]
        if pair in _V01_DIGRAPHS:
            out.append(_V01_DIGRAPHS[pair])
            i += 2
            continue
        ch = w[i]
        if ch in "ae":
            if i == 0:
                out.append("ا")
            elif i == len(w) - 1:
                out.append("ا" if len(w) <= 3 else "ه")
        elif ch == "2" and i == 0:
            out.append("ا")
        else:
            out.append(_V01_SINGLE.get(ch, ch))
        i += 1
    return "".join(out)


def legacy_arabizi_to_arabic(query: str) -> str:
    """The v0.1 rules (word by word, no detection gate), kept as the evaluation baseline."""
    out = []
    for word in query.split():
        core = word.rstrip("?.,!")
        tail = word[len(core) :].replace("?", "؟").replace(",", "،")
        out.append((_v01_word(core) if _V01_LATIN_WORD.match(core.lower()) else core) + tail)
    return " ".join(out)
