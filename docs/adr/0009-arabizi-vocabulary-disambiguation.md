# ADR 0009: Arabizi conversion with candidate spellings and index-vocabulary disambiguation

- Status: Accepted
- Date: 2026-11-30

## Context

Arabizi (Latin-script chat Arabic) is one of the ways people actually type questions, and a
lexical or dense Arabic retriever cannot match it. Sanad 0.1 converted Arabizi with letter rules
(`sh` → ش, `3` → ع, internal vowels dropped). A review found two problems:

1. **Accuracy.** The rules split the article from its word and could not tell short vowels from
   long ones, so `el ma6ar` (المطار, the airport) became `ال مطر` (rain). On a hand-written gold
   set (below), v0.1 reproduces 23% of Arabic words.
2. **Evaluation bias.** The ladder's noisy Arabizi queries were produced by Sanad's forward
   transliterator, and the normalizer inverts rules of the same family. The step-6 gain on those
   queries was a round-trip upper bound, not evidence about real users.

Arabizi spelling is ambiguous by nature. Writers mark the article as `el`, `al`, `il`, `l-` or
assimilate it (`esh-shams`); they write short vowels Arabic script omits and long vowels with the
same letter (`ma6ar` is مطار, `madrasa` is مدرسة); digits vary by region (`9` is ص in the Gulf and
ق in the Maghreb; Egyptians and Levantines write `2` for the glottal stop that replaces ق). No
fixed rule set can be right for all of these, but the right spelling is usually the one that
exists in the documents being searched.

## Decision

Arabizi conversion (`sanad.pipeline.arabizi`) has two stages.

1. **Rules produce a lattice of spellings, not one spelling.** Queries are segmented into Arabic
   words first: the article and the proclitics `w-`, `b-`, `l-`, `f-` attach to the next word
   (written separately, hyphenated or joined, including assimilated `esh-`, `is-`, `et-`), `fil`
   and `3al` split into في/على + ال, and a closed-class lexicon fixes pronouns, prepositions and
   question words. Each Latin word is then parsed into units (digit letters `2 3 3' 5 6 6' 7 7' 8
   9 9'`, digraphs `sh ch kh gh th dh`, long vowels `aa ee ii oo ou uu`, doubled consonants
   collapsed because shadda is not written) and every unit gets an ordered list of Arabic options,
   default first: an internal `a` is dropped before it is lengthened, `s` is س before ص before ث,
   final `-a/-ah/-eh` is ة, hamza takes its seat from the neighbouring vowels, and so on. A few
   morphological defaults are encoded where they are reliable (the مفاعل plural `rawatib`, pronoun
   suffixes `-ak/-ik/-ha/-hu`, long `a` before a final hamza).
2. **A vocabulary chooses among candidates.** Candidates are enumerated by cost (the sum of
   option indices, at most 3, at most 400 per word) in a fixed order. Each is scored
   `count / (2 + cost)`, where `count` is the frequency of the candidate (with and without its
   article) in a `Vocabulary`, compared in integers, ties broken by enumeration order. Without a
   vocabulary, or when no candidate is attested, the all-default spelling is used.

`Vocabulary` is a one-method protocol (`count(normalized_word) -> int`). The reference pipeline
builds a `CorpusVocabulary` from the chunks it indexes and hands it to the Arabizi stage after
indexing (`use_index_vocabulary`, default on): a search system legitimately knows its own index.
Other deployments can plug in a general Arabic frequency list.

The evaluation is separated from the forward transliterator:

- `data/arabizi_gold.jsonl`: 188 hand-written Arabizi → Arabic pairs (MSA, Gulf, Egyptian,
  Levantine) with a dev/test split; rules were developed on `dev` and `test` was scored once.
  The `arabizi` track reports word accuracy, open-class word accuracy, CER and detection rate for
  v0.1, the v0.2 rules alone and v0.2 with the ARCD corpus vocabulary.
- `data/arcd_arabizi_independent.jsonl`: hand-written Arabizi rewrites of the 300 ladder
  questions. The ladder scores every step on them (`independent_arabizi`), and keeps the v0.1
  normalizer as step 6 so the v0.2 converter (step 7) is measured as one more step.

## Consequences

- On the gold set, normalized word accuracy rises from 0.230 (v0.1) to 0.632 with the rules alone
  and 0.796 with the corpus vocabulary; normalized CER falls from 0.388 to 0.085 and 0.050. The
  held-out test split (0.619 and 0.796) matches the dev split, so the rules were not fitted to
  the pairs they were developed on.
- In the ladder (300 ARCD questions, hybrid retrieval with reranking), nDCG@10 on the
  hand-written Arabizi rewrites is 0.139 without query normalization, 0.490 with the v0.1 rules
  and 0.833 with v0.2, against 0.847 on the clean questions. On the rule-made noisy mix the gain
  is +0.027 (0.773 → 0.800), still an upper bound for that column.
- The vocabulary is what fixes `el ma6ar`: the rules alone still give المطر, because both
  spellings are plausible. A regression test pins المطار when the vocabulary contains it.
- A vocabulary from an MSA corpus can override correct colloquial spellings with frequent MSA
  words (منيح → منح, كمان → كما); on the Levantine pairs the vocabulary lowers word accuracy
  slightly (0.673 → 0.653). A dialect-aware frequency list would help; the protocol allows one.
- The ARCD corpus has only 460 passages, so its vocabulary is small and close to the questions.
  On a large index there are more competing attested spellings; the gains measured here may be
  optimistic for that setting.
- Detection is wider than v0.1 (digit-free queries such as `shu ismak` are recognised through
  unmistakable Arabizi words), but single place names without digits (`baghdad`) are left as
  Latin text because they cannot be told apart from English.
- The candidate search is exponential in principle; the cost budget and the 400-candidate cap
  keep it small: converting the 300 independent ladder queries took about 0.2 ms per word
  (1.4 ms per query) in Python with the ARCD vocabulary, on a CPU busy with another run.
  Everything is deterministic.
- The JavaScript playground mirrors the module, and the parity test now also runs in a headless
  Chromium-based browser when Node is not installed.

## Alternatives considered

- **More rules only.** Every additional rule fixes some words and breaks others; vowel length in
  particular cannot be recovered from Arabizi alone. Rules without a vocabulary reach 0.632.
- **A character-level seq2seq or LLM transliterator.** Likely more accurate on colloquial text,
  but it needs training data or a model call per query, is harder to make deterministic, and the
  `llm_rewrite` stage already covers that option. The rule-plus-vocabulary converter is a fast,
  dependency-free default that can sit in front of either.
- **A general Arabic word list instead of the index.** Useful, and supported through the
  protocol, but it adds a large data dependency and still lacks the domain's names; the index
  vocabulary is free and always in domain.
- **Evaluating on the forward transliterator's output.** Rejected: that is the round-trip bias
  this ADR exists to remove.
