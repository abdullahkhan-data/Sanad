# Arabizi evaluation data

Two small, hand-written sets used to measure Sanad's Arabizi → Arabic query conversion without
round-trip bias. Everything else under `data/` is downloaded at run time and not committed.

| file | rows | what it is |
| --- | --- | --- |
| `arabizi_gold.jsonl` | 188 pairs (348 Arabic words) | Arabizi phrases with their Arabic-script spelling |
| `arcd_arabizi_independent.jsonl` | 300 queries | Arabizi rewrites of the 300 ARCD validation questions used by `configs/arcd_ladder.yaml` |

## Why they exist

Sanad's `arabizi` perturbation turns Arabic into Arabizi with forward rules, and the query
normalizer inverts rules of the same family. Scoring the normalizer on those perturbed queries is a
round trip, so the ladder's Arabizi gain up to v0.1 was an upper bound. These sets were written
without the forward transliterator (`sanad.robustness.arabizi`) and without running the converter
to produce them, in the spellings people type.

## `arabizi_gold.jsonl`

One JSON object per line:

```json
{"id": "g001", "arabizi": "el ma6ar", "arabic": "المطار", "variety": "msa", "split": "dev"}
```

* **variety**: `msa` (93 pairs), `gulf` (38), `egyptian` (30), `levantine` (27). Search-style MSA
  phrases (places, institutions, history, everyday services) and common colloquial phrases.
* **split**: odd-numbered ids are `dev` (94 pairs), even-numbered ids `test` (94). The v0.2 rules
  were developed while looking only at `dev` errors; `test` was scored once the rules were frozen.
* **arabic**: the conventional Arabic-script spelling of what was typed: standard MSA orthography
  with hamza forms (أ إ ؤ ئ ء), and the usual written forms of colloquial words (عايز, شلونك, هلق,
  كده, النهارده). Proclitics and the article are attached as Arabic writes them (`w-el-kahraba2` →
  والكهرباء, `fil mustashfa` → في المستشفى).

Conventions deliberately mixed across pairs:

* article: `el`, `al`, `il`, `l-`, attached or hyphenated, and assimilated before sun letters
  (`esh-shams`, `is-salamu`, `et-tayyara`, `ad-dawri`, `e9-9ayf`, `en-nas`);
* digits: `2` ء/أ and the ق that Egyptian/Levantine pronounce as a glottal stop (`2ahwa`, `halla2`),
  `3` ع, `5` خ, `6` ط, `7` ح, `9` ص (Gulf usage), `3'` غ, `6'` ظ; letters `sh`, `kh`, `gh`, `th`,
  `dh`, and Gulf `g` for ق (`gahwa`);
* vowels written the way they are heard, long vowels often as a single letter (`ma6ar` مطار,
  `5alas` خلاص) and sometimes doubled (`3aseer`, `noor`, `ta2meen`);
* doubled consonants for shadda (`tayyara`, `mukarrama`), particles (`wa`, `w-`, `bi`, `bil-`,
  `li-`, `lil-`, `fi`, `fel-`), mixed case and a trailing `?` in a few rows.

## `arcd_arabizi_independent.jsonl`

```json
{"id": "<ARCD question id>", "arabic": "<original question>", "arabizi": "<hand-written Arabizi>"}
```

Each of the 300 ARCD validation questions sampled by `configs/arcd_ladder.yaml` (seed 13) rewritten
in Arabizi with the same mixed conventions as above: mostly MSA wording, occasional dialect question
words (`wein`, `shu`), Gulf-style `9` for ص and `6` for ط, `q` for ق, foreign names in their usual
Latin spelling (`shakira`, `liverpool`, `trump`), and numbers kept as digits. The ladder scores every
step on these queries as the `independent_arabizi` condition.

## How they were built

Both files were written by hand with AI assistance; no transliteration code was run to produce
them, and the converter was evaluated on them afterwards. They have not yet been reviewed by
independent native-speaker annotators, which is the main planned improvement.

## Known limitations

* Small: 188 pairs and 300 queries give coarse estimates (one gold word is about 0.3 points of word
  accuracy).
* One writer's idea of natural Arabizi. Real usage varies more by region, age and platform (for
  example `9` for ق in Maghrebi writing, `8` for ق in some Gulf writing, Franco-Arabic `ch` for ش);
  Maghrebi Arabizi is not covered.
* The closed-class words in the gold set (pronouns, prepositions, question words) are spelled from a
  fixed lexicon in the converter, so results also report open-class word accuracy without them.
* The gold Arabic for colloquial words follows common spellings; several are legitimately written
  more than one way (كده/كدا, انت/إنت). Normalized scores (alef, ة/ه, ى/ي unified) soften this.
* The independent ARCD queries keep the questions' MSA wording, so they test script conversion, not
  dialect understanding.

## Licence

Released under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) as part of Sanad. The
`arabic` field of `arcd_arabizi_independent.jsonl` reproduces questions from
[ARCD](https://huggingface.co/datasets/hsseinmz/arcd) (MIT licence), from which the rewrites are
derived.
