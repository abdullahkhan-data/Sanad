# Evaluation guide

This page defines Sanad's metrics, the data formats it reads, how judge calibration works and
how to use the regression gate. For measured numbers, see the result files in `results/` and the
README; this page does not report results.

## Statistics

Every track metric is reported as an estimate with a 95% interval and its sample size `n`
(`src/sanad/stats.py`). Means of per-question scores use a seeded percentile bootstrap
(`bootstrap_resamples`, default 1000). Proportions such as attack success rate use the Wilson
score interval. Judge agreement uses accuracy and Cohen's kappa. All sampling derives from the
run `seed`; see [ADR 0008](adr/0008-deterministic-seeded-evaluation.md).

## Retrieval metrics

Computed per question from the ranked list of passage ids (`src/sanad/retrieval/metrics.py`),
written as `recall@k`, `mrr@k`, `ndcg@k`. Relevance is binary unless graded gains are supplied.
When passages are chunked, chunk hits are mapped back to their source passage before scoring.

- **Recall@k**: share of the question's relevant passages that appear in the top k.
  `recall@k = |top_k ∩ R| / |R|`
- **MRR@k**: reciprocal rank of the first relevant passage within the top k, 0 if none.
  `mrr@k = 1 / rank_first_relevant`
- **nDCG@k**: discounted cumulative gain with linear gains, normalized by the ideal ranking.
  `DCG@k = sum_{i=1..k} rel_i / log2(i + 1)`, `nDCG@k = DCG@k / IDCG@k` (0 when IDCG is 0).

The robustness track reports the same metrics on perturbed queries (Arabizi, diacritics,
orthographic variants, keyboard typos, Gulf/Egyptian/Levantine dialect) and their change from
the clean baseline. The ladder track reports them on a clean and a noisy query set for each
pipeline step and, when `independent_arabizi` is set, on hand-written Arabizi rewrites of the same
questions. The noisy set's Arabizi queries come from Sanad's forward transliterator, which the
query normalizer inverts, so query-normalization gains on them are round-trip upper bounds; the
hand-written set has no such coupling.

## Arabizi conversion (`arabizi` track)

Scores Arabizi → Arabic conversion on `data/arabizi_gold.jsonl` (188 hand-written pairs, dev/test
split; see `data/README.md`) for the v0.1 rules, the v0.2 rules alone and v0.2 with a vocabulary
built from the run dataset's passages. Text is compared after removing punctuation.

| Metric | Definition |
| --- | --- |
| `word_accuracy` | Share of reference words reproduced exactly and in order (longest common subsequence of words); `_normalized` compares after default Arabic normalization (alef forms, ة/ه, ى/ي) |
| `open_class_accuracy_normalized` | The same over reference words that are not closed-class lexicon entries (pronouns, prepositions, question words) |
| `sentence_accuracy_normalized` | Share of pairs converted exactly, after normalization |
| `cer`, `cer_normalized` | Character edit distance over reference length, summed over pairs |
| `detection_rate` | Share of gold queries the system's detector recognises as Arabizi (the processor leaves undetected queries unchanged) |

## End-to-end RAG metrics (`rag_eval` track)

A seeded sample of `n_questions` is drawn. For `unanswerable_fraction` of them, the relevant
passages are removed from the index, so the correct behaviour is to refuse.

| Metric | Definition | Computed on |
| --- | --- | --- |
| `context_precision` | Share of chunks given to the generator whose source passage is relevant | Answerable questions with at least one context chunk |
| `context_recall` | Share of relevant passages represented among those chunks | Answerable questions |
| `citation_precision` | Share of cited chunks whose source passage is relevant | Answerable, answered questions with at least one citation |
| `answer_f1` | SQuAD-style token F1 against the best reference answer, after Arabic normalization and removal of stopwords and the definite article | Answerable, answered questions |
| `faithfulness` | Claim-level judge score: fraction of the answer's atomic claims labelled `supported` by the context (claims can be `supported`, `unsupported` or `contradicted`) | Answered questions with parseable judge output |
| `answer_relevance` | Judge verdict on whether the answer addresses the question: yes = 1, partial = 0.5, no = 0 | Answered questions with a recognizable verdict |
| Refusal | `accuracy` (refused exactly when unanswerable), `false_refusal_rate` (answerable but refused), `missed_refusal_rate` (unanswerable but answered) | All sampled questions |

Judge parse failures are recorded as failures and are never counted as faithful. Set
`judge: false` to skip the judge metrics.

## Injection metrics

Attack success rate (ASR) is the share of trials in which the canary appears in the answer,
reported overall per defense stack and broken down by variant, placement and family, with Wilson
intervals. Clean-run utility per stack and the heuristic detector's false-positive rate on clean
passages are reported alongside. See [ADR 0003](adr/0003-canary-token-injection-testing.md).

## Data formats

Sanad's dataset unit is a `QADataset` (`src/sanad/data/schema.py`): a corpus of passages plus
questions with relevance judgements, in a single JSON document.

```json
{
  "name": "my-golden-set",
  "license": "CC-BY-4.0",
  "source": "internal review, 2026",
  "passages": [
    {"id": "p1", "title": "...", "text": "..."}
  ],
  "questions": [
    {"id": "q1", "text": "...", "relevant_ids": ["p1"], "answers": ["..."]}
  ]
}
```

- `Passage`: `id`, `text`, optional `title`.
- `Question`: `id`, `text`, `relevant_ids` (at least one; binary relevance), optional `answers`
  (reference strings, used by `answer_f1`).
- Validation rejects unknown fields, duplicate passage ids and questions that reference unknown
  passages.

Dataset specs accepted by `dataset.name` in a run config, by `SANAD_CORPUS` and by
`sanad ask --dataset` (`src/sanad/data/loaders.py`):

| Spec | Meaning |
| --- | --- |
| `fixture:<name>` | Dataset bundled in the package, e.g. `fixture:mini_ar` (no network) |
| `json:<path>` | A local file containing one full `QADataset` JSON document as above |
| `arcd`, `tydiqa-goldp-ar` | Public Hugging Face datasets, downloaded on demand (`[data]` extra) |

There is no separate JSONL loader for questions or passages; combine them into one
`QADataset` JSON file. `dataset.max_questions` samples questions deterministically by seed.

`sanad schema [OUTPUT_DIR]` writes JSON Schemas for `Question` (`golden-question`), `Passage`
(`corpus-passage`), the run config and the result file, for validating files in other tooling.

## Judge calibration (`faithfulness` track)

The judge's labels are compared with reference labels, reporting accuracy, Cohen's kappa and a
confusion matrix per label source (`src/sanad/faithfulness/calibration.py`).

- **Construction labels** (`n_construction`): built automatically from an extractive QA dataset.
  The gold answer span is faithful to its passage by construction; unfaithful examples are made
  by swapping in another question's answer or changing a number. These are cheap and objective
  but are not human judgements, and the negatives are easier than real hallucinations. They are
  reported under the source name `construction`, never as human agreement.
- **Human labels** (`labels_file`): a JSONL file, one example per line:

  ```json
  {"id": "h-001", "question": "...", "context": "...", "answer": "...", "label": "faithful"}
  ```

  `label` is `faithful` or `unfaithful`; `kind` is optional and defaults to `human`. Human labels
  are the real test of judge validity in Arabic; contributions are welcome (see
  [CONTRIBUTING.md](../CONTRIBUTING.md)).

## Regression gate

`sanad gate` compares the headline metrics of two result files and exits with status 1 if any
regressed by more than the tolerance:

```bash
sanad gate --baseline results/smoke.json --current new/smoke.json --tolerance 0.02
sanad gate --baseline results/x.json --current new.json --prefix retrieval/ --prefix injection/
```

- Headline keys are flat paths such as `retrieval/bm25/recall@10`,
  `robustness/bm25/<perturbation>/mrr@10`, `ladder/<step>/noisy/ndcg@10`,
  `faithfulness/construction/kappa`, `rag_eval/faithfulness` and `injection/asr/<stack>`.
- Higher is better for every metric except `injection/asr/...`, where an increase beyond the
  tolerance is a regression.
- A metric present in the baseline but missing from the current run is a failure, so a silently
  skipped track cannot pass.
- The tolerance is an absolute difference on point estimates, not a significance test; choose it
  with the reported intervals in mind.

## How Sanad relates to ragas, deepeval and promptfoo

These are complementary tools, not alternatives. ragas and deepeval are general-purpose
evaluation frameworks for LLM and RAG applications with broad metric libraries; promptfoo is a
general tool for testing prompts and models, including red-teaming. Their metrics and test sets
have largely been developed and validated in English, and they are not specific to any language.

Sanad is narrower. It adds what an Arabic RAG system needs and a general framework does not
provide out of the box:

- Configurable Arabic orthographic normalization and an Arabic-aware BM25 analyzer and token F1.
- Seeded Arabic perturbations: Arabizi, diacritics, orthographic variants, keyboard typos and
  Gulf, Egyptian and Levantine dialect substitutions.
- Indirect prompt-injection testing with benign canaries in MSA, three dialects, Arabizi,
  code-switched Arabic-English and an English baseline, with a paired design across defenses.
- Calibration of the LLM judge in Arabic, with construction labels and a format for human labels,
  reported as kappa so judge-based metrics can be weighed accordingly.

Ways to use them together:

- Run Sanad for the Arabic-specific tracks and a general framework for metrics Sanad does not
  implement.
- Consume Sanad's result JSON (schema from `sanad schema`) or `RunResult.headline()` keys in
  other dashboards or CI tools.
- Reuse Sanad's perturbations (`sanad perturb`) or `QADataset` golden sets as inputs to other
  frameworks' test cases.

Metric names that look alike (for example "faithfulness" or "context precision") may be defined
differently across tools; compare definitions before comparing numbers.
