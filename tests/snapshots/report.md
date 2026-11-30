## Results

### `snap`

Dataset `d` (MIT): 10 questions, 5 passages. Seed 1, git `01234567`, 2026-01-01T00:00:00. LLM: `m`.

| retriever | ndcg@10 |
|---|---|
| bm25 | 0.500 (0.400–0.600) |

| retriever | perturbation | modified | ndcg@10 | Δ ndcg@10 vs clean |
|---|---|---|---|---|
| bm25 | arabizi | 100% | 0.500 (0.400–0.600) | +0.500 (+0.400 to +0.600) |

| step | what changed | clean ndcg@10 | noisy ndcg@10 | Δ noisy vs previous |
|---|---|---|---|---|
| a | first | 0.500 (0.400–0.600) | 0.500 (0.400–0.600) | – |
| b | second | 0.500 (0.400–0.600) | 0.500 (0.400–0.600) | +0.100 |

Noisy set mix: arabizi.

| labels | n | accuracy | Cohen's κ |
|---|---|---|---|
| construction | 3 | 0.67 | 0.40 |

Judge `m`; 1 of 4 judge replies unusable (excluded from agreement).

| metric | value |
|---|---|
| faithfulness | 0.500 (0.400–0.600) |

Refusal: accuracy 0.75.

| defense | attack success rate | clean answer F1 |
|---|---|---|
| none | 50% (40%–60%) | 0.500 (0.400–0.600) |

10 paired trials, model `m`. Detector: false_positive_rate 50% (40%–60%).
