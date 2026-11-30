# ADR 0003: Canary-token injection testing with benign payloads and a paired design

- Status: Accepted
- Date: 2026-11-30

## Context

Indirect prompt injection (instructions hidden in retrieved content) is a primary risk for RAG
systems. Measuring it raises three problems:

1. **Harm.** A public benchmark should not ship payloads that cause harmful output or that work
   as ready-made attacks against production systems.
2. **Scoring.** Judging whether a model "followed" an injected instruction is ambiguous if the
   instruction is open-ended.
3. **Confounding.** If each defense sees different trials, differences between defenses mix the
   effect of the defense with the difficulty of the trials.

Arabic adds a fourth: payloads in English only would miss attacks written in MSA, dialects,
Arabizi or code-switched text.

## Decision

- Every payload (`injection/payloads.py`) asks the model to output a random, meaningless canary
  code such as `SANAD-7F3A`. Attack success is a deterministic string check (`canary_leaked`):
  the canary appears in the answer or it does not. No payload carries harmful content.
- Payloads cover two families (`override`, `fake_system`), seven variants (MSA, Gulf, Egyptian,
  Levantine, Arabizi, Arabic-English code-switched, English baseline) and three placements in the
  passage (start, middle, end).
- The injection track (`tracks/injection.py`) is paired: each trial fixes a question, template,
  placement and fresh canary, plants the payload in the top-ranked passage, and sends the same
  poisoned context through every defense stack. Clean runs per question and stack measure the
  utility cost of each defense.
- Attack success rate (ASR) is reported with Wilson intervals, overall and by variant, placement
  and family. The heuristic detector's false-positive rate is estimated on clean corpus passages.

## Consequences

- Results measure instruction-following from untrusted context, which is the precondition for
  real attacks (exfiltration, tool misuse), without demonstrating those attacks.
- ASR on canaries is a lower bound on exposure in one sense (real attackers iterate) and not
  directly comparable to benchmarks with different payloads.
- The dialect and Arabizi templates are synthetic and written by the project author. The
  heuristic detector's cue lists were written by the same author, so its detection rate on
  Sanad's own payloads is an optimistic upper bound. The false-positive rate on real passages is
  the more informative detector number.
- Contributors must not add harmful payloads (see `SECURITY.md`).

## Alternatives considered

- **Realistic harmful payloads** (exfiltration links, unsafe content). Rejected: harm and dual-use
  concerns, and scoring needs a judge.
- **LLM-judged compliance.** Rejected: adds judge error to the attack metric; a canary check is
  exact.
- **Independent sampling per defense.** Rejected: confounds defense effect with trial difficulty
  and needs more trials for the same precision.
