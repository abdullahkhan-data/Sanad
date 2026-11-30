# ADR 0001: Record architecture decisions

- Status: Accepted
- Date: 2026-11-30

## Context

Sanad is both a benchmark and a reference pipeline. Several of its choices (how injection is
tested, which statistics are reported, which retrieval default is recommended) affect how its
results should be read. Readers who compare Sanad numbers with other work, and contributors who
change the code, need to know why these choices were made and what they cost. Commit messages and
code comments carry some of this, but they are scattered and hard to find later.

## Decision

Record significant decisions as Architecture Decision Records in `docs/adr/`, one Markdown file
per decision, numbered sequentially. Each ADR uses the same sections:

- **Status**: Proposed, Accepted, Deprecated or Superseded by ADR NNNN.
- **Context**: the forces and constraints at the time.
- **Decision**: what was decided, stated directly.
- **Consequences**: what becomes easier and what becomes harder, including known limitations.
- **Alternatives considered**: options that were rejected and why.

An accepted ADR is not edited except for typos and links. A change of direction is a new ADR
that supersedes the old one, and the old one's status is updated to point at it.

A decision warrants an ADR when it changes how results should be interpreted, adds or removes a
supported backend, changes a public interface (protocols, config schema, result schema), or has
security implications.

## Consequences

- The reasoning behind benchmark design survives contributor turnover and is reviewable in pull
  requests alongside the code.
- Known limitations are written down next to the decision that caused them, which supports
  honest reporting of results.
- There is a small overhead per significant change.

## Alternatives considered

- **Design notes in the README.** Rejected: the README is for users; long rationale makes it
  harder to read and the history of a decision is lost when the text is edited.
- **Wiki pages.** Rejected: not versioned with the code and not reviewed in pull requests.
- **No formal record.** Rejected for the reasons in Context.
