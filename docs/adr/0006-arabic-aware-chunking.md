# ADR 0006: Sentence-aware Arabic chunking with overlap and header awareness

- Status: Accepted
- Date: 2026-11-30

## Context

Retrieval and grounded generation work on chunks, not whole documents. Fixed-size character or
token windows are simple but cut sentences in half, which hurts both retrieval (a fact split
across two chunks matches neither well) and citation (the cited chunk may not contain the whole
supporting sentence).

Arabic punctuation differs from English: sentences end with `.`, `!`, the Arabic question mark
`؟` or the Arabic semicolon `؛`, and long sentences are often chained with the Arabic comma `،`.
English-oriented splitters that only know `.?!` under-split Arabic text. Many enterprise
documents are also structured with headings, and a chunk taken out of its section loses context.

## Decision

`pipeline/chunking.py` provides two chunkers, selected by `ChunkerConfig.kind`:

- `sentence` (default): `split_sentences` splits on `.`, `!`, `؟`, `?`, `؛` and newlines,
  keeping the terminator. `SentenceChunker` packs whole sentences into chunks up to `max_chars`
  (default 800) and repeats the last `overlap` sentences (default 1, maximum 5) at the start of
  the next chunk. Only a sentence longer than a chunk is split, first at `،` or `,`, then at
  spaces, then by characters.
- `header`: `HeaderChunker` splits Markdown-style documents at headings, sentence-chunks each
  section, and sets the chunk title to the document title plus the heading path
  (`Title > Section > Subsection`).
- `none`: passages are indexed as-is (the default for the retrieval track, whose datasets are
  already passage-sized).

Chunk ids are derived from the source id (`<id>#c<n>` or `<id>#s<s>c<n>`) and a chunk-to-parent
map is kept, so evaluation scores relevance at the source-passage level.

## Consequences

- Chunks end at sentence boundaries, which keeps citations meaningful.
- Overlap duplicates some text in the index (more storage, possible near-duplicate hits) in
  exchange for context continuity across boundaries.
- Character limits are a proxy for model tokens; Arabic tokenization varies by model, so
  `max_chars` may need tuning for a given embedder's sequence limit.
- The splitter is rule-based and does not handle abbreviations or numbers with periods
  specially; such text may be over-split.

## Alternatives considered

- **Fixed-size token windows.** Rejected as default for the reasons in Context.
- **Semantic chunking with embeddings.** Rejected as default: needs a model at index time and is
  harder to reproduce; can be added as another `Chunker`.
- **Language-agnostic sentence segmentation libraries.** Rejected: extra dependency, and
  behaviour on Arabic punctuation and dialectal text would need its own evaluation.
