# Chunking and index projection

A splitter takes a typed `retrieval.Document` and returns original fragments. Sizes and overlap count Unicode runes; `InputSpan` addresses UTF-8 bytes in that input's `Content`. Separators and trimming adjust these ranges while splitting. Repeated text never requires a substring search to recover its coordinates.

Provide `Document.SourceMapping` from the retained representation (for example `source.OriginalText` or `layout.Project`). Every chunk slices that mapping. Derived image descriptions and logical cell text retain support-only precision; absent mapping does not become an exact quote. Source references include the original revision, transformation and access fingerprint.

`SentenceSegmenter.Split(ctx, text)` returns ordered byte ranges. A custom segmenter chooses boundaries, not replacement text. Semantic groups preserve the original bytes between their first and last sentences. Finite nonzero embeddings need not have unit norm.

Projection separates quote content from indexing:

```go
projected, err := chunking.ProjectDocuments(chunks,
    chunking.ProjectionConfig[SourceMeta, ChunkMeta, DocumentMeta]{
        Source: sourceDescriptor,
        MetadataProjector: metadataProjector,
        IndexText: func(c chunking.Chunk[ChunkMeta]) (string, error) {
            return c.Context + "\n" + c.Content, nil
        },
    })
```

The host passes `projected[i].IndexText` to its encoder or dedicated lexical field and stores `projected[i].Document` as the original retrieval payload. `IndexMapping` is derived/support-only when the selected text differs from original content. `OriginalIndexText[T]` explicitly chooses unchanged content. The library does not choose a contextual indexing strategy.

Context generators must honor cancellation and treat source/chunk metadata as immutable. On failure, Split cancels siblings, stops new work and waits for all started cooperative callbacks. A host function ignoring context can delay the return; no forced termination is promised.

Executable examples and checks: [source-to-resolution integration](../documents/chunking_integration_test.go), [actual PDF integration](../adapters/pdf/pipeline_test.go), [coordinate properties](ranges_fuzz_test.go), and [callback barriers](concurrency_test.go).

## Split grammar, coverage and admission

Recursive overlap is best-effort and only applies to fixed-size fallback after
separators fail. Separator-group boundaries have no added overlap. Whitespace
trimming may shorten fallback overlap. With size=8, overlap=3, “one two three four
five six” separates at words without shared text; “abcdefghij” has fallback
ranges [0,8), [5,10). Original InputSpan always describes the actual bytes.

Custom separator bytes remain inside a merged fragment but are omitted when a
separator becomes a split boundary; repeated boundary delimiters are omitted too.
For size=2 and separator “|”, “ab||cd” yields “ab”, “cd”. Select separators whose
omission is acceptable; exact coordinates alone do not prove full information
coverage. Default sentence segmentation is punctuation-based, not
abbreviation/decimal-aware NLP. Bring your own segmenter when these grammars are
unsuitable; no model/provider fallback is installed.

### Markdown sections

`Markdown.Split` starts a section at a heading line and then applies the recursive
splitter inside each section. It supports this subset. A line ends with LF, CRLF
or CR.

| Line | Starts a section |
|---|---|
| Up to 3 spaces, 1 to 6 `#`, then a space, a tab or the end of the line: `# A`, `   ## A`, `#` | Yes |
| 4 or more spaces or a tab before `#`: `    # A` | No |
| No space after `#`, or more than 6 `#`: `#tag`, `#5`, `####### A` | No |
| `#` after other text, a quote mark or a list mark: `> # A`, `- # A`, `\# A` | No |
| Any line inside a fenced code block | No |
| Any line after a fence that is never closed | No, up to the end of the document |

A fence opens with up to 3 spaces and at least 3 backticks or tildes. Text after
opening backticks must not contain a backtick. The fence closes with up to 3
spaces and at least as many of the same characters, followed only by spaces or tabs.

Setext headings (`===`), HTML, front matter and code inside lists or quotes are not
parsed. A `# A` line at the start of a line inside them counts as a heading. If a code
block opens on the list mark line (`- ` and three backticks), its closing line opens a
new block here and hides later headings. Start such a block on its own line. Sections
cover the whole input. A section or code block longer than the chunk size is still
split by size.

SentenceSegmenter ranges must be ordered, nonoverlapping, nonempty and on UTF-8
boundaries. Prefix/tail/inter-range omissions may contain whitespace only.
Substantive dropped bytes are ErrProtocol before embedding. Semantic groups retain
original bytes within their first/last boundaries; they do not invent source text.

ValidateChunk checks standalone UTF-8 Content/Context, identity, index/Total and
mapping/support shape. Total0 means unknown. Zero InputSpan means absent; absolute
source bytes require the original input to verify. Contextual validates the whole
base batch before any generator: ordered indices 0..N-1, matching SourceID, Total0
or Total=N, standalone shape, and exact supplied nonzero InputSpan content. Invalid
batches are ErrProtocol, never rescued by sorting. Generated context must be valid
UTF-8. Failure returns no chunks and cancels/joins cooperative started siblings.

## Projection identity and ownership

ProjectDocuments is all-or-nothing for identity, metadata, index-text or document
errors. Callback work already performed is not undone; projection writes no index.
Default identity rejects conflicting descriptor/chunk source IDs. Chunk ID is the
document ID; missing ID uses sourceID_index. Descriptor URI supplies URI#chunk=index
MergeKey; StorageID is shared source storage identity, not a unique chunk primary
key. Host must version source IDs/URIs across revisions/rechunking or supply an
explicit IdentityPolicy. A custom policy may deliberately override the default.

Source/chunk Meta and projected Meta are borrowed host values unless a callback
explicitly clones them. Contextual callbacks concurrently read immutable metadata;
no JSON clone is silently added to BYOT. SourceMapping owns its internal supports;
original quote Content stays separate from synthetic Context/IndexText.

## Changing boundaries or index text

Old offsets, chunk IDs and vectors are not valid for new boundaries. A change of
the splitter, its version, sizes, separators or the `IndexText` policy needs a full
rebuild from the retained originals:

1. Choose a new `lifecycle.Identity.Transformation`. The section grammar above is
   such a change for every index built with an earlier `Markdown.Split`.
2. Split and index into a separate copy with `Executor.Prepare` and `Stage`. Readers
   keep the published pair of index and sources.
3. Compare the copy with the plan and the originals: number of chunks, every start
   and end, the original bytes at that range, and every reference including its
   transformation.
4. Call `Executor.Publish` only after a full match, then capture a new publication.
   A reader that captured the old publication keeps the old pair.

If anything differs, do not publish. Readers stay on the old pair. Fix the cause and
rebuild. Never move old offsets to the new copy.
[A test](../examples/conformance/context_comparison/rebuild_unix_test.go) shows this order.

A heading path in `IndexText`, a window of neighboring chunks and a retained parent
are host choices. [The context comparison](../examples/conformance/context_comparison/README.md)
measures all three and does not recommend any of them as a default.

[Current retained-source integration guide](../source/README.md) links runnable
source→layout→chunk→index→authorized Resolve profiles and their exact boundaries.
