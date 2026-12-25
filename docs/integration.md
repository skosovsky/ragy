# Typed retrieval integration

Start with the complete [local BM25 example](../examples/local-bm25/main.go). `Query[TIntent]` is the no-request-metadata alias of `Request[TIntent, NoRequestMeta]`; use `NewRequestExecutionPipelineBuilder` for independent typed request metadata. Put business intent/metadata in this envelope, not context values. Context carries cancellation, deadlines and transport/tracing state.

Every request selects an explicit Read binding. `UnrestrictedRead()` chooses current unrestricted retrieval, with no managed snapshot or authorization claim. Scoped/pinned bindings require capable targets; unsupported enforcement rejects before payload I/O. A filter is search selection unless the host independently establishes a mandatory authority-bound scope.

## Planning and composition

`EffectiveText()` chooses planned expanded text, then planned text, then raw request text. A prebuilt Plan is reused; a configured planner is not called again. `WithPlanner` runs before the root and `WithPlanBinder` binds the plan into request options/typed state before retrieval. Planned filters are intersected with request filters and mandatory binding constraints, not substituted for them.

| Node | Dispatch rule |
|---|---|
| BackendNode / RequestBackendNode | Admits the binding and invokes the typed retrieval backend. |
| RequestExecutionRetrieverNode | Passes execution metadata to an execution-aware backend; its returned Executed value is authoritative, including zero. |
| FallbackNode | Secondary on successful empty primary; errors and partial results do not trigger it. |
| RescueNode | Secondary on eligible primary error with empty payload; protection/cancellation and explicit partial failures are not rescued. |
| ConditionalNode | Explicit predicate selects a node. Nil node or predicate is invalid configuration. |
| AggregateNode / RequestExecutionAggregateNode | Independent branches, bounded concurrency, explicit merging and optional typed execution reducer. |
| RouteSwitchNode | Host typed route decisions and explicit cases; routing policy belongs to the host. |

`WithExecutionSeed` initializes execution metadata. Plain BackendNode retains incoming metadata because that backend has no execution output. Execution-aware backend output replaces it; the library does not infer presence from zero values. Aggregate branches receive immutable shared input; supply branch-owned mutable values and an explicit reducer when needed. Build validates configured nodes before dispatch.

The pipeline applies post-processors and terminal threshold/TopK to the returned authoritative set. Non-nil empty sets remain empty even when an error contains earlier documents. `PartialFailureError.Result` is a synchronized diagnostic view; do not use it as a second delivery channel. Read Coverage and error are independent: an error-free partial publication can still have incomplete coverage. See [errors and recovery](errors-and-recovery.md).

The executable [planner](../examples/planner/vector_bm25_aggregate/main.go) and [resilience](../examples/resilience/rescue_search/main.go) examples show typed composition. They are separate modules, released with the same version. They are not adapters.

## Scores, identity and fusion

`ScoreAbsent` carries rank-only evidence: zero numeric score and empty semantics do not mean a scored zero. `ScorePresent` requires a finite native score and declared semantics; `ScoreNormalized` requires an explicit transformation into [0,1]. Semantics identify the relevant model/configuration scale. Dense matching validates embedding Space and query/document purpose; cosine/BM25/tensor/provider scores are not interchangeable.

Score merging requires comparable states/scales. Combine dense and lexical rankings through an explicit aggregate and rank fusion rather than comparing native scores. RRF contributes once per identity per ranking. Ordinary fusion failure retains observations as diagnostic input and does not silently select ScoreMerger. `DegradingMerger` explicitly invokes a fallback on ordinary failure and returns the result with the error; it never degrades protection or cancellation. Choose ScoreMerger only for host-attested comparable scales.

| Ordering boundary | Determinism |
|---|---|
| Merge/dedup winner for same MergeKey | Best comparable score/rank; equal evidence keeps first seen payload. |
| Merge/dedup materialization | Sorted MergeKeys, then stable score/rank order. |
| BM25 equal native score | Sorted document IDs before stable score sort. |
| Terminal TopK | Retains input order. |
| Group iteration | Sorted group keys. |

Resolver MergeKey, StorageID and source/document identity serve different purposes. Identity must be stable and valid; empty/ambiguous keys are errors. Builder resolver affects known configurable nodes/processors; arbitrary host nodes must implement their own compatible identity contract. Dedup losing payloads with different content/metadata do not add their evidence to the winner. Source support is not invented from an ID match.

A threshold names its ScoreState and ScoreSemantics and is an inclusive minimum in that scale. Nil means absent; negative and zero native thresholds are valid. TopK and FetchLimit count documents, not bytes or tokens. Both zero is invalid; explicit positive FetchLimit must be at least positive TopK. A larger fetch universe can change recall and post-processing quality. See [limits](limits.md).

## Context artifact handoff

`DefaultArtifactRenderer` receives context, the original Read binding, the returned ResultSet and `ArtifactRenderOptions[TMeta]`. Configure `Resource`, `CloneMeta`, formatting and dedup policies explicitly. Resource measurement includes the complete formatted output and names host unit/profile. Measurement/candidate/byte caps bound packing work and delivered serialization, not arbitrary callback CPU or process memory.

Artifact mapping coordinates address snippet Content, not generated labels. RenderedSpan identifies its placement in the rendered output. Contributors identify actual input positions; FullDocument and DeliveryUncertain describe delivery, not semantic sufficiency. UntrustedDataBoundary is a presentation marker, not a model injection defense or factual judge. Keep exact mappings/supports and use [source authority](../source/README.md) for admitted retained text. [Ownership](ownership.md) describes borrowed metadata and explicit captures.

### Verify required parts before sending

[One search with XML](../examples/delivery/request_test.go) illustrates the
difference between admission, packing and delivery. ReadCoverage records branch
admission. ArtifactPackingComplete can still mean that a constant dedup key kept
only the first of two different texts. Assessment.Sufficient remains a host
decision. The collision is synthetic.

1. Use the same authorized read binding and publication for a single search
   and for `retrieval.CheckDelivery(ctx, read, rs, options)`. Keep the original
   result before merging pages or selecting chunks. If an upstream stage already
   lost the input, do not infer success from the remaining page. The host
   authenticates each retained revision and its bytes. With a pinned
   publication, every input must carry a source location. The checker verifies
   all input references, required locations and snippet supports against
   namespace, source, revision, transformation and access fingerprint in the
   inventory, even for a mapping lost to deduplication. All original
   documents are validated before selection. Overlapping exact byte ranges
   within one source representation must agree. An empty pin admits no inputs. Source references lack a target
   name, so the backend still enforces target routing. Current reads do not
   establish a common cross-target snapshot.
2. Supply `Required map[K][]retrieval.DeliveryPart` with stable comparable keys.
   Each part names an original document position, a nonempty UTF-8 byte range
   within Content and a text Locator in that revision. These two ranges can
   have different starting offsets. The host supplies one part per contiguous
   interval. Never derive the required list from the survivors.
3. Optional Select returns distinct original positions in renderer order.
   For [1, 0], contributor InputIndex 0 means original position 1. The checker
   snapshots requirements first, performs a single render and uses each
   contributor's own precision, including when equal text was merged.
   The host keeps metadata immutable and supplies CloneMeta.
4. Serialize constructs the actual final UTF-8 request, including the untrusted
   data boundary, wrappers and any final cuts. It receives a fresh render ID
   and ordered snippet contents. Encode the ID and snippet ordinals. The host
   must explicitly preserve needed labels from its formatting policy.
   A separate Decode reads this exact buffer. Return ordered DeliveryElements
   whose spans address the decoded projection, never escaped XML offsets.
   [The XML codec](../examples/delivery/xml.go) checks its own wire form,
   decodes each element and accounts for the prefix. Omit deleted elements.
   For arbitrary rewrites or uncertain truncation discard coordinates and set
   Uncertain. A truthful codec is essential. The render ID detects accidental
   cross-render reuse and provides no authentication.
5. The Resource counter measures the complete wire body once more, separately
   from renderer packing. Only send the immutable report.Body unchanged after
   checking the same binding again, as in [send](../examples/delivery/request.go).
   Treat the body, keys and report as private. Any error discards the report.
   This proves local projection only. Provider receipt and factual sufficiency
   require separate evidence.

| Part evidence | State |
|---|---|
| Filtered out, missing contribution or deleted element | DeliveryMissing |
| No exact source mapping, supports alone, string-only Snippet, uncertain contribution or rewrite | DeliveryUnknown |
| Exact authorized interval, complete contribution, matching rendered and decoded bytes | DeliveryConfirmed |
| Invalid selection, revision conflict, inconsistent span, reordered elements or foreign render | Error |

A group is confirmed only when every part is confirmed. Missing takes priority
over unknown. The application decides whether to clarify, refuse or send.

### Verify a verbatim quote

A fragment number in an answer or a `Supports` entry names a possible source.
It does not prove that the quoted words were sent or that they exist in the
source. The host parses its own citation syntax into one `documents.Quote` per
reference and decides whether the answer can be released. Verifying an
excerpt never makes the surrounding claim true.

| Field | Meaning |
|---|---|
| `Fragment` | Snippet ordinal that the request serialized, the same value as `DeliveryElement.SnippetIndex` |
| `Span` | Nonempty half-open UTF-8 byte range inside the decoded content of that fragment |
| `Text` | The quoted bytes, valid UTF-8, exactly `Span.End-Span.Start` long |

1. Keep `report.Delivered` from the `retrieval.CheckDelivery` call that
   produced the body you sent. It lists only decoded elements whose bytes equal
   their snippet content, each with the snippet's `source.MappedText`. An
   uncertain projection lists no elements. Labels, separators and escaped wire
   offsets belong to no element, and nothing searches the whole message.
2. Call `hydrator.VerifyQuotes(ctx, documents.QuoteRequest{Read, Filters,
   Delivered, Quotes})` with the binding, publication and filters of that
   request. Malformed ranges and invalid UTF-8 text are rejected with
   `ErrInvalidArgument` before any catalog or loader call. One call accepts at
   most 1024 quotes. An empty list returns an empty report, which confirms
   nothing.
3. Each quote must match its fragment at rune boundaries byte for byte.
   `MappedText.Slice` must then yield exactly one exact `OriginalContent`
   text fragment of one revision. Derived text, OCR, geometry, table cells and
   support-only locators never form a verbatim quote. Cite an OCR source image
   separately through its image locator. PDF binary is never read as text.
4. All candidate locators are re-authorized in a single
   `Hydrator.ResolveText` batch over the Lookup path, so each source is read
   once. A quote is verified only if the resolved locator, including its
   revision, and the original bytes are identical. A denial, deletion,
   revocation, cancellation or expiry, even during the last callback, returns
   an error and no results. One denied location prevents loading the whole
   batch. A retained original that no longer holds the quoted range at rune
   boundaries returns `ErrProtocol` and no results. If an access check
   also fails during that call, the error keeps the access cause for
   `errors.Is`, even when a later check succeeds.

Unverified quotes are reported in request order with `Verified` false. A
context prepared without exact mapping cannot be verified: prepare it again
from checked sources or refuse. Coordinates are never carried over to another
revision. [The local example](../examples/delivery/quote.go) checks a parsed
answer without calling a model. It refuses an answer that has no parsed quote,
any unconfirmed one, or any of the characters `«`, `»`, `{` and `}` outside a
parsed citation. Its syntax gives no meaning to other quotation marks, so text
in them is not checked. To export a verified location, pass it as
`evidence.Hit.Locations` with its reference in `Hit.Sources`; [Capture](../evidence/README.md#verified-quotes) admits it
through `SourceAdmission`.

For one authorized artifact use [ragycontext.Build and CheckCompiled](../integration/contexty/README.md).
The host owns history, cancellation, token measurement and the final transport.
For canonical records see [the two compositions](context-bridge.md).

The [contexty bridge](../examples/context-bridge/sidecar.go) verifies its own
durable extension and decoded public message with one contributor per snippet.
Both paths compare exact decoded bytes at code point boundaries. The bridge
validates the message text once and then checks each span against it. It
shifts spans for wrappers and invalidates them on rewriting or truncation.
Its scope, epoch and input checks belong to its distinct wire contract.
No additional search is required. Stored snapshots stay readable except those
listed in the [migration](context-bridge-migration.md).

### Execution envelope delivery

Retain the `RetrievalResult` returned by an execution pipeline until the final
host publication boundary, including any domain mapping and late authority gates.
A successful rescue returns `nil` error; its recovered primary errors remain
private, execution-local diagnostics. They neither trigger retries nor enter
serialized output or observation telemetry automatically.

```go
result, err := pipeline.Execute(ctx, request)
// Map domain payloads while retaining result, rather than reconstructing its envelope.
result, err = retrieval.DeliverExecutionRead(ctx, request.Read, result, err, resolver)
if err != nil {
    // Clear any already mapped domain documents and side outputs before publication.
    return emptyDomainResult, err
}
return mapDomainResult(result), nil
```

The final gate executes even after a successful pipeline. Protection, freshness,
cancellation or deadline rejection clears the envelope, including `Executed`,
`Diagnostics` and `BranchTrace`, and preserves recovered identities through
`errors.Is`/`errors.As` in the returned error. SDK partial/fusion diagnostic views
are suppressed without mutating caller errors. Arbitrary caller-owned error types
must protect their own payloads; BYOT does not provide universal error redaction.
Use the returned envelope for subsequent delivery calls. Its rejected diagnostics
have already moved into the error and are not re-added. `DeliverRead` remains the
ResultSet-only boundary and cannot restore a discarded execution envelope.

This change requires a breaking v0 minor release: `RetrievalResult` now contains
private diagnostics, so external positional literals must migrate to keyed
literals. No `ResultSet` interface change is required. Copying the envelope by
value retains diagnostics; constructing a new envelope from public fields loses
them. Replacing only `result.ResultSet` during projection preserves diagnostics.
