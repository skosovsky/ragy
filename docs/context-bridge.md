# Retrieval data in contexty

## One authorized artifact

Use the optional module `github.com/skosovsky/ragy/integration/contexty`
(import name `ragycontext`). It needs no memory store. Render the selected
results once with their original read binding. Pass that same binding and
trusted, unchanged artifact to Build. Specify a unique message ID and a data
role (user or tool). Retrieved content remains untrusted. The renderer's
boundary is presentation, not a policy for the model.

Build checks the rendered coordinates and returns a contexty message and its
public role/text JSON. Prefix and suffix move the decoded UTF-8 ranges. A
rewrite, even to equal text, or actual truncation clears all positions. Measure
the final public JSON with the host tokenizer. Independent positive limits apply
to decoded bytes, runes, serialized bytes and tokens. The host provides a
bounded, cancellation-aware counter and controls memory used inside callbacks.

Keep the checked projection outside history. After contexty compiles, verify
the unique message position, role and text against the retained projection and
compare the actual serialized role/text buffer with the checked bytes. Omission
by the compiler means missing. Reject a changed or duplicate message. Check
the same binding immediately before sending the verified buffer. No history,
chat conversion or prompty policy is installed by ragy. See the [delivery
contract](integration.md#verify-required-parts-before-sending) for the separate
question of which required parts survived selection. Matching a whole message
does not establish that the renderer received every required input.

## Canonical memory

[The host example](../examples/context-bridge) additionally resolves records
through memy. It uses only the index reference, never the indexed text as
canonical evidence. Bridge.Run projects a bounded batch, refuses arbitrary
deduplication and packages a private registered extension with an independent
durable JSON limit. Only PublicJSON(role, text) belongs at the model boundary.
Decode verifies the evidence structure and text binding. A persisted message
does not confer read rights.

The host uses WithDerivedWrite for synchronous publication. Do not call the
same memory engine recursively inside its callback. If publication succeeds
but a subsequent read check fails, reconcile the durable effect by message ID
before considering any retry. Forget purges registered stores. The application
owns history and any unregistered copies, including already sent messages.

See the [Build and CheckCompiled example](../integration/contexty/README.md).
The comparison covers a single serialized role/text message. A match in the
system segment is invalid even if the role field still says user. In multi-message
requests verify each expected message and the complete final envelope separately.

### Host responsibilities

| Boundary | Contract |
|---|---|
| Retrieval ID → canonical reference | Explicit host mapper returns exact scope, canonical ID and revision. No equality-based identity inference. Cross-scope or ambiguous mapping fails. |
| Search score | Deterministic rank order with canonical ID tie-break; reciprocal ordinal is a declared search policy, never the native retrieval score. Native state, scale, rank and history remain in evidence. |
| Canonical materialization | Real canonical Recall and host projection provide payload. Index content never supplies accepted knowledge. Projection must preserve ID and source revision associations. |
| Publication | Capture epoch before search; `WithDerivedWrite` validates all selected canonical revisions and authority under exact-scope exclusion with Forget. The synchronous callback must not call that store recursively. |
| Source citation | Exact mappings refer to retained source representation and the decoded final text. Host projection owns source authenticity; bridge verifies locator source/revision against canonical provenance. |
| Formatting | Prefix/suffix wrapping preserves offsets by translation. Arbitrary rewriting keeps supports with unavailable precision. Whole-candidate renderer omission remains distinct from host final-text truncation. |
| Durability | Sidecar is a typed context extension registered by schema identity. Message codec encode/decode, with a fresh registry, retains evidence. Strict decoding rejects duplicate/unknown fields, lost inventory, invalid relational spans, contributor-to-canonical mismatches and source/revision mismatches. A checksum detects accidental wire corruption; it does not authenticate a sender. |
| Privacy | Public tool JSON is a fixed projection of message role and text. No metadata or sidecar is exposed. Durable sidecar is host-private and contains source evidence. Errors retain safe cause classes only. |
| Resource | Bytes/runes apply to final decoded message; JSONBytes limits both the public JSON and the complete durable envelope; tokenizer measures the public role/text envelope. These units are independent. |

The supported publication profile is synchronous managed writes with distinct canonical inputs and no renderer dedup callback. Merged contributor policies are unsupported and rejected explicitly. A durable host sink must be registered with canonical Forget; completed publication does not certify distributed purge, remote IAM revocation atomicity, disk erasure or live providers. Empty retrieval uses a fresh epoch check and no publication callback. Missing source, stale canonical references or an unsupported codec never become empty success. Public role is explicit host policy, restricted to user/tool data for this example.

Typed uncertainty uses a host-selected JSON-capable type and codec identity. JSON ownership is deliberate at this optional durable boundary, not a reflection-based clone policy in core. Canonical extractor identity, losses and uncertainty observations are always preserved independently of the optional typed host uncertainty. A missing typed host extension is represented by a nil pointer. Native rank zero stays zero in inputs; snippet rank records the renderer's positional fallback. Decode requires valid UTF-8 and a nonblank message ID. The typed sidecar must round-trip as the same JSON value, including nested mapping keys. Object key order, whitespace outside strings and the spelling of a fraction or an exponent are immaterial: 3.2e-7 and 0.00000032 are one number. This applies to floating-point fields. Integer fields such as `rank` accept only integer literals, so `2.0` is rejected. A stored integer literal must keep its exact value in the host type; for a floating-point type the shortest decimal that Go writes is accepted too, such as 1152921504606847000 for 2^60. Negative zero keeps its sign: `-0` rewritten as `0` is rejected. If the uncertainty type keeps raw JSON text, such as `json.Number` or `json.RawMessage`, that text is part of the digest, so its spelling and key order must stay unchanged. Host maps retain case-sensitive keys. Contributor indices must increase in source order. Gaps are allowed. A derived fragment rules out full-document delivery. With preserved precision, delivery flags must fit one renderer projection: without callbacks exactly the snippets with derived text are uncertain, a Mapping callback leaves every snippet uncertain and mapped, and a Snippet callback leaves every snippet uncertain and unmapped. The boundary consumes one measurement. With complete packing every other measurement must account for a rendered snippet. Resource rejection consumes an attempt, and reaching the measurement cap can leave candidates unexamined, so a measurement stop requires an input after the last rendered one. Conversely, at the measurement cap a complete status requires that the last rendered snippet comes from the last input, and a resource-limited one requires a rejected attempt, because any remaining input would be a measurement stop. The resource profile follows renderer validation: nonblank unit and profile, positive limits, and an output byte cap no smaller than the boundary plus each separator and snippet. With preserved precision the boundary precedes the first snippet, followed by a blank line, and every pair of snippets is separated by a blank line. Snippet text is nonblank, and its supports list every mapping locator once. Inputs with a native rank follow the adapter score 1/rank, then canonical ID; rank zero is replaced by the unsaved batch position. Decode accepts the input order only if distinct positions from one to the input count can produce it. Where distinct ranks round to one score, the integer rank order written by v0.11.1 is accepted too. Extractor and source identities follow memy admission rules, and recall progress reports no candidate truncation. The input count stays within the memy candidate limit. A truncated text has unavailable precision and at least one rune. Coverage follows memy search admission: from 1 to 64 distinct backend identifiers with a known status and at least one available, and an available `retrieval` backend when inputs exist. JSON numbers are limited to 1024 bytes, and a nonzero literal that rounds to zero is rejected. These limits also apply when a host reads a stored message through `Registry` and the contexty codec. Coverage status values and minimums, partial status, omissions, diagnostics, provenance labels, losses, score states and scales, and typed uncertainty are host statements: Decode checks their form, not their truth. Projection metadata uses the renderer's explicit CloneMeta callback.

Wire schema: [context bridge sidecar](../examples/context-bridge/sidecar.schema.json). Structural JSON Schema and executable validation jointly define the contract: UTF-8 span boundaries, exact text identity, source mapping validation, score semantics and ordinal associations are relational checks.

See the module README and [migration](context-bridge-migration.md) for setup and host responsibilities.

Host callback inputs must remain stable for the duration of Run. Typed uncertainty requires deterministic JSON roundtrips under its declared identity. Snapshot decoding is structural validation, not renewed canonical authorization or sender authentication.

The canonical bridge defaults to content-only snippets. A custom FormatSnippet
is a host decision to expose the resulting text. Review it for private fields.
For Build without memory supply a content-only formatter to the original
renderer if labels, ranks and source identifiers are private. Build preserves
the submitted rendered text, including any headers.

The example computes the application score as 1/rank using the original
positive rank or the one-based input position for an unranked document.
Gaps are preserved. Equal ranks get equal scores. The bridge checks the
outer message structure against its own codec output and rejects overlapping
or reversed ranges and inconsistent contributor delivery flags.
