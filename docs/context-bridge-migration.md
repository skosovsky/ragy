# Updating the context bridge

All changes of the release are in the [v0.12.0 notice](releases/v0.12.0/NOTICE.md).

Use one ragy release for the root, integration/contexty and the optional
examples/context-bridge module. The v0.11.1 control uses its original example
and does not include the new module. Development uses local replacements.
External consumers install the matched published modules without replacements.
The tested dependency profile is contexty v0.14.2 and memy v0.5.1.
memy v0.5.0 changed its storage format. Move persistent memory with the
[memy notice](https://github.com/skosovsky/memy/blob/v0.5.1/docs/releases/v0.5.0/NOTICE.md) first.
contexty v0.14.0 rejects separately stored CompileManifest and SavedCompileRecord
values from earlier versions, and the v0.11.1 example used v0.13.1. If you keep
such records, move that archive before the upgrade as the
[contexty notice](https://github.com/skosovsky/contexty/blob/v0.14.2/docs/releases/v0.14.0/NOTICE.md) describes.
The bridge itself needs no code change for these two versions. Host code that
calls memy or contexty directly follows the changes in their own notices.

For a single artifact, supply the data role explicitly and use the host's
token counter on the public wire form. For canonical memory keep Bridge.Run,
Registry, Decode and PublicJSON. PublicJSON now accepts only the user and tool
roles and valid UTF-8, and returns ragy.ErrInvalidArgument otherwise. v0.11.1
serialized any role and replaced invalid bytes. Serialize other messages of the
history in host code. Declare the expected measured score scale.
Reciprocal rank is the application policy. Absent and measured-zero signals
remain distinct. Bridge.Run returns memy.ErrUnsupported for a measured score with
another or undeclared scale and for a normalized score. v0.11.1 accepted them.
A message ID that contains only spaces or invalid UTF-8, and a tokenizer name
that contains only spaces, are refused before the search with memy.ErrInvalid.
Invalid UTF-8 from Rewrite and a negative MeasureTokens result now return
ragy.ErrInvalidArgument instead of memy.ErrInvalid: update errors.Is checks.
The default text no longer contains the rank and the ID of a snippet. Set
Options.Render.FormatSnippet to add them.
Reconcile successful effects when access changes during publication.
An empty recall publishes nothing.

The durable extension remains host.retrieval-context/1 with its existing
sidecar.schema.json. Snapshots written by the
bridge with a nonblank message ID need no migration. Decode now accepts only
the structure that the bridge writes, both in the message and in the closed
snapshot inside its extension payload. v0.11.1 also accepted a message with
fields added by the host (Actor, SourceRefs, Origin, LLMCache,
Annotations.Timestamp) or unknown fields. In both places it accepted some null,
empty or omitted fields and field names in another letter case. Store
output.Durable unchanged and keep host fields beside it.

To recover such a stored message, work on a trusted copy:

1. Decode the extension payload into bridge.Sidecar[U] with json.Unmarshal and
   replace the payload with the json.Marshal result. Keep the digest: it still
   detects a changed value.
2. Read the message with contexty.UnmarshalMessageJSON and Registry, clear the
   host fields and encode it again with contexty.MarshalMessageJSON.
3. Check the result with Decode. If any step fails, rebuild the message from
   trusted sources.

Reject unknown formats. Revalidate access, revision and epoch before reusing
retained data.
Never treat a digest as proof of current authorization. Decode now rejects
every relation that contradicts renderer behavior, even with a recomputed
digest. This includes a complete or resource-limited status that leaves an
input after a spent measurement budget. Score states and scales stay host
statements: snapshots written by v0.11.1 with normalized or mixed scales still
decode unchanged, although the current Bridge.Run no longer writes them. A
message ID must contain a nonspace character. v0.11.1 did not check this, so
rebuild a snapshot stored under a blank ID. JSON
numbers are limited to 1024 bytes, and a nonzero literal that rounds to zero is
rejected. Bridge snapshots never contain such numbers unless a custom typed
uncertainty writes them. Rebuild any contradictory snapshot
from trusted sources; there is no second decoder.

## Update the host

Move MessageID, Role, Prefix, Suffix, Rewrite, TruncateRunes and Limits into
`Options.Message` of type `ragycontext.Options`. The exported `bridge.Wrap`
helper is removed: replace calls such as `bridge.Wrap(text, prefix, suffix)`
with `Options.Message.Prefix` and `Options.Message.Suffix`, which keep exact
offsets. Use `ragycontext.Limits` for all four
caps. Set `Options.ExpectedScale` to the measured retrieval scale. Leave it
empty only for unscored batches. Use [Build](../integration/contexty/README.md)
directly if there is no canonical store.

After, configure host types and policies through `Bridge[P,R,A,M,U]`:

```go
mapper.Map = func(ctx context.Context, d retrieval.Document[Meta]) (bridge.Reference, error) {
    return bridge.Reference{Scope: hostScope, RecordID: d.Meta.CanonicalID,
        Revision: d.Meta.CanonicalRevision}, ctx.Err()
}
mapper.Project = projectCanonicalRecord // Uses only authorized canonical payload.
mapper.Options.UncertaintyType = "host.extractor-uncertainty/1"
mapper.Options.Message = messageOptions // ragycontext.Options with host counter
mapper.Options.ExpectedScale = nativeScale
mapper.Publish = managedSink.Publish // Register this sink in canonical Config.Sinks.
output, err := mapper.Run(ctx)
if err != nil { return err }
// Public tool output is output.Public. Persist output.Durable in host-private storage.
restored, err := bridge.Decode[Uncertainty](ctx, output.Durable,
    bridge.Registry[Uncertainty](mapper.Options.UncertaintyType))
if err != nil { return err }
return inspectEvidence(restored.Evidence) // Reauthorize separately before reuse.
```

Supply exact scope and canonical namespace/ID/revision rather than inferring them from an index ID. The source projection must prove retained source authenticity and attach revision-bound mappings. The bridge checks locator source/revision against canonical provenance; it cannot authenticate arbitrary source storage for the host.

Keep `ScoreAbsent`, native zero, negative scores, scale identity and score history intact. Search uses an explicit ordinal ranking policy; its computed candidate score is separate from native SearchSignal evidence. Do not use native scores from different models/configurations as one comparable scale.

Formatting a final prefix/suffix translates decoded-text byte spans. Arbitrary `Rewrite` or actual truncation clears final-text spans and preserves source-only supports with unavailable precision. JSON escaping has its own byte coordinates. Recompute mappings in host code if you need exact quotations after an arbitrary transformation; labels and ID matches are insufficient.

Always use `Registry[U](identity)` and the message extension codec for persistence. Rebuild old saved context lacking evidence from trusted sources, or reject it. Do not guess source revisions or exact spans. Changing the uncertainty schema requires a new host identity; unknown identities fail until the correct codec is registered.

Register all managed context/index sinks with canonical Forget. `Run` captures a fence before search; its synchronous callback executes under `WithDerivedWrite` with all exact lineage. Never recursively call the same canonical store from this callback. An external effect may have committed even if a callback returns an error: reconcile the operation rather than assuming rollback. Physical sink failure leaves Forget pending while canonical reads remain blocked. Bind queued upserts to the same epoch and make lifecycle cleanup idempotent. `CleanupSink.Apply` must tombstone and clean all artifacts in the supplied batch, acknowledging only confirmed completion.

Budget final UTF-8 bytes, runes, durable JSON bytes and final public role/text model tokens separately. Supply a tokenizer identity and callback. Configure host data-role policy explicitly. Keep metadata/evidence in private durable storage and expose only the public projection. Restore bytes only as data: perform fresh canonical eligibility checks before serving saved context; decoding is not a renewed authorization grant.
