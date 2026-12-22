# Updating the context bridge

Use one ragy release for the root, integration/contexty and the optional
examples/context-bridge module. The v0.11.1 control uses its original example
and does not include the new module. Development uses local replacements.
External consumers install the matched published modules without replacements.
The tested dependency profile is contexty v0.14.0 and memy v0.4.2.

For a single artifact, supply the data role explicitly and use the host's
token counter on the public wire form. For canonical memory keep Bridge.Run,
Registry, Decode and PublicJSON. Declare the expected measured score scale.
Reciprocal rank is the application policy. Absent and measured-zero signals
remain distinct. Incompatible scales fail before creating a search signal.
Reconcile successful effects when access changes during publication.
An empty recall publishes nothing.

The durable extension remains host.retrieval-context/1 with its existing
sidecar.schema.json. Snapshots with a nonblank message ID need no migration. Reject unknown
formats. Revalidate access, revision and epoch before reusing retained data.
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
