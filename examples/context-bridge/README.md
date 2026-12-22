# Optional canonical context bridge

This is a host composition example in a separate Go module. It uses the actual retrieval renderer, canonical lifecycle and context message codec; the retrieval transport is an offline fixture. The core library has no imports from this example.

Run from this directory:

```sh
GOWORK=off go run ./cmd/demo
GOWORK=off go test -race -count=1 ./...
```

The demo commits approved canonical knowledge, supplies deliberately hostile index text, renders only canonical payload, roundtrips a registered evidence extension, publishes through `WithDerivedWrite`, and invokes Forget on the managed context sink. Its code-point counter is a deterministic test measurer; production hosts supply their actual tokenizer on the final role/text JSON.

`Bridge[P,R,A,M,U]` takes typed retrieval, identity mapper, canonical projection, metadata clone, optional uncertainty, read binding, resource limits and a synchronous publish callback. `Run` captures the epoch before retrieval and publishes under exact-scope lineage exclusion against Forget. Unknown/stale canonical references fail explicitly. The API assumes non-nil contexts and cooperative host callbacks with stable inputs during a run. Renderer dedup callbacks are unsupported by this one-input-per-snippet profile and rejected; canonical inputs remain distinct.

`Options.UncertaintyType` selects the host JSON contract; use the same identity with `Registry[U](identity)`. `Decode[U]` verifies sidecar presence, schema, exact-text association, UTF-8 span validity, score evidence and every relation derivable from the snapshot itself: packing counts and status at the measurement limit, boundary placement, resource profile, supports and rank order. A contradiction is rejected even with a recomputed digest. Score state and scale are host statements: Bridge.Run admits only native scores in the expected scale when it writes, while Decode keeps accepting snapshots from v0.11.1 that carry normalized or mixed scales. Durable JSON is host-private. `PublicJSON` emits only role/text; never publish `Published.Durable` as tool output. The example admits only user/tool data roles.

`SnapshotSink[U]` is a managed in-process host sink demonstrating owned serialized snapshots and canonical cleanup. It is not durable database storage. `CleanupSink` adapts a host-owned finite tombstone/cleanup procedure to canonical Forget; return an error until the complete exact inventory is deleted. Tests execute actual managed lexical Stage/Publish/Cleaner operations. Register every managed sink when constructing the canonical engine; external delivery, backups and distributed purge remain host responsibilities.

The durable codec stores source evidence, native scores and uncertainty without private domain metadata. Native score absence remains absent. Search ranking uses reciprocal ordinal; native signals and scales are separate evidence. A final rewrite/truncation leaves source-only support evidence but clears final-text spans and marks delivery uncertain. Prefix/suffix wrapping translates exact final-text spans.

Run both checks from the repository root.

```sh
make test-integration MODULES=tooling
make test-e2e MODULES=tooling
```

Integration builds the candidate from tracked files and tests the bridge
through a local module proxy. E2E tests the checkout with its pinned memy
and contexty releases and separately checks the published v0.11.1 examples
from that release. Both archive profiles run the race tests and demo with
GOWORK=off and without replacements. To select a different published release
after all its tags resolve, set `RAGY_PUBLISHED_VERSION` for the E2E command.

## Using the shared message projection

The checkout pairs ragy and integration/contexty from one tree with contexty
v0.14.0 and memy v0.4.2. See [migration](../../docs/context-bridge-migration.md).
Use Options.Message for the role, message ID, formatting and four limits.
JSONBytes applies to both public and durable forms. Set Options.ExpectedScale
for measured scores. A mismatch returns memy.ErrUnsupported. An oversized
input batch returns memy.ErrBudget. An unknown canonical reference returns
memy.ErrStaleInput and stale source material returns memy.ErrSourceUnavailable.

After compilation call ragycontext.CheckCompiled with the retained message ID,
string(output.Public), the actual payload and final serialized role/text bytes.
Send only a confirmed buffer after a fresh read check. The local receiving
fixture is TestPublicTransportAndSecondTurn. On an error after publication,
reconcile by ID before retrying. After Forget discard retained history and
recheck eligibility. Registered cleanup cannot erase independent copies.
