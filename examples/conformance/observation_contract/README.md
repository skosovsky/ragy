# External observation contract

This package in the `github.com/skosovsky/ragy/examples/conformance` module uses actual in-memory BM25,
public cache, and typed retrieval pipeline with host-owned metadata. Run with
`GOWORK=off go test -race -count=1 ./observation_contract` from `examples/conformance`.

The tests exercise disabled observation, failing diagnostic exporters, cache hits,
fallback and rescue branches, partial evidence, unsupported execution, canceled
admission and concurrent session use. Exporter errors leave actual retrieval
results and dispatch counts unchanged. Accepted start/completion pairs remain
bounded and model usage remains unavailable for model-free BM25. JSON serialization
of collected events must omit query, content, metadata, identifiers, cache identity
and raw exporter/provider errors.

These diagnostic events contain no arbitrary host strings. Required immutable
evidence recording is a separate contract; diagnostic callback failures do not
establish that a required evidence sink persisted a record or that remote billing
was canceled.

The current [session contract](../../../observation/README.md) distinguishes
Events (attempted callbacks, including failures), Dropped (rejected operation
pairs) and Failures (error/panic callback attempts). Completion count units belong
to the instrumented stage; knownzero is separate from unknown. Cooperative custom
Is/As/Unwrap methods are outside a sandbox guarantee even though no Error() text
is read. The tests establish these selected mechanical/profile boundaries, not
host exporter termination, downstream persistence, remote billing or global order.

`TestHostAttemptAccounting` records each search under a host-generated attempt
ID for evaluation. The ledger is independent of OTel sampling, session capacity
and exporter success. The test compares the ledger with backend calls while a
synchronous in-memory exporter fails after recording. It exercises no external
collector or evaly service. For embeddings, read the single numeric input count
from `gen_ai.usage.input_tokens` and check the library saturation flag.
