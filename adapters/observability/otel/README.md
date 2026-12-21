# OTel adapter

Existing capability wrappers preserve request/result contracts, capability admission, and exactly-once dispatch. Spans carry fixed sanitized outcome/error classification, result counts, and actually observed encoding usage. Error bodies, query/content, metadata, document IDs, host hashes, model identities, provider URLs, and auth data are never exported. An underlying error is returned unchanged to the caller; it is never passed to `RecordError`.

`NewObserver(tracer)` implements core `observation.Observer`. Enable it with `observation.New(Config{MaxEvents: ..., Observer: ...})` and `observation.WithSession`. No second capability wrapper API is introduced. The bounded core session serializes cooperative callbacks and isolates callback errors/panics; exporter failure never retries an operation. Use a host-configured OTel span processor to bound exporter work; the adapter has no queue, retry service, or metrics. OTel processor callbacks are cooperative and must return promptly.

The observer creates a span only for a real completion, with local elapsed start/end timestamps. No started span map is retained, so shared exporters and sessions restarting ordinal 1 cannot collide or leak unfinished operations. Operation/parent/query/branch ordinals are span attributes; the parent ordinal refers to the core session, while the OTel parent is the span from the supplied context. Unknown query/branch/count/usage has an explicit `.known=false` attribute and no fabricated value. Counters over signed OTel integer capacity saturate and carry `.saturated=true`. No ordinal is a metric label. Canceled denotes local observation only, not confirmed remote cancellation or billing reversal.

### Embedding attributes

This adapter shares the embedding subset of [GenAI v0.1.0](https://github.com/open-telemetry/semantic-conventions-genai/tree/d0e74ba6c48bcc4ded473b1828a8212f06b23753)
with the metry profile `metry.genai.semconv.0.1.0.v1`. No metry dependency is needed.
Both keys from the [1.38.0 subset](https://github.com/open-telemetry/semantic-conventions/blob/v1.38.0/docs/gen-ai/gen-ai-spans.md)
retain their meaning. Encoding spans use `gen_ai.operation.name=embeddings` and
`gen_ai.usage.input_tokens` for a known inclusive request total. Unknown totals
omit the number. A known zero exports integer zero. For session counts above
MaxInt64 the value is clamped and `ragy.usage.input_tokens.saturated` is true.

Move encoding queries from `ragy.usage.input_tokens` to `gen_ai.usage.input_tokens`.
There is one numeric attribute per input count. The library retains its own
`.known` and `.saturated` flags. Other stages still use the library counter.
These are internal diagnostic spans. The host supplies the parent context.
The adapter exports no content, addresses or provider/model guesses and does
not claim the complete GenAI client span schema.

Core [session accounting](../../../observation/README.md) counts callback attempts,
rejected operation pairs and callback failures separately. This observer ignores
start callbacks: two core Events for an ended operation produce one span. Unknown
counters omit numeric attributes; known zero is explicit and signed saturation is
annotated. OTel SDK processor/export queue and downstream error handler health are
host-owned, not acknowledged by a successful Observe return or core Failures.
Custom error classification may invoke host Is/As/Unwrap; the no-Error() payload
policy is not a sandbox for those methods. Same-session callback reentry is forbidden;
context cancellation cannot forcibly terminate SDK/exporter callbacks.
