# Library and host responsibilities

Ragy is a capability-specific retrieval library. Business types remain host-defined; adapters translate wire/storage representations into those types. A declared capability is an executable integration contract, not a Go sandbox or distributed IAM service.

| Ragy | Host or adjacent library |
|---|---|
| Typed retrieval, filter IR, scoring, explicit fusion, bounded recipes | Agent goal/loop, tool execution, workflow scheduling, product UI |
| Exact/derived source mappings, chunking and layout normalization | Original blob storage, revision retention, access policy, crop/render UI |
| Graph extraction, resolution/materialization protocols, supports | Ontology/alias truth, prompts/models and semantic grading |
| Generations, publications, pins, finite cleanup/reconcile steps | Poll/backoff scheduling, business retention and distributed authority |
| Reservations, observed usage and deadlines | Global quota, prices/billing, metrics collection and evaluation policy |
| HTTP/wire/storage ports | Native driver deployment, credentials, service/schema migration and retry policy |

Use [integration](integration.md) for composition, [ownership](ownership.md) for BYOT captures and callbacks, [errors and recovery](errors-and-recovery.md) for delivery precedence, and [capabilities](capabilities.md) for the distinction between implemented contracts and verified profiles.

`filter.RawAttributes` and private provider/storage JSON maps are allowed at the wire boundary. Public business payload remains `TMeta`; build filters through a finalized typed schema. Copy/clone policies are explicit, not a reflection-based universal deep copy.

An exact source mapping identifies one retained revision/representation. It is not an authentication proof. Resolve the original admitted source; there is no fallback to a newer revision when the captured source is absent. Derived artifact dependencies and selected citations serve different purposes. Metadata pins and crash-safe local journals do not preserve external payload or certify hardware power-loss durability.

## Module map and data flow

Run `make modules` for the build inventory. The root Go module contains the retrieval contracts and implementations. Each directory below with a go.mod is independently consumable.

| Modules | Role |
|---|---|
| adapters/pdf | Extract mapped layout from PDF in a bounded process |
| adapters/openai, adapters/cohere, adapters/gemini, adapters/jina, adapters/tei, adapters/voyage | Translate provider requests, responses and usage |
| adapters/elasticsearch, adapters/neo4j, adapters/pgvector, adapters/qdrant | Bind retrieval contracts to host storage clients |
| adapters/observability/otel | Export observations |
| integration/contexty, examples/context-bridge | Render evidence and verify a host snapshot |
| examples/conformance, examples/planner, examples/resilience, examples/local-models, examples/rerankers | Exercise composition, evaluation, failure and model selection |
| tooling | Test release, schema and external consumer contracts |

1. **Write.** The host retains original bytes and a revision. [source](../source/) maps spans through layout and [chunking](../chunking/). The host stages a generation and publishes it through [lifecycle](../lifecycle/).
2. **Read.** A host supplies scope and a query. [retrieval](../retrieval/) composes selected lexical, dense, tensor or graph capabilities. The host sets budgets and chooses fusion or fallback. Access checks still apply to cached results.
3. **Deliver.** The host renders selected evidence and checks which intervals actually reached the final request. [documents](../documents/) resolves references against retained revisions and checks access again. See [the delivery example](../examples/delivery/) for quote verification.
