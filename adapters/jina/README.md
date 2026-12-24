# Jina encoding adapters

`dense.New` requires host-declared `embedding.Space`. `Space.Model` selects the profile:

| Model | Dimensions | Service default | Fields added to the request |
|---|---|---|---|
| `jina-embeddings-v3` | 1–1024 | 1024 | `late_chunking:false` |
| `jina-embeddings-v5-text-small` | 32, 64, 128, 256, 512, 768, 1024 | 1024 | `normalized:true`, `truncate:false` |
| `jina-embeddings-v5-text-nano` | 32, 64, 128, 256, 512, 768 | 768 | `normalized:true`, `truncate:false` |

The dimension is always sent from `Space.Dimension`: the adapter chooses none for you. The
service accepts any dimension up to 1024 for both v5 models. The adapter accepts only those
that the models were trained for. Other models, the multimodal `omni` ones included, are
refused locally, and no model is replaced by another. `tensor.New` supports `jina-colbert-v2`, dimension 64/128,
and dot/normalized-dot MaxSim. Unsupported profiles reject locally. Optional
`Config.Model` must equal `Space.Model`. No automatic normalization occurs.

Dense query/document selects `retrieval.query`/`retrieval.passage`, similarity
selects `text-matching`. Late chunking of v3 is disabled. With
`truncate:false` the service refuses a v5 input beyond the limit of the model (32768 tokens
for small, 8192 for nano) instead of encoding its beginning. The adapter does not count tokens.
Matrices use
`input_type=query`/`document`; similarity rejects. Query/document retain one
host-defined compatible space. Hosts own revision and configuration attestation,
and must use a distinct identity for incompatible task families/preprocessing.

Actual endpoints: `/v1/embeddings`, `/v1/multi-vector`; matrices use
`data[].embeddings`. Observed `usage.total_tokens` becomes known input usage;
absent counters and billed units remain unknown. ColBERT may truncate documents
at 8192 tokens and queries at 32 tokens. Byte limits cannot enforce tokenization
or billing. Strict `RequireRemoteTokenBound` rejects before dispatch. Hosts own
pricing/tokenization.

Finite default limits: 128 inputs, 1 MiB combined input, 2 MiB request, 16 MiB
response, 8192 rows per matrix, 30 seconds. Negative limits reject. One dispatch,
parent cancellation, sanitized errors. Standard clients reject redirects; custom
Doers must honor context and perform no hidden retries/redirects.

## Moving from v3 to v5

No measurement on a real corpus was made here, so v5 is an option and not a recommended
replacement. Vectors of two models are not comparable, also when both have 1024 or 768
components: `dense.Similarity` and the indexes compare the whole `Space` and refuse. Declare a new
`Space`, build a second index from the original texts, compare both on your own questions,
then switch the index together with its client. Before a return bring the old index up to
date. [space_change_test.go](dense/space_change_test.go) runs this with both v5 models against a
local server. [space-switch](../../examples/space-switch/README.md) adds rights, copies,
approval limits and recovery.

A component `null` in an answer is refused in both clients. It is never read as zero.

## Sources

Checked on 2026-12-24 for v5: the OpenAPI document of `https://api.jina.ai`, version
2026.12.22.1811, and [Jina embeddings](https://jina.ai/embeddings/). For v3 and ColBERT,
checked on 2026-10-06:

- [Dense API](https://jina.ai/news/jina-embeddings-v3-a-frontier-multilingual-embedding-model/)
- [ColBERT API](https://jina.ai/news/jina-colbert-v2-multilingual-late-interaction-retriever-for-embedding-and-reranking/)

Local fixtures run without provider access. For optional billable diagnostics,
preview `JINA_DENSE_MODEL=jina-embeddings-v5-text-small make live-list LIVE_PROBE=jina-dense`
or `make live-list LIVE_PROBE=jina-tensor` from the repository root. Follow the [diagnostic procedure](../../docs/LIVE.md)
only with explicit approval, a separate test project and an enforced budget.
Each probe requires `RAGY_LIVE_PROVIDERS=1` and `JINA_API_KEY`. The dense one also requires
`JINA_DENSE_MODEL` with one of the three models. Without this
profile the approved Make invocation reports `NOT_RUN missing-profile` and exits
with a nonzero status. Running the Go probe directly without its settings fails.

See [identity, units, JSON normalization, accounting and ownership](../../embedding/README.md).
Valid observed usage survives rejected vector/result materialization; error
results carry no successful embeddings. Inspect errors before using payloads.
Credentials are admitted before dispatch; clients are concurrent when host Doers are.
