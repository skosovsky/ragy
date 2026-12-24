# Jina adapters

Three packages: `dense` and `tensor` encode texts, [`rerank`](#reranking) reorders documents that are already found.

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

## Reranking

```go
client, err := rerank.New[Meta](rerank.Config{APIKey: key, Model: "jina-reranker-v3.5", TopN: 5})
// ...
out, err := client.RerankWithUsage(ctx, read, question, found)
```

`found` comes from a protected search with the same `read`. The adapter sends `POST /v1/rerank` once with
the question and the texts of all these documents. [example_test.go](rerank/example_test.go) runs against a local
server. [rerankers](../../examples/rerankers/README.md) replaces one reranker by another without a new index.

| Field of `rerank.Config` | Meaning |
|---|---|
| `APIKey` | Required. The adapter reads no environment variable |
| `Model` | Required, only `jina-reranker-v3.5`. There is no default and no replacement. Other Jina rerankers give `ragy.ErrUnsupported` |
| `BaseURL` | `https://api.jina.ai/v1` when empty |
| `HTTPClient` | Optional. An `*http.Client` is copied, and the copy follows no redirect |
| `TopN` | Keeps the best documents. Zero keeps all |
| `Limits` | `MaxInputs` counts documents, 128 by default. `MaxInputBytes` counts the question and the documents together. The rest limits the request, the answer and the time |

**One list, one call.** The model reads the question and all documents together, so a score depends on the
other documents. The adapter refuses a list over `MaxInputs` and never divides it. Do not divide it
yourself and join the parts by score: take fewer candidates.

**Long texts.** Jina states 131,072 tokens for the question and all documents together, "with auto-truncation",
and at most 8192 tokens for one document. The adapter always asks for these 8192, because the API schema and the page
name different defaults. So a long list may be scored without a part of its text, and the
answer does not say so. The request has no switch against it. The API also lists the error
`INPUT_TOKEN_LIMIT_EXCEEDED` with status 400, which the adapter returns as `ragy.ErrInvalidArgument`. Which of the two
happens was not checked with a call. The adapter does not count tokens. Divide long documents before the search and take fewer candidates.

**Scores.**

- Documents are ordered by score from high to low. Equal scores keep the order of the input. A document is found
  by its `index`, so documents with the same text keep their own ID and metadata. `Rank` becomes the
  new place, from 1.
- Zero and negative scores are ordinary. A score is not a probability.
- `ScoreSemantics` is `rerank.jina.jina-reranker-v3.5`. Do not compare these scores with those of another model
  or merge the results of two calls by score. Choose a threshold on your own questions, and
  again after a change of the model.
- The adapter asks for every document, checks the whole answer and then applies `TopN`.

**Usage.** `RerankWithUsage` reports `usage.total_tokens` as `InputTokens`. The number is kept when the
ranking is refused but the answer was read to its end and is JSON. Otherwise usage is unknown, which is not zero:
for example, the answer has no number, is cut off or larger than `MaxResponseBytes`, or the call was cancelled earlier. Billed units are always unknown.

**License.** Jina publishes the weights under CC-BY-NC-4.0 and offers a commercial license separately. The
service has its own terms, and its page limits the free tokens to non-commercial use. Whether you may use it, and whether the texts may be
sent there, is your decision. The adapter does not check it.

### Errors of the reranker

The checks go in this order, and the first failure is returned. The service is called only after step 6.
The error contains neither the text of the service nor its address.

| Step | Failure | Error | Documents returned |
|---|---|---|---|
| 1 | No right to read, cancellation, the deadline of the caller or `Limits.Timeout`. This wins over every other failure | the error of the context or of the access policy | none |
| 2 | Blank question | `ragy.ErrEmptyText` | none |
| 3 | No documents | no error | none |
| 4 | A document that `retrieval.ValidateDocument` refuses, for example without an ID or with a text changed after the search | `ragy.ErrProtocol` | the valid documents |
| 5 | More documents than `Limits.MaxInputs` | `ragy.ErrInvalidArgument` | all |
| 6 | A blank document, text that is not UTF-8, too many bytes | `ragy.ErrInvalidArgument` | all |
| 7 | Your own `HTTPClient` fails with an error that matches `context.DeadlineExceeded` or `context.Canceled`, as after `http.Client.Timeout` | that error of the context | all |
| 7 | Any other failure to send the request, or a redirect whose `Location` is not an address | `ragy.ErrUnavailable` | all |
| 8 | Status 429 and any status from 500 | `ragy.ErrUnavailable` | all |
| 8 | Any other status from 400, for example 401 for a refused key | `ragy.ErrInvalidArgument` | all |
| 8 | A redirect, which is not followed, and any other status outside 2xx, or your own `HTTPClient` gave no answer | `ragy.ErrProtocol` | all |
| 9 | A damaged answer, see below | `ragy.ErrProtocol` | all |

- An answer is damaged, for example, when an index is repeated, missing or foreign, a score is missing, `null` or
  not a number, the number of results differs, another model is named, the token count is negative, or the
  answer is cut off or over the limit. No new score is used. An answer that names no model is accepted.
- Returned documents keep their old order, `Rank` and scores, and `TopN` does not cut them.
- There is one call, no repetition and no other provider. The adapter checks that the binding is valid before the
  call and before the result is returned. It does not check the rights to each document.

## Sources

Checked on 2026-12-24 for the reranker: the OpenAPI document of `https://api.jina.ai`,
[Jina Reranker](https://jina.ai/reranker/) and [the model](https://jina.ai/models/jina-reranker-v3.5/).

Checked on 2026-12-24 for v5: the OpenAPI document of `https://api.jina.ai`, version
2026.12.22.1811, and [Jina embeddings](https://jina.ai/embeddings/). For v3 and ColBERT,
checked on 2026-10-06:

- [Dense API](https://jina.ai/news/jina-embeddings-v3-a-frontier-multilingual-embedding-model/)
- [ColBERT API](https://jina.ai/news/jina-colbert-v2-multilingual-late-interaction-retriever-for-embedding-and-reranking/)

Local fixtures run without provider access. For optional billable diagnostics,
preview `JINA_DENSE_MODEL=jina-embeddings-v5-text-small make live-list LIVE_PROBE=jina-dense`
or `make live-list LIVE_PROBE=jina-tensor` or `make live-list LIVE_PROBE=jina-rerank` from the repository root. Follow the [diagnostic procedure](../../docs/LIVE.md)
only with explicit approval, a separate test project and an enforced budget.
Each probe requires `RAGY_LIVE_PROVIDERS=1` and `JINA_API_KEY`. The dense one also requires
`JINA_DENSE_MODEL` with one of the three models. Without this
profile the approved Make invocation reports `NOT_RUN missing-profile` and exits
with a nonzero status. Running the Go probe directly without its settings fails.

See [identity, units, JSON normalization, accounting and ownership](../../embedding/README.md).
Valid observed usage survives rejected vector/result materialization; error
results carry no successful embeddings. Inspect errors before using payloads.
Credentials are admitted before dispatch; clients are concurrent when host Doers are.
