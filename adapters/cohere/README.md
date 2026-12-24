# Cohere reranking

Official SDK pin: cohere-go/v2 v2.20.1. Inject `Config.SDK *rerank.SDK` built with `rerank.NewSDK(httpClient, options...)`; host owns token/endpoint/transport. V2.Rerank requests top_n=document count. Complete finite ranking preserves original documents/metadata/resolver/score history and protected delivery. Partial replies reject with error and independently observed billing. Scores are model-native, not probabilities. On HTTP 408, 429 and 5xx the adapter closes the body immediately to prevent a final SDK backoff. Inspect the status and headers via core.APIError. The body is not decoded. Any other status from 400 keeps `core.APIError` too, also when its body is cut off. `Usage.BilledUnits` are search units. `Usage.InputTokens` are `billed_units.input_tokens` or, without them, `tokens.input_tokens`, which is not read otherwise; Cohere shows the former in its Rerank 5 example. A missing counter is unknown and a received zero is known. Counters must be nonnegative integers below 2^53. Larger values are ambiguous in the SDK float64 field and fail with ErrProtocol, which keeps the other valid counter. See ExampleClient_RerankWithUsage for a per-document host byte limit before dispatch. The service may truncate long documents.

## Choose a model

`Config.Model` is required and has no default. The adapter never replaces it.

| Model | Description by Cohere |
|---|---|
| `rerank-v5.0-pro` | Highest ranking quality, for complex questions and long or special documents |
| `rerank-v5.0-fast` | Lower latency and higher throughput |

Both use the same request. Nothing was measured here, so compare them on your own questions.
Rerank reads raw text, so a change of the model needs no new index.

- Scores of two models are not comparable. Cohere calls the scores of one Rerank 5 model
  consistent across queries. It describes no common scale for fast and pro. Check a threshold again
  after a change of the model. Do not merge results of two models by score.
- With an error, `Rerank` returns documents by these rules. The documents keep their old order, scores and `Rank`.
  - No documents: no right to read, a cancellation, the deadline of the caller or `Limits.Timeout`, a blank question,
    a zero `Client`.
  - The valid documents: `retrieval.ValidateDocument` refuses a document, for example without an ID. This is checked
    before the limits.
  - All documents: any other error, for example a limit, a blank text, text that is not UTF-8, a status, a damaged answer
    or the `Timeout` of your own `http.Client`.
- Results are ordered by score, and `Rank` becomes the new place, from 1. Equal scores keep the order of the input. A score of 0 is a
  score. A missing or `null` index or score rejects the whole answer.
- The service cuts a document to 4096 tokens by default. The adapter
  does not report the cut or `meta.warnings` of the answer. The context
  is 32768 tokens for a question and one document together. Divide long documents before the call.
- Context Focus is not requested. The adapter sends `model`, `query`, `documents` and `top_n` only.
- The adapter sends every document of the given result set. Take the set from a protected
  retrieval with the same `access.Binding`: the adapter checks that the binding is still
  valid, not the rights of each document.

Local fixtures check the request, the answer and failures for both models. They say nothing
about the service: no live call was made. To preview an optional paid diagnostic of one model,
run this from the repository root and follow the [procedure](../../docs/LIVE.md):

```sh
COHERE_RERANK_MODEL=rerank-v5.0-fast make live-list LIVE_PROBE=cohere-rerank
```

The paid call itself is `make test-live LIVE_PROBE=cohere-rerank LIVE_CONFIRM=approved` with the same
model and the other conditions of the procedure.

Checked on 2026-12-23: [Rerank v2](https://docs.cohere.com/v2/reference/rerank),
[Rerank 5](https://docs.cohere.com/v2/changelog/rerank-v5) and
[models](https://docs.cohere.com/v2/docs/rerank).

## Limits and failures

MaxInputs/MaxInputBytes are local admission. MaxRequestBytes/MaxResponseBytes now
bound public SDK representations, not retained network bytes or peak allocation.
Omit WithHTTPHeader for empty headers. A nil header map is rejected.
Timeout and caller cancellation cover response close and delivery. A late timeout
suppresses ranks and preserves decoded billing. Transport failures without a
response retain the cause and return ErrUnavailable unless the context expired. Byte caps are not token/billing caps;
RequireRemoteTokenBound embedding requests reject before dispatch.

Retries are disabled per SDK operation through public options. Host must disable
redirects/hidden transport retries. Borrowed SDK clients are never closed or
mutated; concurrent use requires a concurrency-safe host client and immutable inputs.
Errors preserve SDK causes behind a sanitized Error string; private SDK diagnostic
payloads must not be publicly logged.

See [migration](../../docs/provider-sdk/migration.md), [contract](../../docs/provider-sdk/contract.md),
[capability matrix](../../docs/provider-sdk/matrix.md), and [accepted limitations / upgrade checks](../../docs/provider-sdk/limitations.md).
Local HTTP fixtures are offline evidence, not paid live certification.
