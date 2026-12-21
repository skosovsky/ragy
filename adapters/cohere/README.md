# Cohere reranking

Official SDK pin: cohere-go/v2 v2.20.1. Inject `Config.SDK *rerank.SDK` built with `rerank.NewSDK(httpClient, options...)`; host owns token/endpoint/transport. V2.Rerank requests top_n=document count. Complete finite ranking preserves original documents/metadata/resolver/score history and protected delivery. Partial replies reject with error and independently observed billing. Scores are model-native, not probabilities. On HTTP 408, 429 and 5xx the adapter closes the body immediately to prevent a final SDK backoff. Inspect the status and headers via core.APIError. The body is not decoded. Search units must be nonnegative integers below 2^53. Larger values are ambiguous in the SDK float64 field and fail with ErrProtocol. Input tokens remain unknown. See ExampleClient_RerankWithUsage for a per-document host byte limit before dispatch. The service may truncate long documents.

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
