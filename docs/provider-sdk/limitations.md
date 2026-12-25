# Accepted dependency limitations

Rows identify the versions tested. SDK-L06 records the corrected behavior. No upstream issue/PR link was
found for these exact probes during this task; versioned implementation links
below are evidence, not claims that an issue was filed. No live certification.

| ID | SDK / operation | Reproducing input and observed behavior | Accepted impact / characterization |
|---|---|---|---|
| SDK-L01 | OpenAI v3.111.0, genai v1.85.0, Cohere v2.20.1 / all | Very large JSON whitespace, discarded/unknown fields: public DTO serialization differs from wire; genai request serialization is not public | MaxRequest/ResponseBytes bound public representations, not wire/peak allocation. Existing bounded tests test representation admission. Host owns transport resource policy, no capture parser |
| SDK-L02 | OpenAI v3.111.0 / embeddings & chat | Valid first envelope followed by `{}`; duplicate `choices` | SDK accepts first/trailing envelope, duplicate members normalized. Valid exposed usage survives domain rejection. `TestAdversarialResponses/trailing`, `TestResponseFailuresPreserveKnownUsageWithoutRetry/duplicate-envelope`; no strict provider-envelope promise. Domain content/schema still reject duplicates |
| SDK-L03 | genai v1.85.0 / text & multimodal | `usageMetadata.promptTokenCount:7`, contradictory model, embedding shape | The SDK exposes the positive count (`TestSDKEmbeddingUsageMetadata`). Both routes preserve the positive count (`TestUpstreamGeminiUsage`). Missing and zero remain unknown. Negative counts fail protocol validation. Model and revision remain host attestations. |
| SDK-L04 | Cohere v2.20.1 / rerank | search_units=9007199254740993, same for input_tokens | float64 DTO observes 9007199254740992. Reject negative, fractional, nonfinite and ambiguous values ≥ 2^53 with ErrProtocol. That counter is unknown, a valid other counter is kept (`TestBillingAdmission`, `TestEveryKnownCounterIsKept`). `TestSDKL04BillingPrecision` |
| SDK-L05 | Cohere v2.20.1 / rerank | results:[{}] | Scalar absence and null become index=0/score=0 in the DTO fields. `String()` of a result returns the received JSON, so the adapter reads presence there and rejects with ErrProtocol. A received zero stays valid. `TestSDKL05AbsentScalars`, `TestV5DamagedAnswerGivesNoRanking` |
| SDK-L06 | OpenAI v3.111.0 / structured | Cancel in transport before returning headers | The SDK closes the body. `TestStructuredContextTransport/headers_cancel` requires one close and one request. |
| SDK-L07 | OpenAI v3.111.0 / all | custom/prefix/// and custom%2F base URLs | SDK preserves triple slashes; escaped slash base resolves to root chat path. `TestProviderBaseURLPolicy`; host must use ordinary trailing-slash URL and verify custom routing. `openai/compatible` adds the last slash itself and refuses dot segments: `TestConfig`, `TestPathOfTheHostIsKept` |

Cohere v2.20.1 [retry handling](https://github.com/cohere-ai/cohere-go/blob/v2.20.1/internal/retrier.go)
sleeps even on the last attempt for HTTP 408, 429 and 5xx. The host transport is
wrapped in NewSDK to close those responses and return a typed status without reading
the body or waiting for Retry-After. See TestRetriableResponseDeadline. Recheck
this behavior on upgrade. Hosts remain responsible for context-aware HTTP clients.

Sources (public pinned SDK source):
[OpenAI request execution](https://github.com/openai/openai-go/blob/v3.111.0/internal/requestconfig/requestconfig.go),
[OpenAI response decoder](https://github.com/openai/openai-go/tree/v3.111.0/packages/respjson),
[genai response converter](https://github.com/googleapis/go-genai/blob/v1.85.0/models.go),
[Cohere DTOs](https://github.com/cohere-ai/cohere-go/blob/v2.20.1/v_2.go).

Upgrade procedure: choose a published exact version, inspect public API/release
notes, update go.mod/go.sum, run all characterization and local HTTP fixtures
with race (including retries/cancellation/concurrency), then all Make checks and
GOWORK=off consumer tests. Any changed characterization MUST trigger review of
this entry, contract/matrix/docs and mapping. Replace with corrected-behavior
assertions only after reproducing upstream correction. Never Skip/xfail a probe
or reconstruct precision by marshaling a rounded DTO. Never use private SDK APIs.

SDK-L13 — OpenAI Go v4 is not used. [v4.16.1](https://github.com/openai/openai-go/blob/v4.16.1/docs/MIGRATION_4.0.0.md)
refuses to send a key over HTTP. `WithUnsafeAllowHTTP` permits loopback addresses only and then bypasses the transport
of the host. `adapters/openai/compatible` promises both a key for a server in a private network and the transport of the
host, so all OpenAI packages stay on v3.111.0. On 2026-12-25 v3 was neither deprecated nor retracted. Measured with a local
fixture: v3 sent the key to a private host name through the transport of the host, v4 returned an error before the request.
Recheck when v3 is deprecated or gets a security report, or when v4 accepts such a server.

SDK-L12 — Cohere v2.20.1 rerank. The [error decoder](https://github.com/cohere-ai/cohere-go/blob/v2.20.1/internal/error_decoder.go)
reads the whole body of a status from 400 first. When the body is cut off, it returns the read error and drops the
received status, so `core.APIError` is missing. The transport of `NewSDK` ends such a body early instead of failing, and
the status stays. `TestSDKL12CutOffErrorBody` pins the SDK, `TestStatusIsKeptWhenItsBodyIsCutOff` the adapter.
A cut-off 3xx answer loses its status too, and there the adapter returns ErrProtocol without `core.APIError`.
Recheck on upgrade.

SDK-L11 — OpenAI v3.111.0 / embeddings. The [request code](https://github.com/openai/openai-go/blob/v3.111.0/internal/requestconfig/requestconfig.go)
returns an error only for a status from 400. A 2xx or 3xx with a whole body looks like an answer. Both embedding
profiles accept only 200 and return ErrProtocol for the rest. A redirect whose `Location` is not an address fails inside
`net/http`: ErrUnavailable, usage unknown. `TestRedirectWithoutAnAddress`, `TestOnlyStatus200IsAnAnswer`. Recheck on upgrade.

SDK-L10 — OpenAI v3.111.0 embeddings. The [decoder](https://github.com/openai/openai-go/blob/v3.111.0/internal/apijson/decoder.go)
turns `null`, `"1"` and `true` inside a vector, `"1"` and `1.5` as an index and the same values as a counter into numbers
and marks the field as valid. It turns a number in `model` into text and hides a `usage` that is not an object. A null `usage` is taken as a missing one. Both embedding profiles read these fields again through the public `Raw()` metadata and
refuse the answer with ErrProtocol. `TestNumbersOfTheVectorAreNotGuessed`, `TestCounterIsAReceivedInteger`,
`TestDamagedAnswerGivesNoVectors`. The structured adapter still takes chat counters as the SDK decodes them.
Recheck on upgrade.

SDK-L09 — Cohere v2.20.1 rerank reads the first JSON object of the body only. Text or
a second object after a whole answer is ignored, and a repeated member keeps its last value. The
adapter checks the ranking of that first object, so an accepted ranking is always whole.
`TestSDKL09TrailingAndRepeated`. Same acceptance as SDK-L02 for OpenAI. The cause is one `Decode` in
[caller.go](https://github.com/cohere-ai/cohere-go/blob/v2.20.1/internal/caller.go). Recheck on upgrade.

SDK-L08 — Cohere v2.20.1 rerank typed decode barrier. Input:
`{"results":[{"index":0,"relevance_score":"bad"}],"meta":{"billed_units":{"search_units":7}}}`.
The SDK fails typed decoding and exposes no completed response DTO, so billing is
Unknown; ragy cannot salvage the counter without a forbidden envelope parser.
Characterization: TestSDKL08DecodeBarrier. Source: versioned Cohere DTO link above;
no exact issue/PR found. Recheck this fixture on every SDK upgrade. Valid decoded
billing still survives all subsequent adapter/domain/delivery rejection.
