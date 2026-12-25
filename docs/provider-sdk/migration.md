# Migration to official provider SDKs

For the changes from v0.11.1 to v0.12.0 start with the [v0.12.0 notice](../releases/v0.12.0/NOTICE.md).
The SDK clients below came with v0.11.0, only `rerank.NewSDK` is new in v0.12.0.

The move to SDK clients breaks adapter constructors. It does not change core, BYOT ports
and execution/delivery APIs. Do not reuse a vector space identity for a different revision,
preprocessing or dimension. The SDK model string is not compatibility evidence.

Before: `dense.New(dense.Config{APIKey:key, BaseURL:url, HTTPClient:httpClient,
Space:space})`. After (OpenAI embeddings; the same SDK binds structured):

```go
httpClient := &http.Client{
    CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
}
sdk := openai.NewClient(option.WithAPIKey(key), option.WithHTTPClient(httpClient),
    option.WithMaxRetries(0), option.WithBaseURL("https://api.openai.com/v1/"))
encoder, err := dense.New(dense.Config{SDK:&sdk, Space:space, Limits:limits})
```

Structured: replace credentials/URL/HTTPClient with `SDK:&sdk`; retain Model,
Instructions, SchemaName, Schema, CountTokens, Validate, byte/duration limits.
CountTokens receives the SDK parameter MarshalJSON envelope, including schema and
messages; qualify tokenizer/model framing again rather than assuming byte identity
with the old serializer. Refusal/incomplete remain separate errors. Content JSON
still uses UseNumber and host validation; envelope source fidelity is SDK-limited.

Gemini (explicit Gemini API backend; constructor rejects Vertex):

```go
attempts := int32(1)
sdk, err := genai.NewClient(ctx, &genai.ClientConfig{APIKey:key,
    Backend:genai.BackendGeminiAPI, HTTPClient:httpClient,
    HTTPOptions:genai.HTTPOptions{BaseURL:"https://generativelanguage.googleapis.com/",
        APIVersion:"v1beta", RetryOptions:&genai.HTTPRetryOptions{Attempts:&attempts}}})
encoder, err := dense.New(dense.Config{SDK:sdk, Space:space, Limits:limits})
```

Use the same Config for multimodal with model `gemini-embedding-2`. URL now excludes
`/v1beta`: SDK adds APIVersion. Gemini `DefaultBaseURL` now equals the SDK origin. Inline bytes/MIME/order are preserved. Allow /v1 by default or select /v1beta explicitly as above.
Inspect Usage even on errors. Positive PromptTokenCount survives late rejection.
Missing and zero counts are unknown. A negative count fails protocol validation.

For Cohere, replace the prebuilt client with `rerank.NewSDK`. Pass your HTTP client
and the same public options for authentication, headers and endpoint. This constructor
sets the transport and attempt limit last. On 408, 429 and 5xx the transport closes the
body and returns a core.APIError with status and headers immediately. It skips the
SDK retry delay and does not decode the error body. Other responses use SDK decoding.
Omit WithHTTPHeader when there are no headers. Passing a nil header map is invalid.
Timeout covers decoding, response close and delivery. A late timeout suppresses
the ranking and retains billing already decoded. A failed HTTP call without a
response returns ErrUnavailable and preserves the private transport cause.

```go
sdk, err := rerank.NewSDK(httpClient, cohereclient.WithToken(key),
    cohereclient.WithBaseURL("https://api.cohere.com"))
if err != nil { return err }
ranker, err := rerank.New[Meta](rerank.Config{SDK:sdk, Model:model, Limits:limits})
```

URL excludes `/v2`: V2.Rerank adds it. `rerank.DefaultBaseURL` now equals the SDK origin. All-document top_n is explicit; host selects
final top-N. Partial responses reject and preserve observable billing. Scores are
model-native, not probabilities. Reject documents above a host-defined limit before dispatch: the service may truncate them, and the adapter does not report it. Search units or input tokens ≥ 2^53 yield ErrProtocol and leave that counter unknown; a valid other counter is kept.

Host owns credentials, SDK/HTTP client, endpoints, transport and lifecycle. Do not
mutate borrowed clients while calls run. Adapter overrides SDK retries per call
but cannot disable a retrying transport or undo server effects after cancellation.
Error().text is safe; SDK error causes exposed by errors.As can contain private
payloads and must not enter public logs. Local examples never use paid calls:
`go test ./dense`, the structured integration fixtures, and
`GOWORK=off go run ./retry_embedder` in examples/resilience.

See [contract](contract.md), [operation matrix](matrix.md), and
[limitations + upgrade procedure](limitations.md). Byte caps now cover public
representations; retained network byte/peak allocation guarantees changed.

Runnable offline examples for every migrated operation are Go Example tests:
OpenAI dense and structured, Gemini dense and multimodal, Cohere rerank. Run
`GOWORK=off go test -count=1 -run Example ./...` in each adapter module. Real-SDK
HTTP operation fixtures also have `TestIntegrationSDK` names and execute under
`make test-integration`; this is local integration, not live certification.
