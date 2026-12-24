# Contextual embeddings with Voyage AI

Package `contextual` encodes the chunks of one document together with `voyage-context-4`. A row
"Revenue 12" gets a vector that depends on the title, the units and the other rows sent with it, while
its text stays unchanged. Nothing here proves that search becomes better: compare it with ordinary
embeddings on your own labelled questions first.

```go
client, err := contextual.New(contextual.Config{
    APIKey: key,
    Space: embedding.Space{
        Model: "voyage-context-4", ModelRevision: "unobserved", Configuration: "title-and-rows/v1",
        VectorSpace: "voyage-context-4", Dimension: 1024, Metric: embedding.Cosine,
    },
    CountTokens: countTokens, // optional, your tokenizer
})
// One group is one document, as one access scope sees it.
result, err := client.EmbedGroups(ctx, []contextual.Group{{Chunks: []contextual.Chunk{
    {Reference: title, Text: "North 2026, million EUR"},
    {Reference: row, Text: "Revenue 12"},
}}})
question, err := client.EmbedQueries(ctx, []string{"What was the revenue of North?"})
```

The [example](examples/report/README.md) indexes two tables again safely and runs without a key.

The client is not a `dense.Embedder` on purpose. A pipeline that encodes texts one by one cannot
get a contextual model by a change of configuration.

## What belongs to a group

- Chunks of one document in their order. `Namespace`, `Source`, `Revision`, `Transformation` and
  `AccessFingerprint` of the references are equal, `Artifact` differs, `Representation` may differ.
- Voyage recommends chunks without overlap. The adapter does not check it.
- Only chunks that the same reader may see. Every vector carries traces of its neighbours, so a
  hidden neighbour must not be in the group. The adapter compares `AccessFingerprint` and does not
  know your rights: build the group after the access check. If two scopes see different rows, make
  two groups with different `AccessFingerprint`.
- One document of one scope appears once in a request, even with another revision.

The result keeps the order of the groups and chunks with their references. It does not depend on the
order of the answer.

## One edit renews the whole group

`EmbeddedGroup.Fingerprint`, also available before the request as `client.Fingerprint(group)`, covers
the space, the order, the references and all texts of the group. After an edit, a removal or a lost
right of one chunk the other vectors of the group are stale too, although their own texts are the same.

Use the fingerprint as the key of a cache and as a part of the `Transformation` of every indexed
vector. The other part names your operation, as
[lifecycle](../../lifecycle/README.md#first-import) requires. Without it an earlier
text, a removed document or a returned right may be impossible to publish again. The example shows how.

The price: a change of one chunk encodes the whole group again, in every scope that sees the chunk.
A document of 200 chunks in three scopes means up to 600 chunks for one edited row.

## Limits

| Limit | Value | Where |
|---|---|---|
| Groups or questions in a request | 1000 | Voyage, checked before the request |
| Chunks in a request | 16,000 | Voyage, checked before the request |
| Tokens in a request | 32,000 | Voyage, checked before the request only with `CountTokens` |
| Chunks or questions, bytes, time | `Limits`: 128, 1 MiB of text, 2 MiB of request, 16 MiB of answer, 30 seconds by default | Local |

The pages of Voyage differ about tokens. The [guide](https://docs.voyageai.com/docs/contextualized-chunk-embeddings)
names 120,000 for a request in one place and in a footnote 32,000 without automatic division. The
[API reference](https://docs.voyageai.com/reference/contextualized-embeddings-api) names 120,000 for a
request and 32,000 for one group.
The adapter never uses automatic division and takes the smaller number for the whole request.

`CountTokens` receives your texts. Voyage puts an instruction before the input, so leave some room.
Without `CountTokens` only numbers and bytes are checked, and Voyage may refuse the request.

A request over a limit is refused as a whole. The adapter does not divide a group: this would
change its context. Divide documents yourself and give each part its own `Source`, or send
fewer groups at once.

## Requests and errors

`Space.Dimension` is 256, 512, 1024 or 2048. The request always contains the model, the dimension,
`output_dtype: float` and `enable_auto_chunking: false`. `BaseURL` is `https://api.voyageai.com/v1`
by default, and the adapter reads no environment variable. The default Go transport
still reads `HTTPS_PROXY`. `HTTPClient` is optional: an `*http.Client` is copied and follows no
redirect, your own `Doer` must not retry or follow redirects.

| Failure | Error |
|---|---|
| Another model, another positive dimension, an unknown metric | `ragy.ErrUnsupported` |
| A malformed key or address, negative `Limits`, an incomplete `Space`, a dimension of zero or less, an empty group or text, text that is not UTF-8, references that do not fit, a limit | `ragy.ErrInvalidArgument`, nothing is sent |
| `CountTokens` fails | its wrapped error, nothing is sent |
| Cancellation, the deadline of the caller, `Limits.Timeout` or `Timeout` of your `*http.Client` | the error of the context |
| Status 429, any status from 500, no connection, a redirect whose `Location` is not an address | `ragy.ErrUnavailable` |
| Any other status from 400 | `ragy.ErrInvalidArgument` |
| Any other redirect or status outside 2xx, a damaged or too large answer, another model in the answer | `ragy.ErrProtocol` |

- There is one call and no repetition. The errors of the adapter contain neither the key nor a text of
  the request. An error of your `CountTokens` is wrapped: `errors.Is`
  finds it, and its text stays in the message.
- An answer is accepted whole or not at all. A lost, repeated or foreign index of a group or a chunk
  refuses it, as do a `null` and a wrong size. With `embedding.Cosine` a vector of zeros does too,
  and with `embedding.NormalizedDot` a vector whose length is not 1.
- An answer without the name of a model, or with `null`, is accepted. The adapter cannot notice a
  replaced model then. An empty name is refused.
- `Usage.InputTokens` is `total_tokens` of Voyage. It stays known when the answer is complete JSON but
  its vectors are refused or the call was cancelled after it. If the number
  is missing, usage is unknown, not zero.

## Check with the service

`make live-list LIVE_PROBE=voyage-contextual` shows the diagnostic without a request. The paid call is
`make test-live LIVE_PROBE=voyage-contextual LIVE_CONFIRM=approved` with `VOYAGE_API_KEY` and
`RAGY_LIVE_PROVIDERS=1` in the environment. Follow the [procedure](../../docs/LIVE.md) first: it needs an
isolated project, a spending limit and an explicit approval.

The protocol was checked on 2026-12-24 against the documentation above, with local HTTP fixtures. The
service, the quality of search and the price: NOT_RUN.
