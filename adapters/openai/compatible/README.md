# Embeddings of an OpenAI-compatible server

This package embeds texts on a server of your choice that accepts `POST …/embeddings` in the
OpenAI format. For OpenAI itself use [`dense`](../dense/README.md), which knows the OpenAI models.

```go
encoder, err := compatible.New(compatible.Config{
    BaseURL: "http://localhost:8080/v1", // /embeddings is added, /v1 is not
    Space: embedding.Space{
        Model: "BAAI/bge-base-en-v1.5", ModelRevision: "your pinned revision", Configuration: "prefixes-1",
        VectorSpace: "manuals", Dimension: 768, Metric: embedding.Cosine,
    },
})
```

The [example](example_test.go) embeds two documents and one question on a local stand-in server.
Run it with `cd adapters/openai && GOWORK=off go test -run '^Example$' -v ./compatible`.

## Configuration

| Field | Meaning |
|---|---|
| `BaseURL` | Required, there is no default. Credentials, a query, a fragment and a path that already ends with `/embeddings`, with or without slashes after it, are refused. So are the plain segments `.` and `..`, because the SDK would resolve them, and a path with characters that are not percent-encoded, such as a space or Cyrillic letters. Any other path reaches the server unchanged. One slash at its end is optional |
| `HTTPClient` | Optional. The adapter copies it, and the copy follows no redirect. Your transport must not retry |
| `APIKey` | Optional. Without it the request has no `Authorization` header |
| `Space` | Your statement about the model. The dimension is checked in every answer |
| `SendDimensions` | Sends `dimensions`. Set it only if the server and the model accept the field |
| `QueryPrefix`, `DocumentPrefix` | Text put before every input of that purpose. With either of them the purpose `Similarity` is refused, because the right prefix is unknown |
| `Limits` | Count and bytes of the inputs with the prefix, bytes of the request and the answer, time. The two sizes are those of the SDK values: spaces and unknown fields of an answer are not counted (SDK-L01) |

The adapter reads no environment variable, so `OPENAI_API_KEY`, `OPENAI_BASE_URL` and the other
`OPENAI_*` settings have no effect. It makes one call and has no second address to fall back to.
Your `HTTPClient` may still use a proxy: the default Go transport reads `HTTP_PROXY`.

The body holds `input` and `model`, and `dimensions` if you allow it. The number format is not named, so the
server must answer with plain numbers by default, as the OpenAI format says.

The SDK adds a `User-Agent` and `X-Stainless-*` headers with its version, the system, the architecture and the Go version.

## Answers

- Only status 200 is an answer. A redirect is an error, even with a whole body. If its `Location` is broken, the usage is unknown.
- Vectors are put in the order of the inputs by `index`. A repeated, missing or foreign index,
  another width and anything but a finite number reject the whole answer. So does a zero vector with the cosine metric.
  An index and a counter must be plain integers: `7`, not `7.0`.
- If the answer names a model, it must equal `Space.Model`. A null name is an error.
- `Usage.InputTokens` is `prompt_tokens`. Without the field the usage is unknown, not zero.
  So is the usage of an answer with a status from 400, because the SDK does not decode it.
- A whole answer followed by more text is accepted, because the SDK does not report the rest (SDK-L02).
- The answer needs a JSON `Content-Type`, otherwise the SDK does not decode it.
- An error keeps the SDK cause for `errors.As`. Do not log that cause: it can hold the request.

## What you must check yourself

The adapter cannot see the revision of the model or how the server prepares a text. Put both in
`Space`. A change of the server, the model, its revision, a prefix or normalization needs a new
`Configuration` or `ModelRevision` and a new index: see the [space switch](../../../examples/space-switch/README.md).

For Text Embeddings Inference 1.10.1:

- The server ignores the requested model and answers with `--served-model-name`, by default the
  value of `--model-id`. Use that name in `Space.Model`.
- It cuts long inputs without a word. Start it with `--auto-truncate false` to get an error, or count tokens first.
- It normalizes the vectors of this endpoint.
- `--default-prompt` and `--default-prompt-name` add a prompt on the server. Do not combine them with the prefixes.
- A request may hold 32 inputs by default (`--max-client-batch-size`). The adapter does not divide a request, so
  set `Limits.MaxInputs` to the same number.

The format was checked on 2026-12-24 against the
[schema and code of v1.10.1](https://github.com/huggingface/text-embeddings-inference/tree/v1.10.1) and the
[OpenAI guide](https://developers.openai.com/api/docs/guides/embeddings). The tests use local HTTP fixtures.
No model server was started, so quality, speed and behavior of a real server are not measured.
