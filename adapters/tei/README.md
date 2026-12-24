# Reranking on your own server with TEI

Package `rerank` reorders found documents with a reranker model that you run in
[Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference) (TEI). It
implements `retrieval.QueryReranker` for `POST /rerank` of TEI v1.10.1. The embeddings of the same
server have another path and another package: [`adapters/openai/compatible`](../openai/compatible/README.md).

```go
ranker, err := rerank.New[Meta](rerank.Config{
    BaseURL: "http://localhost:8081", // /rerank is added
    TopN:    5,
})
// found comes from a protected search with the same access.Binding.
best, err := ranker.Rerank(ctx, read, question, found)
```

The [example](rerank/example_test.go) runs without a server:
`cd adapters/tei && GOWORK=off go test -run '^Example$' -v ./rerank`. A search with
[two servers](../../examples/local-models/README.md) also shows how to start TEI.

## Configuration

| Field | Meaning |
|---|---|
| `BaseURL` | Required, there is no default. Credentials, a query, a fragment, a path that already ends with `/rerank` and a path with characters that are not percent-encoded, such as a space or Cyrillic letters, are refused. Slashes at the end are dropped, the rest of the path reaches the server unchanged |
| `HTTPClient` | Optional. An `*http.Client` is copied, and the copy follows no redirect. Your own `Doer` must not retry or follow redirects |
| `APIKey` | Optional, for a server started with `--api-key`. Without it the request has no `Authorization` header |
| `RawScores` | Asks for the unchanged output of the model instead of its sigmoid |
| `TopN` | Keeps the best documents. Zero keeps all |
| `Limits` | `MaxInputs` counts documents, 32 by default. `MaxInputBytes` counts the query and the documents together. The rest limits the request, the answer and the time |

The adapter reads no environment variable. The default Go transport of an `*http.Client` still reads
`HTTP_PROXY`, but does not use it for `localhost`.

**The model** is chosen when the server starts, with `--model-id` and `--revision`. The request and
the answer do not name it, so the adapter cannot notice another model behind the same address.
A server with an embedding model answers with an error.

**The size of a batch** is limited by the server too: `--max-client-batch-size`, 32 by default. The
adapter does not divide a request. If you change the option, set `Limits.MaxInputs` to the same number.
The server also refuses a request over `--payload-limit`, 2,000,000 bytes by default. The default
`MaxRequestBytes` is 2 MiB, which is a little more.

## Scores and order

- Documents are ordered by score from high to low. Equal scores keep the order of the input.
  The order of the answer does not matter: a document is found by its `index`, so documents with
  the same text keep their own ID and metadata. `Rank` becomes the new place, from 1.
- By default TEI returns a sigmoid of the model output. With `RawScores` it returns the output
  itself, and negative values and zero are ordinary. Neither is a probability that the document is right.
- `ScoreSemantics` is `rerank.tei.sigmoid` or `rerank.tei.raw`. The two scales are not comparable,
  and neither are the scores of two models. Choose a threshold again after such a change.
  The adapter does not check the range of a score.
- TEI has no `top_n`. The adapter sends every document, checks the whole answer and then cuts it.
- The adapter always sends `truncate:false`, because TEI cuts long inputs by default without a word.
  If the question and one document together are longer than the model allows, the server refuses the whole
  request. Divide long documents before the search.

## Errors

The checks go in this order, and the first failure is returned. The server is called only after step 6.
The error does not contain the text of the server or its address.

| Step | Failure | Error | Documents returned |
|---|---|---|---|
| 1 | No right to read, cancellation, the deadline of the caller or `Limits.Timeout`. This wins over every other failure | the error of the context or of the access policy | none |
| 2 | Blank question | `ragy.ErrEmptyText` | none |
| 3 | No documents | no error | none |
| 4 | A document that `retrieval.ValidateDocument` refuses, for example without an ID, with an invalid score or with a text changed after the search. That function decides | `ragy.ErrProtocol` | the valid documents |
| 5 | More documents than `Limits.MaxInputs` | `ragy.ErrInvalidArgument` | all |
| 6 | A blank document, text that is not UTF-8, too many bytes | `ragy.ErrInvalidArgument` | all |
| 7 | Your own `HTTPClient` fails with an error that matches `context.DeadlineExceeded` or `context.Canceled`, as after `http.Client.Timeout` | that error of the context | all |
| 7 | Any other failure to send the request, for example the server cannot be reached, `TLSHandshakeTimeout` of your transport, a redirect whose `Location` is not an address | `ragy.ErrUnavailable` | all |
| 8 | Status 429 and any status from 500 | `ragy.ErrUnavailable` | all |
| 8 | Any other status from 400 | `ragy.ErrInvalidArgument` | all |
| 8 | A redirect, which is not followed, and any other status outside 2xx, or your own `HTTPClient` gave no answer | `ragy.ErrProtocol` | all |
| 9 | A damaged answer, see below | `ragy.ErrProtocol` | all |

- Any 2xx status with a whole array is an answer. It is damaged, for example, when an index is repeated, missing or
  foreign, a score is missing, `null` or not a number, the number of results differs, there is an object
  instead of an array or text after the array, the answer is cut off or is over the limit. No new score is used.
- Returned documents keep their old order and old scores, and `TopN` does not cut them. Decide yourself
  whether to use them.
- There is one call and no repetition. The adapter checks that the binding is valid before the call and
  before the result is returned. It does not check the rights to each document: take them from a protected search.
- `RerankWithUsage` always reports unknown usage. This is not zero: TEI does not
  describe usage in the schema of this answer.

The protocol was checked on 2026-12-24 against the
[schema and code of v1.10.1](https://github.com/huggingface/text-embeddings-inference/tree/v1.10.1) and the
[quick tour](https://huggingface.co/docs/text-embeddings-inference/quick_tour). The tests use local HTTP
fixtures. No model server was started, so quality, speed and behavior of a real server are not measured.
