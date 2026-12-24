# Change the reranker, keep the index

One BM25 index holds four notes. You name the reranker that reorders the candidates: Jina, Cohere or
your own Text Embeddings Inference server. A reranker reads the question and the texts, so another one
needs no new index and no new vectors.

```sh
cd examples/rerankers
GOWORK=off go run . -reranker tei -address http://localhost:8081 -minimum 0
```

| `-reranker` | Adapter | Key | `-address` |
|---|---|---|---|
| `jina-reranker-v3.5` | [Jina](../../adapters/jina/README.md#reranking) | `JINA_API_KEY` | optional, ends with `/v1` |
| `rerank-v5.0-fast`, `rerank-v5.0-pro` | [Cohere](../../adapters/cohere/README.md#choose-a-model) | `COHERE_API_KEY` | optional, without `/v2` |
| `tei` | [TEI](../../adapters/tei/README.md) | `TEI_API_KEY`, optional | required, without `/rerank` |

With Jina or Cohere and without `-address` the program calls the paid service and sends it the question and
the texts of the candidates. The [local-models example](../local-models/README.md) shows how to start TEI.

## Steps of a change

1. Collect questions with known good answers from your own corpus.
2. Run the same candidates through the old and the new reranker and compare the order.
3. Choose the threshold for the new model again. `-minimum` has no default, because 0.5 of one model says
   nothing about 0.5 of another. TEI is asked for raw scores here, so its threshold may be negative.
4. Read the terms of the service and the license of the weights, and decide what texts may leave your
   system. The library checks neither.
5. Change the name and the threshold together. To return, change both back. The index stays as it was.

## What stays the same

- The search returns only the notes that the reader may see, and only they are sent. The note of the finance
  team never leaves the program.
- Every reranker returns each document with its own ID, metadata, earlier score and the new `Rank`.
- If the chosen service fails, for example with status 429, the program prints an error and no notes. It does not
  try another provider: two models have no common scale, and the texts would go to a service that you did not choose.

## Check without a service

`GOWORK=off go test ./...` runs one set of checks for all four names against local HTTP fixtures: order, equal
scores, zero and negative scores, an incomplete answer, status 429, rights and cancellation. The
scores there are invented. No live service was called, so quality, price and speed are not measured.
