# Search with two local models

One server embeds the notes and the question, the other reorders the candidates. You give both
addresses explicitly, there is no default and no cloud service behind them.

```sh
cd examples/local-models
GOWORK=off go run . -embeddings http://localhost:8080/v1 -rerank http://localhost:8081
```

What happens:

1. [`compatible`](../../adapters/openai/compatible/README.md) embeds four notes, then the question.
2. The search takes three candidates among the notes that the reader may see. The note of the finance
   team is embedded for the index, but is never sent to the reranker.
3. [`rerank`](../../adapters/tei/README.md) reads the question with every candidate and keeps two.

If either server fails, the program prints no results. Your application may instead show the order
of the first search, but should say so.

## Check without models

`GOWORK=off go test ./...` runs the same program with two local HTTP fixtures. It needs no Docker,
no GPU, no key and no weights. The scores there are invented, so they say nothing about quality.

## Start the servers

You need Docker, a CPU with x86-64 and access to `ghcr.io` and `huggingface.co` for the first start.
Both models are public, need no token and have the MIT license. The weights take about 0.4 GB for
[bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) and 1.1 GB for
[bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base).

```sh
docker run -d --rm --name ragy-embeddings -p 127.0.0.1:8080:80 -v ragy-tei:/data \
  ghcr.io/huggingface/text-embeddings-inference:cpu-1.10 \
  --model-id BAAI/bge-base-en-v1.5 --revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a --auto-truncate false
docker run -d --rm --name ragy-rerank -p 127.0.0.1:8081:80 -v ragy-tei:/data \
  ghcr.io/huggingface/text-embeddings-inference:cpu-1.10 \
  --model-id BAAI/bge-reranker-base --revision 2cfc18c9415c912f9d8155881c133215df768a70 --auto-truncate false
curl http://localhost:8080/info
curl http://localhost:8081/info
```

- The first start downloads the weights. Until the model is loaded, the server may not answer.
- The protocol was checked for TEI v1.10.1. The tag `cpu-1.10` can move to a later patch, so compare
  `version` and `model_sha` in the answers of `/info`. For ARM64 the tag is `cpu-arm64-1.10`, for
  GPUs see the [table of images](https://huggingface.co/docs/text-embeddings-inference/supported_models).
- Both models read at most 512 tokens. `--auto-truncate false` gives an error for a longer text.
- `docker stop ragy-embeddings ragy-rerank` stops the servers. `docker volume rm ragy-tei` deletes the weights.

These commands follow the documentation. They were not run for this release, so live status is NOT_RUN.
Another embedding model needs another `Space` in [main.go](main.go) and new vectors. Another reranker needs no
new vectors, only a new threshold if you use one.
