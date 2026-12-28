# Optional provider diagnostics

Use `make live-list` to preview the exact package, test and model without
credentials or network access. Select one row with `JINA_DENSE_MODEL=jina-embeddings-v5-text-small make live-list LIVE_PROBE=jina-dense`.
Only after explicit approval of the isolated project, spending limit and
retry policy, inject just that row's variables through a secret manager and
run `make test-live LIVE_PROBE=jina-dense LIVE_CONFIRM=approved`. Never
put credentials on the command line or in Git. Set the provider-side limit
first, including any SDK retries. If the limit cannot be enforced, record
NOT_RUN. Each invocation schedules one probe once. Use synthetic inputs.

| LIVE_PROBE | Key | Additional environment |
|---|---|---|
| openai-dense | OPENAI_API_KEY | RAGY_LIVE_PROVIDERS=1 |
| jina-dense | JINA_API_KEY | RAGY_LIVE_PROVIDERS=1 and JINA_DENSE_MODEL set to jina-embeddings-v3, jina-embeddings-v5-text-small or jina-embeddings-v5-text-nano |
| jina-tensor | JINA_API_KEY | RAGY_LIVE_PROVIDERS=1 |
| jina-rerank | JINA_API_KEY | RAGY_LIVE_PROVIDERS=1. It sends one question with two short texts |
| gemini-dense | GEMINI_API_KEY | RAGY_LIVE_GEMINI=1 and GEMINI_DENSE_MODEL set to gemini-embedding-001 or gemini-embedding-2. It sends text: run it once for each model of a [migration](../adapters/gemini/examples/migration/README.md) |
| gemini-multimodal | GEMINI_API_KEY | RAGY_LIVE_GEMINI=1 and RAGY_GEMINI_IMAGE pointing to an absolute path to a small synthetic metadata-free PNG. It does not check text |
| voyage-contextual | VOYAGE_API_KEY | RAGY_LIVE_PROVIDERS=1. It sends one group of two short texts |
| cohere-rerank | COHERE_API_KEY | RAGY_PROVIDER_SMOKE=1 and COHERE_RERANK_MODEL set to rerank-v5.0-fast or rerank-v5.0-pro |

The runner reads environment variables only. Never source a credentials file.
Use an isolated shell outside CI with RELEASE_GATE unset. Missing or invalid
selection, absent settings and missing approval return nonzero with NOT_RUN
and distinct reasons. Failed, skipped or absent test results return nonzero
with FAIL. The runner suppresses raw child output. Record SHA, time, provider,
model, attempt count and usage from the isolated project. Unknown spend stays
unknown. A local reproduction of a defect belongs in the mandatory tests.

For Cohere set COHERE_RERANK_MODEL, for Jina dense JINA_DENSE_MODEL and for Gemini
dense GEMINI_DENSE_MODEL before previewing the individual probe. There is no default model. The
catalogue lists alternatives. An individual preview requires
one supported model. Diagnostic records include UTC time, revision, probe,
model, status, reason and probe attempts. Known input tokens and billed
units are reported independently, including for rejected responses.
The runner never infers monetary cost from units.

## Local coverage for task 0049

Run `make test MODULES="adapters/openai adapters/jina adapters/gemini adapters/cohere adapters/tei adapters/voyage examples/rerankers examples/local-models"`
and `make compare`. The [mapping](provider-sdk/matrix.md) describes the public calls.
All external diagnostics for this comparison are NOT_RUN. No project or spending limit was approved.

| Provider | Local fixtures | Optional probe coverage |
|---|---|---|
| OpenAI | dense, chat with structured schema, compatible with optional key (16) | dense only |
| Jina | v3, v5 small/nano (14), tensor, reranker v3.5 (20) | dense, tensor, rerank separately |
| Gemini | 001 and 2 migration (18), multimodal bytes and order | separate text models and PNG |
| Cohere | rerank v5 fast/pro, invalid ranking and usage (15) | one model per run |
| TEI | rerank raw/sigmoid, local TopN (17), compatible embeddings | no probe |
| Voyage | grouped documents and queries, scope and order (19) | contextual group |
