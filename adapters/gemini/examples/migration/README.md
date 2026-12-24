# From gemini-embedding-001 to gemini-embedding-2

This command builds a second index for the new model, switches to it and goes back. The official SDK
talks to a server inside the process: no key, no network, invented documents.

```sh
cd adapters/gemini && GOWORK=off go run ./examples/migration
```

From your own module, with v0.12.0:

```sh
go run github.com/skosovsky/ragy/adapters/gemini/examples/migration@v0.12.0
```

`make test MODULES=adapters/gemini` runs its tests. The example runs on macOS and Linux.

## What differs

| | gemini-embedding-001 | gemini-embedding-2 |
|---|---|---|
| Purpose | `taskType` | An instruction in the text, `taskType` is not supported |
| Added by the adapter to a document | `RETRIEVAL_DOCUMENT` | `title: none \| text: ` |
| Added by the adapter to a question | `RETRIEVAL_QUERY` | `task: search result \| query: ` |
| Vector shorter than 3072 | Not normalized | Normalized |
| Vectors | One for each text | One for each `Content`. The adapter sends every text in its own one |
| Here | 768, cosine, revision `unobserved` | 768, cosine, revision `unobserved` |

[Google](https://ai.google.dev/gemini-api/docs/embeddings#migration) calls the two spaces
incompatible, so every text is encoded again. Both vectors have 768 numbers, so their size does not
reveal a mix. The index compares the whole `Space` and refuses a question of the other model before
it reads.

Give the adapter the plain text. The host of the example refuses a text or a question that already
begins with such an instruction, because the adapter would add a second one. Cosine divides by the
norm of a vector, so nothing has to be normalized here. With `embedding.Dot` normalize the short
vectors of 001 yourself.

Google does not name a revision of either model. The example writes `unobserved` and does not guess.

## Order

| Step | Call | What it does | After a failure |
|---|---|---|---|
| 1 | `openPair` | Gives the new model its own ledger and index | Nothing has changed |
| 2 | `build` | Encodes every living document. Readers and changes stay on the old pair | Repeat it in the same process. Vectors that have arrived are kept and not requested again |
| 3 | `check` | Asks the control questions: the first document, its title and group, a quote in the final message and in the original, documents that must be hidden | Compare the pairs before you go on. `errBehind` means that a removal or a lost right came after `build`: repeat `build`. A later edit gives no error, but the answers are older |
| 4 | `move` | Stops changes, applies the rest, reads the whole index as every group and compares it with the source, asks the control questions and selects the pair in one assignment | The old pair stays |
| 5 | `rollback` | The same `move` to the previous pair, so later edits, removals and lost rights come first | The new pair stays |

A read keeps its pair and its versions to the end, so after an edit it still gives the earlier text.
After a removal or a lost right an earlier read gives nothing, and the caller opens a new one. While
the active pair has not applied such a change, no read starts.

Keep the old pair until the rollback is no longer needed. Without its later changes it may not be
read.

## Output

```text
built    gemini-embedding-2   answers=0 calls=2 documents=4 questions=0 tokens=33 unknown_calls=0
checked  gemini-embedding-001 answers=5 calls=8 documents=6 questions=5 tokens=65 unknown_calls=0
switched gemini-embedding-2   answers=5 calls=8 documents=6 questions=5 tokens=65 unknown_calls=0
both models gave the same documents, metadata and quotes
returned gemini-embedding-001 answers=5 calls=13 documents=6 questions=10 tokens=78 unknown_calls=0
quality, price and live providers: NOT_RUN
```

`answers` belongs to the step. The other numbers are the totals of the model since the start. A
token here is a word that the local server counts. A call without usage in its answer is counted in
`unknown_calls`, not as zero tokens. A refusal before the request is not a call. The local server
compares words, so the equal answers prove the order of the steps and not the quality of a model.

## For your service

The source and the selection live in memory here, and everything runs in one process. A real host
needs a journal on disk, a restored copy before the switch, limits for quality, cost and time, and a
recovery after a crash. The [space switch example](../../../../examples/space-switch/README.md)
shows them, and [lifecycle](../../../../lifecycle/README.md#changing-the-embedding-space) has the
rules. The limits are small constants: 100 living documents, 2000 bytes for a text, 200 for a name
and 16 MiB for a ledger. Earlier versions are not cleaned up.

1. Compare both models on your own held-out questions. Choose a score threshold again.
2. Estimate the tokens of the whole corpus and set a limit at Google first.
3. Check the text of both models with [one diagnostic](../../../../docs/LIVE.md) each:
   `gemini-dense` with `GEMINI_DENSE_MODEL`. `gemini-multimodal` sends a picture and does not replace it.
