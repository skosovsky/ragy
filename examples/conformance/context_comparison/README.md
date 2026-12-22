# Context comparison

This command checks three ways to deliver a rule together with its exception. It
uses local BM25 and invented Russian texts, calls no provider and does not measure
model answers.

| Profile | Index text | Delivered text |
|---|---|---|
| `single` | Chunk | Found chunks |
| `heading-path` | Heading path and chunk | Found chunks |
| `neighbors` | Chunk | From the previous to the next chunk around each hit |
| `parent` | Chunk | The whole retained document for the first two sources |

All profiles use the same questions, access scope, chunks and limit. Fixed values:
240 runes per chunk, 3 hits, 1 neighbor on each side, 2 parents and 1800 bytes for the
complete serialized request.

```sh
cd examples/conformance
GOWORK=off go run ./context_comparison -split dev -output /tmp/context-dev.json
```

## How the request is built

- The heading path is only in `IndexText`. The host builds it from section starts for
  Markdown and from its own small HTML extractor. The library parses no HTML. The
  delivered text and quotes never contain the path unless the original does.
- Search supplies only the document and chunk number. The host reads the text again
  with `documents.Hydrator.Lookup`, one source at a time under the current binding.
- A denied or absent source is listed in `missing_sources` and gives no text. The
  others continue. A different revision from the storage stops the request. Revocation,
  expiry and cancellation return no evidence.
- Ranges of one document that overlap or touch become one window, so no byte is sent twice.
- If an expanded range does not fit, the found chunk alone is tried. If that does not
  fit either, the hit is counted in `skipped_hits`.
- `retrieval.CheckDelivery` checks the final body. `VerifyQuotes` then checks every
  window and every confirmed part against the retained revision.

## Rule

A profile is promoted over `single` only if all conditions hold on `holdout`:

1. More questions have every mandatory part confirmed.
2. No mandatory part is lost.
3. There are no false quotes, access violations or failures.

## Results of 2026-12-22

The parameters and texts were fixed before the first run. The holdout has 18 questions
with a rule and an exception each. It was run once for this decision and is diagnostic now.

| Profile | Complete questions | Confirmed exceptions | Lost parts | Mean request, bytes | Compared with `single` | Promoted |
|---|---|---|---|---|---|---|
| `single` | 13 of 18 | 14 of 18 | 8 of 36 | 1007 | | |
| `heading-path` | 14 of 18 | 15 of 18 | 7 of 36 | 1015 | Gains q13 | No |
| `neighbors` | 13 of 18 | 14 of 18 | 9 of 36 | 1600 | Gains q13, loses q08 | No |
| `parent` | 14 of 18 | 14 of 18 | 7 of 36 | 1370 | Gains q07 and q14, loses q08 | No |

No profile had a false quote, an access violation or a failure.

- `heading-path` loses nothing that `single` delivers, but 7 mandatory parts are still
  missing, and the gain is one question. This is too little to change a default. It is the
  first candidate to check on your own texts.
- `neighbors` and `parent` spend the limit on the first hits. In q08 the needed chunk has a
  lower rank and no longer fits.
- `neighbors` helps only when the exception is next to a found chunk. A longer document
  does not fit as a parent, and then only the found chunk is sent.
- Most losses are search losses: the right chunk is not among the 3 hits.

On `dev`, 6 of 8 questions are complete for `single` and 7 for each other profile.

The rule marked mandatory in q14 gives the load limit of a trailer and does not answer the
question by itself. Without that part `parent` has no gain in q14, and all three
decisions stay the same.

The dataset is small, and one author wrote the texts, questions and code. Check any
profile on your own documents before use. The combination of profiles was not measured.
