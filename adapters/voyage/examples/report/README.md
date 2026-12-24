# Two reports, one changed row

The command indexes two tables with [contextual embeddings](../../README.md), changes one row and
indexes again. A server inside the process stands in for Voyage: no key, no network, invented tables.

```sh
cd adapters/voyage && GOWORK=off go run ./examples/report
```

From your own module, with v0.12.0:

```sh
go run github.com/skosovsky/ragy/adapters/voyage/examples/report@v0.12.0
```

`make test MODULES=adapters/voyage` runs its tests. The example runs on macOS and Linux.

```text
first index: requests=2 contexts=4 chunks=13
  "revenue of North" -> North 2026, million EUR | Revenue 12
  "revenue of South" -> South 2026, thousand USD | Revenue 12
one row of North changed: reading is closed
second index: requests=1 contexts=2 chunks=7
  "revenue of North" -> North 2026, million EUR | Revenue 14
quality, price and live provider: NOT_RUN
```

Both tables have the row "Revenue 12". The title in the context leads each question to its own
table, and the title is returned with the row, so the units are visible. The local server compares
words: this shows the order of the steps and not the quality of a model.

## How it works

| Step | What happens |
|---|---|
| `replace` | The source takes a new version of a report. For each group of readers it builds a context from the title and the rows that this group may see. The row "Bonus 3" is only for the board, so no context of the staff has it |
| From this moment | A group whose context has changed cannot read: `open` returns `errBehind`, and an earlier read stops at its next check. Other groups go on. A change of a hidden row does not touch them |
| `update` | Lost contexts are withdrawn. Changed contexts are encoded whole, those of one report in one request, and each is published in one operation. The `Transformation` of its vectors is the fingerprint of the context and of the operation, so the same text may return later |
| After a failure | The earlier publication stays whole and closed. Repeat `update`: vectors that have arrived are kept in memory and not requested again. If the earlier text comes back, every group whose publication has not been replaced reads again without a request |

One changed row of three encodes seven chunks here: four for the board and three for the staff.

## For your service

The source, the rights and the waiting vectors live in memory, in one process. While one report waits,
its readers cannot search the other reports either. The lock of the index does
not wait, so a lock of the host keeps searches apart from writes. A real host may leave out the waiting report and
say so. Earlier publications are not cleaned up, see [lifecycle](../../../../lifecycle/README.md).
