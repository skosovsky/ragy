# Changing the embedding space

This package moves an index to another encoder and back. A change, a removal and a revoked
right that arrive meanwhile are kept. The code belongs to the application: ragy gains no
migration coordinator. All documents are invented, and both encoders are local functions.

```sh
GOWORK=off go test ./examples/space-switch
```

The rules and the rollback order are in
[lifecycle](../../lifecycle/README.md#changing-the-embedding-space). The example runs on
macOS and Linux.

## Two pairs

| Field | `words`, old | `trigrams`, new |
|---|---|---|
| Model | fixture-words | fixture-trigrams |
| Revision | `unobserved` | 2 |
| Dimension and metric | 768, cosine | 768, cosine |
| Configuration | paragraphs/v1 | paragraphs/v1 |
| Reported usage | none | input tokens |

Both have 768 dimensions, so the length cannot reveal a mix. `dense/persistent` compares the
whole `dense.Space` and refuses before it reads. A pair opened with another encoder is
refused before any encoding. The index scans exactly, so there is no HNSW limit here. For
pgvector check the new space with `ValidateHNSW`.

## Files

| File in the root | Meaning |
|---|---|
| `journal.jsonl` | The only record of the source. A line is the full state of one document, its position and a SHA-256 chain. An unfinished last line is dropped, any other damage stops the host |
| `selection.json` | The active pair, the pair of a rollback, retired pairs and the number of the decision |
| `pairs/<name>/pair.json` | The space and the text division |
| `pairs/<name>/position.json` | The change up to which everything is applied |
| `pairs/<name>/pending/` | Vectors of changes that are not finished, one file each. A repeat uses them |
| `pairs/<name>/spent.json` | Calls, known units and calls whose usage is unknown |
| `pairs/<name>/ledger`, `index` | Lifecycle store and `dense/persistent` |

## Order

| Step | What it checks | After a refusal |
|---|---|---|
| `Copy` | Writes are stopped. Every file gets a size and a SHA-256 | There is no copy |
| `restoreCopy` | Files, journal position, index of the active pair and your control reads, in a new folder | No receipt |
| `CatchUp` | Encodes the last state of every key after the position of the pair, removals and shorter texts first | The position stays |
| `Approve` | A receipt of this journal, one position, exact inventory of both pairs and every limit | A list of reasons |
| `Switch` | Applies the rest, verifies again, writes one decision within `MaxSwitch`. A read already in progress can add its own time | The old pair stays active |
| `Rollback` | The same for the previous pair | The new pair stays active |
| `Retire` | The pair is not active and nobody reads it | `errInUse` |

The check of an index compares the ledger with the journal, runs `VerifyInventory` and then reads
every paragraph as each group does. The last step is needed because the inventory does not compare
the rights stored in the index with those of the source.

An approval serves one decision. After any switch or rollback ask for a new one. After a
rollback the new pair stays, catches up like any other and needs `Approve` again.

After a start call `CatchUp` for the active pair: a crash may have left a recorded change that
is not applied. `Write` reports this state as `errBehind`. Do not write the same change again.

## What readers see

`Open` takes the active pair once. The read ends on that pair, even when a switch happens
meanwhile. A changed text does not stop it. A removal or another group does: `Search` then
returns an error and no documents, and the caller opens a new read. While the active pair has
not applied such a change, `Open` returns `errBehind`.

A failed encoder, a wrong vector, a lost record, a lost ledger and a foreign space are errors. There is no
second choice.

## Limits of the switch

| Limit | Value in the example |
|---|---|
| Recall@3 | At least 0.80 and not lower than the old pair |
| Found paragraphs confirmed in the final request, and their quotes | All |
| Documents of another group | 0 |
| p95 of a search with its encoding | 500 ms |
| Last catch-up | 60 s |
| Write pause | 5 s |
| Size of the new pair | 3 times the old one |
| Known input tokens | 20 000 |
| Calls with unknown usage | 0. They are never counted as free |

The usage covers documents. Queries, those of `Approve` included, are not counted. The example knows no price, so a call
without a bill stays a call with an unknown bill.

`TestMigrationReport` prints the measurements. `RAGY_SPACE_REPORT` names a file for them. The
new fixture finds more only because the questions use other word forms. This says nothing about
a real model: compare it on your own held-out questions.

## Boundaries

One process works on a root. A write waits for `Copy`, `Switch` and `Rollback`, but no longer than its
context. `Copy` and `Retire` do not wait for a running catch-up and return `errInUse`. The host keeps the
whole journal in memory and in its copy, texts of removed documents included. Remove them, old index
copies and the files of a retired pair by your own retention policy. A document has up to
32 KiB and 32 paragraphs, a larger one is refused before the journal: every accepted change must fit
into one index entry. The example deletes nothing, so plan the cleanup with `lifecycle.Cleaner`
before these limits are reached.

| Limit | What counts | Over the limit |
|---|---|---|
| 1000 paragraphs | Live documents of the source | `Write` returns `errFull`, the change is not recorded |
| 1000 copies in an index | One per published document version, earlier ones included | The change is recorded, but the catch-up returns `errFull` and the position stays. Reads go on until the journal holds a removal or a lost right. A switch and a rollback to this pair are refused. An approval needs both pairs at the head, so clean a full active pair before you leave it |
| 8 MiB of a ledger | Every operation, a removal included | The same as for copies |

`CatchUp` is one pass without a rate limit. A copy holds every text and right, so protect it like
the source.
