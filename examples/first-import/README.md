# First import and recovery

This package shows how a host fills an index from a folder or a site and goes on after a
crash. The code belongs to the application: ragy gains no importer, scheduler or network
access. All sources are local fixtures, and the vector is a constant.

```sh
GOWORK=off go test ./examples/first-import
```

The rules of pages, the cursor and operations are in
[lifecycle](../../lifecycle/README.md#first-import). The example runs on macOS and Linux.

## Sources

A source has two calls. `List` returns every key within its limits or an error, never a
shortened list. `Read` applies the limits again, because a key may come from a saved page.

| Source | Boundary | Limits |
|---|---|---|
| `folderFeed` | `os.OpenRoot(dir)`. A path with `..`, an absolute path, a link and a pipe are refused. No element of the path may be a link, even one that stays inside | Extensions, visited files and folders, file size |
| `webFeed` | The client and the address policy of the application. The policy is asked before the request and before each redirect | Pages, redirects, unpacked response size, time per document |

- Do not replace the root with `os.DirFS`: it follows links out of the folder.
- Every opened file and directory is compared with the checked one, and only an opened
  regular file is read, so a swap in between is refused. Another `fs.FS` must keep its own root and show links through `fs.ReadLinkFS`.
- A link stays in the list and is held by name, so it is never passed over in silence.
- `Allow` sees a name, not the address it resolves to. If names are not trusted, check the
  IP address in the dialer of your client.
- A page address or a redirect with a user name or a `#fragment` is refused.
- Keys are stored in the ledger, the index, the originals and the traversal. The organization
  and the group are stored with the originals, the index records and the open page. The ledger
  has only their fingerprint. Put no tokens in page addresses.

## Order

`importer.Step` works on one page. Call it until `Done`, or until it returns a page.

1. Save the keys of the page.
2. Ask the rights, read the document, save its bytes, revision, transformation fingerprint
   and rights.
3. Call `CheckReuse`. Skip only when `CanSkip` is true.
4. Save the operation in the page. Then `Prepare`, `Stage` or `Reconcile`, ask the rights
   again and `Publish`.
5. Close the page and move the cursor in one write.

| Reuse reason | Cause in the tests | Result |
|---|---|---|
| `confirmed` | Nothing changed and the record is in the index | Skipped |
| `absent` | First import | New publication |
| `changed` | Text, rights or transformation differ | New publication |
| `incomplete` | The ledger is whole, the record is gone | New copy and publication |
| Error `ErrOutcomeUnknown` | The record is damaged | Held |

A damaged record holds the cursor until the host repairs or removes it, or excludes the document.
The importer deletes nothing.

## After a failure

Open the same root again and call `Step`. It first asks the index about an operation without
an outcome, before the rights and the source. The saved operation and bytes are used, even if
the address already gives another text. The next pass sees that text.

| Failure | What the ledger shows | Repeat |
|---|---|---|
| After `Stage` | Unknown target | `Reconcile`, then `Publish` |
| Response of `Publish` lost | Published | Nothing is written again |
| Before the cursor write | Published | Only the page is closed |

A held entry keeps the cursor. Fix the cause and call `Step`, or call `Exclude` to go on
without the document. The ledger decides whether that is allowed: an entry whose operation has
an unknown outcome or is published cannot be excluded. An earlier publication of a held document
stays active: use your access checks to stop readers and `Withdraw` to remove it.

An empty key, a key that is not UTF-8, a repeated key and a list over its limit stop the whole
pass, because there is no key to hold.

## What left the source

`Inventory` lists the source again and verifies the ledger against the real index on every call,
also when the same snapshot has been confirmed before.

| Observation | Result |
|---|---|
| The pass goes on, or a listed document has no publication | `DeltaInventory`, nothing is missing |
| The pass ended and every listed document is published | `CompleteInventory`, `Missing` names the others |
| The record of a listed document is lost or damaged | An error and no receipt |

`Missing` changes nothing. `Withdraw` is a separate decision about one exact publication
and returns `ErrConflict` when the document has been published again, also on a repeat.
`Foreign` names index entries that no operation knows. They are reported and never deleted.

An old revision is read by its retained bytes with the rights saved for it. Delete copies
and originals by your own retention policy. A crash may also leave `.new-*` files and originals
without a publication. Remove them only while no importer works.

## Limits

One process works on a root. One namespace holds one source, because a complete snapshot
covers the namespace. A document is one record of up to 64 KiB, and its source name, key,
organization and group take up to 4 KiB together. A larger one is held as `too_large`. A real
host splits and embeds the text in `buildRecords` and changes `pipeline` with it.

| Limit | What counts | Over the limit |
|---|---|---|
| 1000 records in a search | Published records that match the filters and rights of the reader | The search fails |
| 1000 entries in `Inventory` | Every copy in the index, also of earlier revisions and withdrawn documents | `Inventory` fails, search goes on |
| 8 MiB of the ledger | Every operation and every new `Inventory` receipt, also after a pass without changes | New documents are held as `outcome_unknown` |

The example deletes nothing. `lifecycle.Cleaner` removes the old copies of a document from the
index, not from the ledger. Set the limits for your source and plan the cleanup.

Rights are read twice, so a change after `Publish` is seen by the next pass. Readers need their
own check. A record that disappears from the index between `Stage` and `Publish` is found by the
next pass as `incomplete`.
