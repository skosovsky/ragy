# Optional PDF/layout parser

This adapter invokes an external Python interpreter with `pdfplumber` and `pypdf`.
The Go core depends on neither engine. Install those optional dependencies in the
interpreter supplied by host configuration.

```go
parser, err := pdf.New(pdf.Config{
    Python: pythonExecutable,
    Transformation: transformationFingerprint,
    Limits: pdf.Limits{
        InputBytes: 10 << 20,
        OutputBytes: 10 << 20,
        Pages: 100,
        Words: 10000,
        Cells: 1000,
        Images: 1000,
        Timeout: 5 * time.Second,
    },
})
// sourceReference identifies the authorized retained PDF bytes, uses
// Representation="pdf-binary" and the same Transformation as the configuration.
parsed, err := parser.Parse(ctx, layout.Input{
    Reference: sourceReference,
    Data: authorizedRetainedPDFBytes,
})
```

Host owns authentication, source authorization/materialization, retention and the
truthful association between bytes and revision. This parser accepts authorized
bytes for ingestion; it is not a raw URL/path lookup or a scoped retrieval backend.
The host transformation fingerprint must include the selected engine/configuration,
normalization algorithm and relevant dependency identities. Changing those without
changing the fingerprint is a host contract violation. See [the engine profile](#engine-profile).

Output has schema identity `ragy.layout` and is validated before delivery. Words
are joined by single spaces in `normalized-page-text`, with half-open UTF-8 byte
spans. Those offsets never address PDF binary. Physical page indices and printed
labels are independent. Geometry is unrotated top-left page points; native rotated
rectangles are converted back while clockwise rotation remains explicit. Logical
merged cells occur once with row/column spans. Image regions refer to original
representations and have no invented descriptions or OCR text.

This profile supports MediaBox origin (0,0), no differing CropBox, rotations
0/90/180/270 and unrotated table grids. Unsupported geometry/grids fail explicitly.
A page limit keeps actual PageCount and partial coverage. Images without OCR yield
`ocr_unprocessed` and partial page/document coverage; empty text is not successful
OCR. OCR accuracy, image descriptions and geometry highlighting are separate host
or optional adapter responsibilities. No retry or background worker is started.
Caller context/earlier deadline bounds the external process. Input/output bytes and
per-page elements have explicit limits; error returns contain no partial document
or source/parser exception text.

Run both real-engine profiles from the repository root with the isolated
interpreter described below.

```sh
export RAGY_PDF_PYTHON=/path/to/python-with-dependencies
make test-integration MODULES=adapters/pdf
make test-e2e MODULES=adapters/pdf
```

Both profiles fail if the interpreter is missing. The unit profile runs
separately with `make test MODULES=adapters/pdf`. `testdata` contains
a deterministic two-page PDF/PNG, its generator and an independent fixture verifier.
The integration covers text/table/image/rotation, rejected geometry, malformed input,
limits/deadline and a real parse/chunk/project/BM25/scoped-resolve chain. The source
store in that chain is a host reference implementation with r1/r2, deleted and
permission-denied scenarios; it does not establish persistent storage or lifecycle.

Typed retained geometry/cell/image source resolution and explicit OCR observation
simulation are supplied by layout. The adapter module also tests actual cell/image
text projection, BM25 retrieval and artifact rendering with original/derived origin
and partial coverage. The durable integration described below verifies source
mappings/supports and typed coverage through managed indexing/publication. Parser
coverage and generic lifecycle inventory coverage retain their distinct meanings.

The adapter tests also run actual PDF/layout projection through persistent dense
indexing and Executor/filestore publication, then reopen both index and ledger.
Partial coverage and original/derived mappings survive r1/r2 publication; pinned r1
citations resolve through an explicitly retained host source. Deleted or denied r1
fails before payload loading even while r2 exists. This test establishes durable
index/manifest integration; its original layout/blob retention host is in memory.

## Engine profile

[requirements.txt](requirements.txt) pins pdfplumber 0.11.11, pypdf 7.4.2 and every
transitive package. CI installs it into a one-time environment, runs `pip check`,
prints the interpreter and the installed set, then runs the three checks from
`testdata` and the Make profiles. The same scenarios pass with pypdf 7.4.1. The pin is
7.4.2 because it lowers the ASCII85 output limit from 750 MB to 75 MB.

```sh
python3 -m venv /path/to/pdf-env
/path/to/pdf-env/bin/pip install -r adapters/pdf/requirements.txt
/path/to/pdf-env/bin/pip check
export RAGY_PDF_PYTHON=/path/to/pdf-env/bin/python
```

The host calculates the transformation fingerprint from:

- the adapter module version, which fixes the embedded engine and its normalization
- the Python version
- the complete dependency list, transitive packages included
- `Limits`
- its own parsing parameters

A change of any of them is a new `Transformation`. The parser refuses a reference with
another one. `Executor.CheckReuse` returns `ReuseChanged`, so the host parses the
retained original again, stages a separate index copy, compares it with the new parse
and only then publishes. A reader that captured the old publication keeps the old copy.
[The end-to-end test](rebuild_unix_test.go) shows this order with two real parses that
differ in the page limit.

The current local run used macOS 27.3 arm64 and Python 3.12.13. The three Python checks
also passed on Linux x86_64 with Python 3.12.16.

An older local run used macOS 27.0.1 arm64, Python 3.12.14, pdfplumber 0.11.9,
pypdf 6.10.0, pdfminer.six 20251230 and reportlab 4.4.9. It is history and says nothing
about the current pins. Other platforms and versions need their own run.

## Failures and limits

| Outcome | Go result |
|---|---|
| Damage that pypdf or pdfminer recognizes, also inside `PdfminerException` | `ErrInvalidArgument` |
| Input, output, words, cells or images over the limit | `ErrInvalidArgument` |
| Decompression limit of pypdf | `ErrInvalidArgument` |
| More pages than the limit | Document with partial coverage and `page_limit` |
| Geometry outside the profile | `ErrUnsupported` |
| Engine, import or startup failure, an unsupported stream filter, exhausted memory or recursion, any other exception | `ErrUnavailable` |
| Deadline or cancellation | Context error |

An error comes without a document and without source or exception text. Context
errors go before other process failures. A few damaged files still end in an unrelated
Python exception and return `ErrUnavailable`: the engine cannot tell them from its own
defect. Limit the number of repeats for one file.

`Limits` bounds declared output, elements and time. It does not bound the peak memory
or CPU of the parser process. Page content is expanded by pdfminer without a limit: a
69 KB PDF with Flate and ASCII85 content reached 6.4 GB in 20 CPU seconds. For
untrusted files run the process under an operating system limit for memory and CPU,
such as a cgroup or a container, and keep `Timeout` short.

## Start from parsed data

A host that already has a `layout.Document` needs neither this adapter nor Python.
[The table example](../../examples/table-cells/README.md) reads amounts from the
retained layout of `testdata/statement-r2.pdf` and `testdata/statement-r3.pdf`.

With the same interpreter as RAGY_PDF_PYTHON, run
`python testdata/verify_fixture.py` to independently inspect text/table/image/rotation,
`python testdata/verify_engine_errors.py` for real-import sanitized exception classes and
`python testdata/verify_ascii85.py` for ASCII85 streams in a process with limits.
`create_fixture.py` and `create_statement.py` need reportlab and are only for deliberate
regeneration. The existing files are retained during acceptance. Go fake protocol
fixtures do not establish actual layout quality.
