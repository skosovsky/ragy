# Amounts from parsed tables

This package shows how a host answers a question about one amount and cites its exact
place. The report and the amounts are invented. No Python, model or network is used.
The code belongs to the application, and ragy gains no table API from it.

```sh
GOWORK=off go test ./examples/table-cells
```

## Start from parsed data

`layoutValues` takes a ready `layout.Document`, `csvValues` takes the retained text of a
file. Both return the same host type: article, period, measure, state, text, the locator
of the amount and `source.MappedText` with the locators of every label.

| Source | State | Evidence |
|---|---|---|
| Cell with text, `0` included | `filled` | Original text supported by the cell |
| Cell without text | `blank` | Derived note supported by the cell, no number |
| Amount cell merged over several places, place without a cell, overlapping cells, unnamed row, partially parsed page | Error for the whole table | None |
| Unquoted CSV field | `filled` | Exact byte range of the field |
| Quoted CSV field | `filled` | Derived text supported by the range with its quotes |
| Empty CSV field | `blank` | Derived note supported by the record |

A merged header stays one cell with its full span and is repeated only in the rows it
covers. Only labels may be merged: a merged amount has no single article and measure.
`source.JoinMapped` joins the unit note, branch, period, measure, article and amount.
The title of the report names the branch, in CSV it is a column of every record.
Labels and amounts of two revisions are never joined.

`layout.Project` still skips blank cells, so read cells from `Document.Pages` when a gap
matters. CSV ranges come from `csv.Reader.FieldPos`. A search for the text would mix
equal amounts of different periods.

Only an unquoted CSV field and a retained text can be verified as a verbatim quote. A
cell or an unquoted copy of a quoted field supports the answer but is not a quote.
Offsets in the page text never address bytes of the PDF.

## Order of the host

[statement.go](statement.go) answers one question about a branch and a month.

1. A question without a month returns a clarification. Nothing is read.
2. After the clarification the host asks for a new permission for that month and a
   pinned revision.
3. `layout.Resolver` checks the permission of every cell and loads only those cells. A
   branch with the same name in another organization stays closed.
4. A blank amount returns a clarification with its name.
5. `evidence.Capture` records only the admitted rows.
6. `retrieval.CheckDelivery` confirms the exact unit note in the final request. It
   reports a cell row as unknown, so [port.go](port.go) compares every delivered row
   with its cells.
7. The application calculates the figures itself. Then the host checks the permission
   and sends the request.
8. The answer has to name the delivered row that the calculation is based on and repeat
   both figures with their signs.
9. The host checks the permission again and publishes.

Formulas and publication are callbacks of the application. The library has none.

## Fixture for guardy and evaly

[testdata/handoff.json](testdata/handoff.json) is self-contained. Amounts are in kopecks.

| Field | Use |
|---|---|
| `figures` | Input of the formula: payroll impact is plan minus actual, profit delta is the change of sales plus that impact. Other lines are equal to the plan |
| `evidence` | Row `wages:oct:r3` with its revision, cell and delivered text |
| `delivered_ids` | Rows that the model received |
| `cases` | Answers with the expected `action` and number of `publications` |

For guardy: give each `answer` to a validator that knows the reference case. Expect
`pass` for `reference` and `block` for the rest. Count calls of the publisher: one for
all seven cases. A false source with right figures must be blocked too.

For evaly: use the reference case as the expected answer and score `row`,
`payroll_impact` and `profit_delta` separately. A wrong sign is a wrong figure. Compare
the publication count of the tested application with `publications`.

Copy the file into the project that uses it. `TestHandoffCasesDecidePublication` keeps
it equal to what this host delivers and publishes.

## Limits

The grid is built from the cells that exist. A last row or column lost as a whole by the
parser leaves no hole, so compare the list of articles with the one you expect. A document
cut by `page_limit` is accepted when the page of the table is complete, and a
continuation on a later page is not seen. A CSV file with a byte order mark is refused.

The shape of the report is host knowledge: `tableShape` and `csvShape` name its rows and
columns. Field accuracy is measured on these fixtures only. Another report needs its own
expected values.
