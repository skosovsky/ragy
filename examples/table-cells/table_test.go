package tablecells

import (
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/layout"
	"github.com/skosovsky/ragy/source"
)

// expected is written by hand from the invented report, not from the code.
type expected struct {
	article, period, measure string
	state                    cellState
	text                     string
	row, column              int
}

func statementCells(october string) []expected {
	const sep, oct = "September 2026", "October 2026"
	return []expected{
		{"Sales", sep, "Plan", filled, "90000", 3, 1}, {"Sales", sep, "Actual", filled, "91000", 3, 2},
		{"Sales", oct, "Plan", filled, "100000", 3, 3}, {"Sales", oct, "Actual", filled, "105000", 3, 4},
		{"Payroll", sep, "Plan", filled, "20000", 4, 1}, {"Payroll", sep, "Actual", filled, "20000", 4, 2},
		{"Payroll", oct, "Plan", filled, "20000", 4, 3}, {"Payroll", oct, "Actual", filled, october, 4, 4},
		{"Rent", sep, "Plan", filled, "5000", 5, 1}, {"Rent", sep, "Actual", blank, "", 5, 2},
		{"Rent", oct, "Plan", filled, "5000", 5, 3}, {"Rent", oct, "Actual", filled, "5000", 5, 4},
		{"Refunds", sep, "Plan", filled, "-300", 6, 1}, {"Refunds", sep, "Actual", filled, "-450", 6, 2},
		{"Refunds", oct, "Plan", filled, "0", 6, 3}, {"Refunds", oct, "Actual", filled, "0", 6, 4},
	}
}

func parsedStatement(t *testing.T, revision string) layout.Document {
	t.Helper()
	data, err := os.ReadFile("testdata/statement-" + revision + ".json")
	if err != nil {
		t.Fatal(err)
	}
	var document layout.Document
	if err = json.Unmarshal(data, &document); err != nil {
		t.Fatal(err)
	}
	return document
}

// accuracy counts matching fields: labels, state, text, coordinates and revision.
type accuracy struct{ matched, total int }

func (a *accuracy) check(ok bool) {
	a.total++
	if ok {
		a.matched++
	}
}

func TestLayoutValuesMatchHandWrittenCells(t *testing.T) {
	for revision, october := range map[string]string{"r2": "21000", "r3": "22000"} {
		t.Run(revision, func(t *testing.T) {
			// Arrange.
			want := statementCells(october)
			// Act.
			got, err := layoutValues(parsedStatement(t, revision), statementShape())
			// Assert.
			if err != nil || len(got) != len(want) {
				t.Fatalf("%d values of %d: %v", len(got), len(want), err)
			}
			var fields accuracy
			for i, w := range want {
				v := got[i]
				cell := v.Location.Cell
				fields.check(v.Article == w.article)
				fields.check(v.Period == w.period)
				fields.check(v.Measure == w.measure)
				fields.check(v.State == w.state)
				fields.check(v.Text == w.text)
				fields.check(cell.Row == w.row && cell.Column == w.column && cell.RowSpan == 1 && cell.ColumnSpan == 1)
				fields.check(v.Location.Reference.Revision == revision)
				assertRowEvidence(t, v)
			}
			t.Logf("field accuracy layout %s: %d of %d", revision, fields.matched, fields.total)
			if fields.matched != fields.total {
				t.Fatal("a field differs from the report")
			}
		})
	}
}

// Every label appears once with its own cell, a merged one with its full span,
// and nothing in the row claims to be a verbatim quote.
func assertRowEvidence(t *testing.T, v value) {
	t.Helper()
	amount := v.Text
	if v.State == blank {
		amount = statementShape().BlankMessage
	}
	want := strings.Join(
		[]string{"Branch B, amounts in kopecks", v.Period, v.Measure, v.Article, amount},
		partSeparator,
	)
	supports := v.Evidence.Supports()
	if v.Evidence.Text() != want || len(supports) != 5 || supports[4] != v.Location {
		t.Fatalf("evidence %q with %d cells", v.Evidence.Text(), len(supports))
	}
	if supports[0].Cell.ColumnSpan != 5 || supports[1].Cell.ColumnSpan != 2 {
		t.Fatal("merged header lost its span")
	}
	for _, fragment := range v.Evidence.Fragments() {
		if fragment.Precision != source.UnavailablePrecision {
			t.Fatal("a cell became an exact quote")
		}
	}
}

func TestLayoutValuesRejectDamagedTables(t *testing.T) {
	page := func(d *layout.Document) *layout.Page { return &d.Pages[0] }
	find := func(d *layout.Document, row, column int) int {
		for i, c := range page(d).Cells {
			if c.Location.Cell.Row == row && c.Location.Cell.Column == column {
				return i
			}
		}
		t.Fatal("fixture cell")
		return 0
	}
	for name, damage := range map[string]func(*layout.Document){
		"missing amount": func(d *layout.Document) {
			i := find(d, 4, 4)
			page(d).Cells = append(page(d).Cells[:i:i], page(d).Cells[i+1:]...)
		},
		"missing header": func(d *layout.Document) {
			i := find(d, 1, 3)
			page(d).Cells = append(page(d).Cells[:i:i], page(d).Cells[i+1:]...)
		},
		"missing corner": func(d *layout.Document) {
			i := find(d, 1, 0)
			page(d).Cells = append(page(d).Cells[:i:i], page(d).Cells[i+1:]...)
		},
		"blank label":      func(d *layout.Document) { page(d).Cells[find(d, 4, 0)].Text = "" },
		"overlapping span": func(d *layout.Document) { page(d).Cells[find(d, 1, 1)].Location.Cell.ColumnSpan = 3 },
		"amount merged down": func(d *layout.Document) {
			page(d).Cells[find(d, 5, 4)].Location.Cell.RowSpan = 2
			i := find(d, 6, 4)
			page(d).Cells = append(page(d).Cells[:i:i], page(d).Cells[i+1:]...)
		},
		"amount merged right": func(d *layout.Document) {
			page(d).Cells[find(d, 4, 3)].Location.Cell.ColumnSpan = 2
			i := find(d, 4, 4)
			page(d).Cells = append(page(d).Cells[:i:i], page(d).Cells[i+1:]...)
		},
		"other table": func(d *layout.Document) { page(d).Cells[find(d, 4, 4)].Location.Cell.Table = "t1" },
		"partial page": func(d *layout.Document) {
			page(d).Coverage, d.Coverage = layout.Partial, layout.Partial
			page(d).Diagnostics = []layout.Diagnostic{{Code: "ocr_unprocessed", Element: ""}}
		},
		"unparsed page":  func(d *layout.Document) { d.Pages = nil },
		"mixed revision": func(d *layout.Document) { page(d).Cells[find(d, 4, 4)].Location.Reference.Revision = "r2" },
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			document := parsedStatement(t, "r3")
			damage(&document)
			// Act.
			got, err := layoutValues(document, statementShape())
			// Assert.
			want := errTable
			if name == "unparsed page" || name == "mixed revision" {
				want = ragy.ErrInvalidArgument // The document itself is invalid.
			}
			if !errors.Is(err, want) || got != nil {
				t.Fatalf("damaged table gave %d values: %v", len(got), err)
			}
		})
	}
}

// The library projection keeps its contract: it skips blank cells, so a row
// rebuilt from it cannot tell a gap from a zero.
func TestProjectionAloneLosesBlankCell(t *testing.T) {
	// Arrange.
	document := parsedStatement(t, "r3")
	// Act.
	projected, err := layout.Project(t.Context(), document, layout.ProjectionOptions{Read: access.Unrestricted()})
	if err != nil {
		t.Fatal(err)
	}
	values, err := layoutValues(document, statementShape())
	if err != nil {
		t.Fatal(err)
	}
	// Assert.
	inProjection, zeros, blanks := false, 0, 0
	for _, v := range values {
		if v.State == filled && v.Text == "0" {
			zeros++
		}
		if v.State != blank {
			continue
		}
		blanks++
		for _, p := range projected {
			inProjection = inProjection || p.Location == v.Location
		}
	}
	if inProjection || blanks != 1 || zeros != 2 {
		t.Fatalf("projected %v, blanks %d, zeros %d", inProjection, blanks, zeros)
	}
}

func TestJoinRejectsTwoRevisions(t *testing.T) {
	// Arrange.
	r2, err := layoutValues(parsedStatement(t, "r2"), statementShape())
	if err != nil || len(r2) == 0 {
		t.Fatal("fixture", err)
	}
	r3, err := layoutValues(parsedStatement(t, "r3"), statementShape())
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	mixed, err := joinSameRevision(r2[0].Evidence, r3[0].Evidence)
	// Assert.
	if !errors.Is(err, errTable) || mixed.Text() != "" {
		t.Fatal("one evidence row mixes revisions", err)
	}
}
