// Package tablecells shows how a host addresses single amounts in already parsed
// tables and in CSV, and delivers them with exact coordinates. The code belongs to
// the application: ragy supplies locators, mappings, access and delivery checks.
package tablecells

import (
	"errors"
	"fmt"

	"github.com/skosovsky/ragy/layout"
	"github.com/skosovsky/ragy/source"
)

type cellState string

const (
	filled cellState = "filled"
	// blank means that the source has the place but no text in it. It is not zero.
	blank cellState = "blank"
)

const partSeparator = " | "

var errTable = errors.New("table cannot be addressed")

// value is one amount with its labels. Evidence joins all of them and keeps the
// locator of every part; Location addresses the amount itself.
type value struct {
	// Branch is set when every record names it. A report names it once in the title.
	Branch   string
	Article  string
	Period   string
	Measure  string
	State    cellState
	Text     string
	Location source.Locator
	Evidence source.MappedText
}

// tableShape is host knowledge about one report form.
type tableShape struct {
	Table        string
	UnitsRow     int
	PeriodRow    int
	MeasureRow   int
	ArticleCol   int
	BlankMessage string
}

type position struct{ row, column int }

// tableGrid resolves every row and column to the one cell that covers it, so a
// merged cell stays one cell with its full span.
type tableGrid struct {
	cells         map[position]layout.Cell
	rows, columns int
}

// layoutValues returns every amount of the table in row order. A table with an
// absent place, overlapping cells, a merged amount, an unnamed row or an incompletely parsed page is
// an error: the host cannot tell what is missing there.
func layoutValues(document layout.Document, shape tableShape) ([]value, error) {
	if err := document.Validate(); err != nil {
		return nil, err
	}
	grid, err := newGrid(document, shape.Table)
	if err != nil {
		return nil, err
	}
	var values []value
	for row := shape.MeasureRow + 1; row < grid.rows; row++ {
		for column := range grid.columns {
			if column == shape.ArticleCol {
				continue
			}
			v, valueErr := grid.value(shape, row, column)
			if valueErr != nil {
				return nil, valueErr
			}
			values = append(values, v)
		}
	}
	if len(values) == 0 {
		return nil, fmt.Errorf("%w: no amounts", errTable)
	}
	return values, nil
}

func newGrid(document layout.Document, table string) (tableGrid, error) {
	grid := tableGrid{cells: map[position]layout.Cell{}, rows: 0, columns: 0}
	for _, page := range document.Pages {
		for _, cell := range page.Cells {
			if cell.Location.Cell.Table != table {
				continue
			}
			if page.Coverage != layout.Complete {
				return tableGrid{}, fmt.Errorf("%w: page is parsed partially", errTable)
			}
			if err := grid.place(cell); err != nil {
				return tableGrid{}, err
			}
		}
	}
	if len(grid.cells) != grid.rows*grid.columns {
		return tableGrid{}, fmt.Errorf("%w: a place has no cell", errTable)
	}
	return grid, nil
}

func (g *tableGrid) place(cell layout.Cell) error {
	at := cell.Location.Cell
	g.rows, g.columns = max(g.rows, at.Row+at.RowSpan), max(g.columns, at.Column+at.ColumnSpan)
	for row := at.Row; row < at.Row+at.RowSpan; row++ {
		for column := at.Column; column < at.Column+at.ColumnSpan; column++ {
			if _, taken := g.cells[position{row, column}]; taken {
				return fmt.Errorf("%w: cells overlap", errTable)
			}
			g.cells[position{row, column}] = cell
		}
	}
	return nil
}

func (g *tableGrid) value(shape tableShape, row, column int) (value, error) {
	units := g.cells[position{shape.UnitsRow, column}]
	period := g.cells[position{shape.PeriodRow, column}]
	measure := g.cells[position{shape.MeasureRow, column}]
	article := g.cells[position{row, shape.ArticleCol}]
	amount := g.cells[position{row, column}]
	if span := amount.Location.Cell; span.RowSpan != 1 || span.ColumnSpan != 1 {
		return value{}, fmt.Errorf("%w: merged amount", errTable)
	}
	parts := make([]source.MappedText, 0, 5) //nolint:mnd // units, period, measure, article, amount
	for _, label := range []layout.Cell{units, period, measure, article} {
		if label.Text == "" {
			return value{}, fmt.Errorf("%w: unnamed row or column", errTable)
		}
		part, err := source.SupportedOriginalText(label.Text, []source.Locator{label.Location})
		if err != nil {
			return value{}, err
		}
		parts = append(parts, part)
	}
	out := value{
		Branch: "", Article: article.Text, Period: period.Text, Measure: measure.Text,
		State: filled, Text: amount.Text, Location: amount.Location, Evidence: source.MappedText{},
	}
	var part source.MappedText
	var err error
	if amount.Text == "" {
		out.State = blank
		part, err = source.DerivedText(shape.BlankMessage, []source.Locator{amount.Location})
	} else {
		part, err = source.SupportedOriginalText(amount.Text, []source.Locator{amount.Location})
	}
	if err != nil {
		return value{}, err
	}
	out.Evidence, err = joinSameRevision(append(parts, part)...)
	return out, err
}

// joinSameRevision joins labels and an amount only when every support comes from
// one revision, transformation and access scope of one source.
func joinSameRevision(parts ...source.MappedText) (source.MappedText, error) {
	joined, err := source.JoinMapped(partSeparator, parts...)
	if err != nil {
		return source.MappedText{}, err
	}
	supports := joined.Supports()
	for _, support := range supports {
		if sourceRevision(support.Reference) != sourceRevision(supports[0].Reference) {
			return source.MappedText{}, fmt.Errorf("%w: evidence mixes revisions", errTable)
		}
	}
	return joined, nil
}

// sourceRevision drops the parts that differ between cells of one revision.
func sourceRevision(ref source.Reference) source.Reference {
	ref.Artifact, ref.Representation = "", ""
	return ref
}
