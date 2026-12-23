package tablecells

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/evidence"
	"github.com/skosovsky/ragy/layout"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

const monthLetters = 3

var errAnswer = errors.New("answer does not match the delivered evidence")

// question is what the reader asked. An unnamed period is never guessed.
type question struct {
	Branch string
	Period string
}

// amount is one confirmed figure for the application formula.
type amount struct {
	ID      string
	Article string
	Measure string
	Kopecks int64
}

// answer is the wire form that guardy and evaly receive.
type answer struct {
	Row           string `json:"row"`
	PayrollImpact int64  `json:"payroll_impact"`
	ProfitDelta   int64  `json:"profit_delta"`
}

// statementHost owns the order of steps. Formulas, authorization, the model and
// the final receiver belong to the application.
type statementHost struct {
	store     *statementStore
	resolver  *layout.Resolver[cellAccess]
	authorize func(context.Context, question) (access.Binding, error)
	encode    func(ctx context.Context, renderID string, rows []string) (string, error)
	record    func(evidence.Record)
	propose   func(ctx context.Context, body string) (answer, error)
	calculate func([]amount) (answer, error)
	publish   func(answer) error
}

func newStatementHost(store *statementStore) (*statementHost, error) {
	schema, err := cellSchema()
	if err != nil {
		return nil, err
	}
	resolver, err := layout.NewResolver(layout.ResolverConfig[cellAccess]{
		Target: layoutTarget, Schema: schema, Catalog: store, Loader: store, Attributes: cellAttributes,
	})
	if err != nil {
		return nil, err
	}
	return &statementHost{
		store: store, resolver: resolver, encode: encodeRequest,
		authorize: nil, record: nil, propose: nil, calculate: nil, publish: nil,
	}, nil
}

// ask returns a clarification for the reader or publishes one checked answer.
func (h *statementHost) ask(ctx context.Context, q question) (string, error) {
	if q.Period == "" {
		return "Which month of branch " + q.Branch + " do you mean?", nil
	}
	// A clarified period is a new request, so it gets its own permission.
	read, err := h.authorize(ctx, q)
	if err != nil {
		return "", err
	}
	report, err := h.store.published(read, q.Branch)
	if err != nil {
		return "", err
	}
	var values []value
	for _, v := range report.Values {
		if v.Period == q.Period {
			values = append(values, v)
		}
	}
	if len(values) == 0 {
		if err = read.Check(ctx); err != nil {
			return "", err
		}
		return "The report of branch " + q.Branch + " has no " + q.Period + ".", nil
	}
	cells, err := h.resolve(ctx, read, report.Units, values)
	if err != nil {
		return "", err
	}
	amounts, missing, err := readAmounts(values, cells)
	if err != nil {
		return "", err
	}
	if len(missing) > 0 {
		return "Not filled in for " + q.Period + ": " + strings.Join(missing, "; ") + ".", nil
	}
	rows, err := statementRows(report, values, cells)
	if err != nil {
		return "", err
	}
	return "", h.answer(ctx, read, rows, amounts, cells)
}

// answer sends the checked rows to the model and publishes only the answer that
// repeats the calculated figures and names the delivered source.
func (h *statementHost) answer(
	ctx context.Context,
	read access.Binding,
	rows []retrieval.Document[cellAccess],
	amounts []amount,
	cells resolvedCells,
) error {
	record, err := h.capture(ctx, read, rows)
	if err != nil {
		// Revocation during the capture shows up as a denied field.
		return errors.Join(read.Check(ctx), err)
	}
	body, err := h.checkedBody(ctx, read, rows, cells)
	if err != nil {
		return err
	}
	want, err := h.calculate(amounts)
	if err != nil {
		return err
	}
	if err = read.Check(ctx); err != nil {
		return err
	}
	h.record(record)
	got, err := h.propose(ctx, body)
	if err != nil {
		return err
	}
	delivered := slices.ContainsFunc(rows, func(r retrieval.Document[cellAccess]) bool { return r.ID == got.Row })
	if !delivered || got != want {
		return errAnswer
	}
	if err = read.Check(ctx); err != nil {
		return err
	}
	return h.publish(got)
}

// resolvedCells holds texts that the resolver returned under the current binding.
type resolvedCells map[source.Locator]layout.Resolved

func (h *statementHost) resolve(
	ctx context.Context,
	read access.Binding,
	units source.Locator,
	values []value,
) (resolvedCells, error) {
	locations := []source.Locator{units}
	for _, v := range values {
		locations = append(locations, v.Evidence.Supports()...)
	}
	resolved, err := h.resolver.Resolve(ctx, layout.ResolveRequest{Read: read, Locations: locations})
	if err != nil {
		return nil, err
	}
	cells := make(resolvedCells, len(resolved))
	for _, r := range resolved {
		cells[r.Location] = r
	}
	return cells, nil
}

// confirm compares every original part of a row with the resolved cell it names.
func (c resolvedCells) confirm(row source.MappedText) error {
	text := row.Text()
	for _, fragment := range row.Fragments() {
		if fragment.Origin != source.OriginalContent {
			continue
		}
		if len(fragment.Supports) != 1 {
			return fmt.Errorf("%w: a figure needs one cell", errTable)
		}
		cell, exists := c[fragment.Supports[0]]
		rendered := text[fragment.Rendered.Start:fragment.Rendered.End]
		if !exists || rendered != cell.CellText+cell.Text.Text() {
			return fmt.Errorf("%w: a row differs from its cell", errTable)
		}
	}
	return nil
}

func readAmounts(values []value, cells resolvedCells) ([]amount, []string, error) {
	var amounts []amount
	var missing []string
	for _, v := range values {
		if err := cells.confirm(v.Evidence); err != nil {
			return nil, nil, err
		}
		if v.State == blank {
			missing = append(missing, v.Article+", "+v.Measure)
			continue
		}
		kopecks, err := strconv.ParseInt(v.Text, 10, 64)
		if err != nil {
			return nil, nil, fmt.Errorf("%w: not a whole amount", errTable)
		}
		amounts = append(amounts, amount{ID: rowID(v), Article: v.Article, Measure: v.Measure, Kopecks: kopecks})
	}
	return amounts, missing, nil
}

// rowID is the name the answer has to cite, such as wages:oct:r3.
func rowID(v value) string {
	article := strings.ToLower(v.Article)
	if article == "payroll" {
		article = "wages"
	}
	if v.Measure == "Plan" {
		article += "-plan"
	}
	month, _, _ := strings.Cut(strings.ToLower(v.Period), " ")
	if len(month) > monthLetters {
		month = month[:monthLetters]
	}
	return article + ":" + month + ":" + v.Location.Reference.Revision
}

// statementRows puts the exact unit note first, then one row per amount.
func statementRows(
	report statement,
	values []value,
	cells resolvedCells,
) ([]retrieval.Document[cellAccess], error) {
	meta := cellAccess{Organization: report.Organization, Period: values[0].Period}
	rows := []retrieval.Document[cellAccess]{statementRow("units", 1, meta, cells[report.Units].Text)}
	named := map[string]bool{}
	for i, v := range values {
		if named[rowID(v)] {
			return nil, fmt.Errorf("%w: two rows share one name", errTable)
		}
		named[rowID(v)] = true
		id, err := source.DerivedText(rowID(v), []source.Locator{v.Location})
		if err != nil {
			return nil, err
		}
		text, err := joinSameRevision(id, v.Evidence)
		if err != nil {
			return nil, err
		}
		rows = append(rows, statementRow(rowID(v), i+2, meta, text))
	}
	return rows, nil
}

func statementRow(id string, rank int, meta cellAccess, text source.MappedText) retrieval.Document[cellAccess] {
	return retrieval.Document[cellAccess]{
		ID: id, Content: text.Text(), Rank: rank, SourceMapping: text, Meta: meta,
	}
}
