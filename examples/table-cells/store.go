package tablecells

import (
	"context"
	"fmt"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/layout"
	"github.com/skosovsky/ragy/source"
)

const (
	layoutTarget = "layout"
	// allPeriods marks labels shared by the whole report, such as an article name.
	allPeriods        = "all"
	organizationField = "organization"
	periodField       = "period"
)

// cellAccess is stored next to every cell, so a reader of one month never loads
// another one from the same page.
type cellAccess struct {
	Organization string `json:"organization"`
	Period       string `json:"period"`
}

type storedCell struct {
	access  cellAccess
	payload layout.Retained
}

// statement is one retained revision of a branch report.
type statement struct {
	Organization string
	Branch       string
	Reference    source.Reference
	Units        source.Locator
	Values       []value
}

// statementStore stands in for the host storage of parsed revisions.
type statementStore struct {
	cells      map[source.Reference]storedCell
	statements []statement
	onLoad     func(source.Reference)
}

func statementShape() tableShape {
	return tableShape{
		Table: "t0", UnitsRow: 0, PeriodRow: 1, MeasureRow: 2, ArticleCol: 0, BlankMessage: "not filled in",
	}
}

// add keeps an already parsed document. No PDF engine is involved.
func (s *statementStore) add(organization, branch string, document layout.Document) error {
	shape := statementShape()
	values, err := layoutValues(document, shape)
	if err != nil {
		return err
	}
	periods := map[source.Reference]string{}
	for _, v := range values {
		for _, support := range v.Evidence.Supports() {
			if known, exists := periods[support.Reference]; exists && known != v.Period {
				periods[support.Reference] = allPeriods
			} else {
				periods[support.Reference] = v.Period
			}
		}
	}
	added := statement{
		Organization: organization,
		Branch:       branch,
		Reference:    document.Reference,
		Units:        source.Locator{},
		Values:       values,
	}
	for _, page := range document.Pages {
		for _, cell := range page.Cells {
			at := cell.Location
			period, used := periods[at.Reference]
			if at.Cell.Table != shape.Table || !used {
				continue
			}
			s.cells[at.Reference] = storedCell{
				access: cellAccess{Organization: organization, Period: period},
				payload: layout.Retained{
					Original:    at,
					Text:        cell.Text,
					CellRegion:  cell.Region,
					Coverage:    page.Coverage,
					Diagnostics: page.Diagnostics,
				},
			}
			if at.Cell.Row == shape.UnitsRow {
				added.Units = s.addUnits(organization, page, cell)
			}
		}
	}
	s.statements = append(s.statements, added)
	return nil
}

// addUnits retains the unit note as a text of its own. The whole page text would
// open every period to a reader of one.
func (s *statementStore) addUnits(organization string, page layout.Page, cell layout.Cell) source.Locator {
	ref := cell.Location.Reference
	ref.Artifact, ref.Representation = page.Reference.Artifact+"/units", "statement-units"
	s.cells[ref] = storedCell{
		access: cellAccess{Organization: organization, Period: allPeriods},
		payload: layout.Retained{
			Original: source.Locator{Reference: ref, Kind: source.PageLocation, Page: page.Geometry},
			Text:     cell.Text, Coverage: layout.Complete,
		},
	}
	return source.Locator{
		Reference: ref, Kind: source.TextLocation, Span: source.ByteSpan{Start: 0, End: len(cell.Text)},
	}
}

// published returns the only revision of a branch that the binding pins.
func (s *statementStore) published(read access.Binding, branch string) (statement, error) {
	var found []statement
	for _, candidate := range s.statements {
		for _, target := range read.Publication().Targets() {
			if candidate.Branch == branch && target == targetRevision(candidate.Reference) {
				found = append(found, candidate)
			}
		}
	}
	if len(found) != 1 {
		return statement{}, fmt.Errorf("%w: %d published revisions", errTable, len(found))
	}
	return found[0], nil
}

func (s *statementStore) Describe(
	ctx context.Context,
	request source.LookupRequest,
) ([]source.Descriptor[cellAccess], error) {
	var out []source.Descriptor[cellAccess]
	for _, ref := range request.References {
		if cell, exists := s.cells[ref]; exists {
			out = append(out, source.Descriptor[cellAccess]{Reference: ref, Access: cell.access})
		}
	}
	return out, ctx.Err()
}

func (s *statementStore) Load(
	ctx context.Context,
	request source.LookupRequest,
) ([]source.Materialized[layout.Retained], error) {
	var out []source.Materialized[layout.Retained]
	for _, ref := range request.References {
		if cell, exists := s.cells[ref]; exists {
			if s.onLoad != nil {
				s.onLoad(ref)
			}
			out = append(out, source.Materialized[layout.Retained]{Reference: ref, Payload: cell.payload})
		}
	}
	return out, ctx.Err()
}

func targetRevision(ref source.Reference) access.TargetRevision {
	return access.TargetRevision{
		Target: layoutTarget, Namespace: ref.Namespace, Source: ref.Source, Revision: ref.Revision,
		Transformation: ref.Transformation, AccessFingerprint: ref.AccessFingerprint,
	}
}

func cellSchema() (filter.Schema, error) {
	fields := filter.NewSchema()
	for _, name := range []string{organizationField, periodField} {
		if _, err := fields.String(name); err != nil {
			return filter.Schema{}, err
		}
	}
	return fields.Build()
}

// periodCondition admits one organization, one period and the shared labels.
func periodCondition(schema filter.Schema, organization, period string) (filter.Condition, error) {
	owner, err := schema.StringField(organizationField)
	if err != nil {
		return filter.Condition{}, err
	}
	month, err := schema.StringField(periodField)
	if err != nil {
		return filter.Condition{}, err
	}
	builder, err := filter.NewBuilder(schema)
	if err != nil {
		return filter.Condition{}, err
	}
	return filter.In(filter.Eq(builder, owner, organization), month, allPeriods, period).Build()
}

func cellAttributes(cell cellAccess) (filter.RawAttributes, error) {
	return filter.RawAttributes{organizationField: cell.Organization, periodField: cell.Period}, nil
}
