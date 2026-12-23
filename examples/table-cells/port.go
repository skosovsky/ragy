package tablecells

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/evidence"
	"github.com/skosovsky/ragy/layout"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

const requestRuneLimit = 4000

// requestBody is the whole request the model receives.
type requestBody struct {
	RenderID string   `json:"render"`
	Rows     []string `json:"rows"`
}

func encodeRequest(ctx context.Context, renderID string, rows []string) (string, error) {
	body, err := json.Marshal(requestBody{RenderID: renderID, Rows: rows})
	if err != nil {
		return "", err
	}
	return string(body), ctx.Err()
}

func decodeRequest(ctx context.Context, body string) (retrieval.DeliveryProjection, error) {
	var projection retrieval.DeliveryProjection
	var sent requestBody
	if err := json.Unmarshal([]byte(body), &sent); err != nil {
		return projection, ragy.ErrProtocol
	}
	canonical, err := encodeRequest(ctx, sent.RenderID, sent.Rows)
	if err != nil {
		return projection, err
	}
	if canonical != body {
		return projection, ragy.ErrProtocol
	}
	var text strings.Builder
	for i, row := range sent.Rows {
		start := text.Len()
		text.WriteString(row)
		projection.Elements = append(projection.Elements, retrieval.DeliveryElement{
			SnippetIndex: i, Span: source.ByteSpan{Start: start, End: text.Len()},
		})
		text.WriteByte('\n')
	}
	projection.RenderID, projection.Text = sent.RenderID, text.String()
	return projection, nil
}

// checkedBody returns the final request only when it holds the exact unit note and
// every row. CheckDelivery confirms verbatim text alone, so a cell row stays
// unknown to it, and this port compares the row with its resolved cells.
func (h *statementHost) checkedBody(
	ctx context.Context,
	read access.Binding,
	rows []retrieval.Document[cellAccess],
	cells resolvedCells,
) (string, error) {
	units := rows[0].SourceMapping.Supports()[0]
	report, err := retrieval.CheckDelivery(ctx, read, retrieval.NewResultSet(rows, nil),
		retrieval.DeliveryOptions[string, cellAccess]{
			Required: map[string][]retrieval.DeliveryPart{
				"units": {
					{OriginalIndex: 0, Span: source.ByteSpan{Start: 0, End: len(rows[0].Content)}, Location: units},
				},
			},
			Select: nil,
			Render: retrieval.ArtifactRenderOptions[cellAccess]{
				Resource:  retrieval.RuneResource(requestRuneLimit),
				CloneMeta: func(m cellAccess) (cellAccess, error) { return m, nil },
			},
			Serialize: h.encode,
			Decode:    decodeRequest,
		})
	if err != nil {
		return "", err
	}
	if report.Groups["units"].State != retrieval.DeliveryConfirmed {
		return "", fmt.Errorf("%w: the unit note is not delivered", errTable)
	}
	if err = checkRows(report.Delivered, rows, cells); err != nil {
		return "", err
	}
	return report.Body, nil
}

func checkRows(
	delivered retrieval.DeliveredText,
	rows []retrieval.Document[cellAccess],
	cells resolvedCells,
) error {
	if len(delivered.Elements) != len(rows) {
		return fmt.Errorf("%w: %d of %d rows delivered", errTable, len(delivered.Elements), len(rows))
	}
	for i, element := range delivered.Elements {
		text := delivered.Text[element.Span.Start:element.Span.End]
		if text != rows[i].Content || !slices.Equal(element.Mapping.Supports(), rows[i].SourceMapping.Supports()) {
			return fmt.Errorf("%w: a delivered row differs", errTable)
		}
		if err := cells.confirm(element.Mapping); err != nil {
			return err
		}
	}
	return nil
}

// capture records the admitted rows. Every source is resolved again under the
// same binding, so a withdrawn cell never enters the record.
func (h *statementHost) capture(
	ctx context.Context,
	read access.Binding,
	rows []retrieval.Document[cellAccess],
) (evidence.Record, error) {
	schema, err := cellSchema()
	if err != nil {
		return evidence.Record{}, err
	}
	locations := map[source.Reference]source.Locator{}
	hits := make([]evidence.Hit[cellAccess], len(rows))
	for i, row := range rows {
		hits[i] = evidence.Hit[cellAccess]{Document: row, Locations: row.SourceMapping.Supports()}
		for _, location := range hits[i].Locations {
			locations[location.Reference] = location
			hits[i].Sources = append(hits[i].Sources, location.Reference)
		}
	}
	return evidence.Capture(ctx, read, evidence.Input[cellAccess]{
		Schema: schema, Codec: retrieval.NewJSONCodec[cellAccess](schema),
		SourceAdmission: func(ctx context.Context, read access.Binding, ref source.Reference) error {
			_, admitErr := h.resolver.Resolve(ctx, layout.ResolveRequest{
				Read: read, Locations: []source.Locator{locations[ref]},
			})
			return admitErr
		},
		RetrievalID: "statement", RecipeRevision: "table-cells",
		Outcome: evidence.Complete, Reason: evidence.NoReason, Coverage: retrieval.CompleteReadCoverage(),
		Required: []evidence.Field{evidence.SourceField, evidence.PublicationField},
		Stages: []evidence.Stage[cellAccess]{{
			Name: "cells", Status: evidence.StageObserved, Hits: hits,
			Scores: evidence.Unavailable, Sources: evidence.Observed, Judgments: evidence.Unavailable,
		}},
	}, evidence.Policy{
		AllowIdentifier: func(evidence.IdentifierKind, string) bool { return true },
		AllowNumbers:    true,
		AllowLocation: func(location source.Locator) bool {
			_, admitted := locations[location.Reference]
			return admitted
		},
	})
}
