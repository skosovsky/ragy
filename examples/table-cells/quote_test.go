package tablecells

import (
	"context"
	"testing"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/documents"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

// retainedTexts holds the texts whose bytes a quote may address: the ledger file
// and the unit note. A cell has no byte range and is absent here.
type retainedTexts map[source.Reference]string

func (r retainedTexts) Describe(_ context.Context, q source.LookupRequest) ([]source.Descriptor[struct{}], error) {
	var out []source.Descriptor[struct{}]
	for _, ref := range q.References {
		if _, exists := r[ref]; exists {
			out = append(out, source.Descriptor[struct{}]{Reference: ref})
		}
	}
	return out, nil
}

func (r retainedTexts) Load(
	_ context.Context,
	q source.LookupRequest,
) ([]source.Materialized[retrieval.Document[struct{}]], error) {
	var out []source.Materialized[retrieval.Document[struct{}]]
	for _, ref := range q.References {
		out = append(out, source.Materialized[retrieval.Document[struct{}]]{
			Reference: ref, Payload: retrieval.Document[struct{}]{ID: ref.Artifact, Content: r[ref]},
		})
	}
	return out, nil
}

func TestOnlyVerbatimAmountsBecomeQuotes(t *testing.T) {
	// Arrange. Deliver the unit note, a cell amount and two CSV amounts.
	host, _ := statementFixture(t, grant{organization: "org-a", revision: "r3"}, referenceAnswer())
	report := host.store.statements[1]
	units := host.store.cells[report.Units.Reference].payload.Text
	data := ledger(t)
	records, err := csvValues(ledgerReference(), data, ledgerShape())
	if err != nil {
		t.Fatal(err)
	}
	note, err := source.OriginalText(report.Units, units)
	if err != nil {
		t.Fatal(err)
	}
	parts := []source.MappedText{note, report.Values[7].Evidence, records[1].Evidence, records[2].Evidence}
	delivered := retrieval.DeliveredText{}
	for i, part := range parts {
		start := len(delivered.Text)
		delivered.Text += part.Text()
		delivered.Elements = append(delivered.Elements, retrieval.DeliveredElement{
			SnippetIndex: i, Span: source.ByteSpan{Start: start, End: len(delivered.Text)}, Mapping: part,
		})
	}
	texts := retainedTexts{ledgerReference(): data, report.Units.Reference: units}
	reader, err := documents.NewHydrator(documents.HydrationConfig[struct{}, struct{}]{
		Target: layoutTarget, Schema: filter.EmptySchema(), Catalog: texts, Loader: texts,
		Attributes: func(struct{}) (filter.RawAttributes, error) { return filter.RawAttributes{}, nil },
		CloneMeta:  func(m struct{}) (struct{}, error) { return m, nil },
	})
	if err != nil {
		t.Fatal(err)
	}
	var quotes []documents.Quote
	for i, amount := range []string{units, "22000", "20000", "22000"} {
		end := len(parts[i].Text())
		quotes = append(quotes, documents.Quote{
			Fragment: i, Span: source.ByteSpan{Start: end - len(amount), End: end}, Text: amount,
		})
	}
	// Act.
	got, err := reader.VerifyQuotes(t.Context(), documents.QuoteRequest{
		Read: access.Unrestricted(), Delivered: delivered, Quotes: quotes,
	})
	// Assert.
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []bool{true, false, true, false} {
		if got.Results[i].Verified != want {
			t.Fatalf("quote %d: verified %v", i, got.Results[i].Verified)
		}
	}
	if got.Results[2].Location != records[1].Location {
		t.Fatal("equal amount of another record was cited")
	}
}
