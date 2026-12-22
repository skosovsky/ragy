package documents_test

import (
	"context"
	"errors"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/evidence"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

type quoteMeta struct {
	Tenant     string `json:"tenant"`
	Visibility string `json:"visibility"`
}

func TestVerifiedQuoteExportUsesSourceAdmission(t *testing.T) {
	for _, mode := range []string{"admitted", "denied"} {
		t.Run(mode, func(t *testing.T) {
			// Arrange: a verified quote becomes an existing hit location, not a new wire field.
			f := newQuoteFixture(t)
			content := quoteSource[f.first.Span.Start:f.first.Span.End]
			report, err := f.verify(t.Context(), quote(0, content, "150 ₽"))
			if err != nil || !report.Results[0].Verified {
				t.Fatalf("verify: %v", err)
			}
			location := report.Results[0].Location
			admissions := 0
			input := quoteEvidenceInput(f, location, mode == "denied", &admissions)
			policy := evidence.Policy{
				AllowIdentifier: func(evidence.IdentifierKind, string) bool { return true },
				AllowNumbers:    true,
				AllowLocation:   func(source.Locator) bool { return true },
			}
			// Act
			record, err := evidence.Capture(t.Context(), f.read, input, policy)
			// Assert: only an admitted source exports the narrowed r1 coordinates.
			assertQuoteExport(t, mode == "denied", record, err, admissions, location)
		})
	}
}

// quoteEvidenceInput exports a verified location as an existing hit location.
func quoteEvidenceInput(
	f quoteFixture,
	location source.Locator,
	denied bool,
	admissions *int,
) evidence.Input[quoteMeta] {
	return evidence.Input[quoteMeta]{
		Schema: f.schema,
		Codec:  retrieval.NewJSONCodec[quoteMeta](f.schema),
		SourceAdmission: func(_ context.Context, _ access.Binding, ref source.Reference) error {
			*admissions++
			if _, exists := f.host.descriptors[ref]; !exists || denied {
				return ragy.ErrUnavailable
			}
			return nil
		},
		RetrievalID: "quote-check", RecipeRevision: "local",
		Outcome: evidence.Complete, Reason: evidence.NoReason, Coverage: retrieval.CompleteReadCoverage(),
		Stages: []evidence.Stage[quoteMeta]{{
			Name: "delivered", Status: evidence.StageObserved,
			Scores: evidence.Unavailable, Sources: evidence.Observed, Judgments: evidence.Unavailable,
			Hits: []evidence.Hit[quoteMeta]{{
				Document:  retrieval.Document[quoteMeta]{ID: f.r1.Artifact, Meta: quoteMeta{"a", "public"}},
				Sources:   []source.Reference{location.Reference},
				Locations: []source.Locator{location},
			}},
		}},
	}
}

func assertQuoteExport(
	t *testing.T,
	denied bool,
	record evidence.Record,
	err error,
	admissions int,
	location source.Locator,
) {
	t.Helper()
	if denied {
		if !errors.Is(err, ragy.ErrUnavailable) || admissions != 1 {
			t.Fatalf("denied export: %v admissions=%d", err, admissions)
		}
		if _, snapErr := record.Snapshot(); snapErr == nil {
			t.Fatal("denied quote exported")
		}
		return
	}
	check(t, err)
	snapshot, err := record.Snapshot()
	check(t, err)
	got := snapshot.Stages[0].Hits[0].Locations
	if admissions != 1 || len(got) != 1 || got[0].Span.Start != location.Span.Start ||
		got[0].Span.End != location.Span.End {
		t.Fatalf("exported %+v", got)
	}
}
