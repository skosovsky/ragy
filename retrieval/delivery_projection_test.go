package retrieval_test

import (
	"context"
	"testing"

	"github.com/skosovsky/ragy/retrieval"
)

func TestDeliveredProjection(t *testing.T) {
	for _, mode := range []string{"complete", "deleted", "uncertain"} {
		t.Run(mode, func(t *testing.T) {
			// Arrange: distinct texts survive the constant dedup key only when keys differ.
			rs, o := deliveryFixture(t, "В")
			o.Render.DedupKey = nil
			o.Decode = dropProjected(mode, o.Decode)
			// Act
			report, err := retrieval.CheckDelivery(t.Context(), retrieval.UnrestrictedRead(), rs, o)
			// Assert: only decoded, byte-matched elements carry a mapping for quote checks.
			if err != nil {
				t.Fatal(err)
			}
			d := report.Delivered
			want := map[string]int{"complete": 2, "deleted": 1, "uncertain": 0}[mode]
			if len(d.Elements) != want {
				t.Fatalf("elements %d, want %d", len(d.Elements), want)
			}
			assertDeliveredMappings(t, d)
			if mode == "deleted" && d.Elements[0].SnippetIndex != 1 {
				t.Fatal("deleted element retained")
			}
		})
	}
}

// dropProjected simulates a parser that drops or cannot locate delivered elements.
func dropProjected(
	mode string,
	decode func(context.Context, string) (retrieval.DeliveryProjection, error),
) func(context.Context, string) (retrieval.DeliveryProjection, error) {
	return func(ctx context.Context, body string) (retrieval.DeliveryProjection, error) {
		p, err := decode(ctx, body)
		switch mode {
		case "deleted":
			p.Elements = p.Elements[1:]
		case "uncertain":
			p.Elements, p.Uncertain = nil, true
		}
		return p, err
	}
}

func assertDeliveredMappings(t *testing.T, d retrieval.DeliveredText) {
	t.Helper()
	for _, el := range d.Elements {
		content := d.Text[el.Span.Start:el.Span.End]
		if el.Mapping.Text() != content || el.Mapping.Fragments()[0].Location.Reference.Artifact == "" {
			t.Fatalf("element %d mapping %q content %q", el.SnippetIndex, el.Mapping.Text(), content)
		}
	}
}
