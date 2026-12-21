package retrieval_test

import (
	"context"
	"testing"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

func TestDeliveryUnselected(t *testing.T) {
	// Arrange. Two real documents with authorized references. Corrupt the optional document's content after mapping.
	rs, o := deliveryFixture(t, "В")
	docs := rs.Documents()
	docs[1].Content = "Б"
	bad := retrieval.ValidateDocument(docs[1])
	if bad == nil {
		t.Fatal("invalid counterexample")
	}
	rs = retrieval.NewResultSet(docs, nil)
	o.Required["p"] = o.Required["p"][:1]
	o.Select = func(context.Context, []retrieval.Document[deliveryMeta]) ([]int, error) {
		return []int{0}, nil
	}
	// Act.
	out, err := retrieval.CheckDelivery(t.Context(), retrieval.UnrestrictedRead(), rs, o)
	// Assert.
	if err == nil || out.Body != "" || out.Groups != nil {
		t.Fatalf("validation=%v err=%v bodySize=%d state=%v", bad, err, len(out.Body), out.Groups["p"].State)
	}
}
func TestDeliveryPinnedProjection(t *testing.T) {
	// Arrange. The second projection has a foreign revision and the default fixture will drop it by dedup.
	rs, o := deliveryFixture(t, "В")
	var targets []access.TargetRevision
	for _, part := range o.Required["p"] {
		r := part.Location.Reference
		targets = append(
			targets,
			access.TargetRevision{
				Target:            "search",
				Namespace:         r.Namespace,
				Source:            r.Source,
				Revision:          r.Revision,
				Transformation:    r.Transformation,
				AccessFingerprint: r.AccessFingerprint,
			},
		)
	}
	pub, err := access.PinPublication("pin", targets)
	if err != nil {
		t.Fatal(err)
	}
	read, err := access.UnrestrictedAt(pub)
	if err != nil {
		t.Fatal(err)
	}
	foreign := 0
	o.Render.Mapping = func(doc retrieval.Document[deliveryMeta]) (source.MappedText, error) {
		loc := doc.SourceMapping.Fragments()[0].Location
		if doc.ID == "except" {
			loc.Reference.Revision = "other"
			foreign++
		}
		return source.OriginalText(loc, doc.Content)
	}
	calls := 0
	ser := o.Serialize
	o.Serialize = func(ctx context.Context, id string, s []string) (string, error) { calls++; return ser(ctx, id, s) }
	// Act.
	out, err := retrieval.CheckDelivery(t.Context(), read, rs, o)
	// Assert.
	if foreign != 1 || !access.IsProtectionFailure(err) || out.Body != "" || out.Groups != nil || calls != 0 {
		t.Fatalf(
			"foreign=%d err=%v bodySize=%d state=%v serializeCalls=%d",
			foreign,
			err,
			len(out.Body),
			out.Groups["p"].State,
			calls,
		)
	}
}

func TestDeliverySourceOverlap(t *testing.T) {
	for _, text := range []string{"БВ", "ГВ"} {
		t.Run(text, func(t *testing.T) {
			checkOverlap(t, text)
		})
	}
}

func checkOverlap(t *testing.T, text string) {
	t.Helper()
	// Arrange. Same reference with intervals [0,4) and [2,6).
	rs, o := deliveryFixture(t, text)
	o.Render.DedupKey = nil
	docs := rs.Documents()
	for i, content := range []string{"АБ", text} {
		loc := artifactLocation("one")
		loc.Span = source.ByteSpan{Start: 2 * i, End: 2*i + len(content)}
		retained := content
		if i == 1 {
			retained = "А" + content
		}
		mapped, err := source.OriginalText(loc, retained)
		if err != nil {
			t.Fatal(err)
		}
		docs[i].Content = content
		docs[i].SourceMapping = mapped
		o.Required["p"][i] = retrieval.DeliveryPart{
			OriginalIndex: i,
			Span:          source.ByteSpan{End: len(content)},
			Location:      loc,
		}
	}
	// Act.
	report, err := retrieval.CheckDelivery(
		t.Context(),
		retrieval.UnrestrictedRead(),
		retrieval.NewResultSet(docs, nil),
		o,
	)
	// Assert.
	if text == "БВ" {
		if err != nil || report.Groups["p"].State != retrieval.DeliveryConfirmed {
			t.Fatal(report.Groups, err)
		}
	} else if err == nil || report.Body != "" || report.Groups != nil {
		t.Fatal("inconsistent source")
	}
}
