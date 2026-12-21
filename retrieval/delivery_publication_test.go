package retrieval_test

import (
	"errors"
	"testing"

	"github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

func TestDeliveryMixed(t *testing.T) {
	for _, tc := range []string{"valid-unknown", "wrong-revision", "wrong-offset"} {
		t.Run(tc, func(t *testing.T) {
			checkMixedCase(t, tc)
		})
	}
}

func checkMixedCase(t *testing.T, tc string) {
	t.Helper()
	// Arrange. Require AB of r1, first character support-only.
	rs, o := deliveryFixture(t, "В")
	doc := rs.Documents()[0]
	loc := o.Required["p"][0].Location
	loc.Span = source.ByteSpan{End: 2}
	first, err := source.SupportedOriginalText("A", []source.Locator{loc})
	if err != nil {
		t.Fatal(err)
	}
	suffix := loc
	suffix.Span = source.ByteSpan{Start: 1, End: 2}
	if tc == "wrong-revision" {
		suffix.Reference.Revision = "r2"
	}
	if tc == "wrong-offset" {
		suffix.Span = source.ByteSpan{Start: 2, End: 3}
	}
	second, err := source.OriginalText(suffix, "ABB")
	if err != nil {
		t.Fatal(err)
	}
	doc.SourceMapping, err = source.JoinMapped("", first, second)
	if err != nil {
		t.Fatal(err)
	}
	doc.Content = doc.SourceMapping.Text()
	o.Required["p"] = []retrieval.DeliveryPart{{OriginalIndex: 0, Span: loc.Span, Location: loc}}
	// Act.
	out, err := retrieval.CheckDelivery(
		t.Context(),
		retrieval.UnrestrictedRead(),
		retrieval.NewResultSet([]retrieval.Document[deliveryMeta]{doc}, nil),
		o,
	)
	// Assert.
	if tc == "valid-unknown" {
		if err != nil || out.Groups["p"].State != retrieval.DeliveryUnknown {
			t.Fatal(err, out.Groups)
		}
	} else if !errors.Is(err, ragy.ErrInvalidArgument) || out.Body != "" || out.Groups != nil {
		t.Fatalf(
			"conflict not rejected: err=%v group=%v body bytes=%d",
			err,
			out.Groups["p"].State,
			len(out.Body),
		)
	}
}

func TestDeliveryPublication(t *testing.T) {
	for _, kind := range []string{"r1", "r2", "empty", "access", "projection", "unbound"} {
		t.Run(kind, func(t *testing.T) {
			checkPublicationCase(t, kind)
		})
	}
}

func checkPublicationCase(t *testing.T, kind string) {
	t.Helper()
	// Arrange.
	rs, o := deliveryFixture(t, "В")
	o.Render.DedupKey = nil
	var targets []access.TargetRevision
	if kind != "empty" {
		for _, part := range o.Required["p"] {
			ref := part.Location.Reference
			targets = append(
				targets,
				access.TargetRevision{
					Target:            "search",
					Namespace:         ref.Namespace,
					Source:            ref.Source,
					Revision:          ref.Revision,
					Transformation:    ref.Transformation,
					AccessFingerprint: ref.AccessFingerprint,
				},
			)
		}
	}
	switch kind {
	case "r2":
		targets[0].Revision = "r2"
	case "access":
		targets[0].AccessFingerprint = "wrong"
	case "projection":
		o.Render.Mapping = func(d retrieval.Document[deliveryMeta]) (source.MappedText, error) {
			loc := d.SourceMapping.Fragments()[0].Location
			loc.Reference.Revision = "foreign"
			return source.OriginalText(loc, d.Content)
		}
	case "unbound":
		docs := rs.Documents()
		docs[1].SourceMapping = source.MappedText{}
		rs = retrieval.NewResultSet(docs, nil)
	}
	pub, err := access.PinPublication("p", targets)
	if err != nil {
		t.Fatal(err)
	}
	read, err := access.UnrestrictedAt(pub)
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	out, err := retrieval.CheckDelivery(t.Context(), read, rs, o)
	// Assert.
	if kind == "r1" {
		if err != nil || out.Groups["p"].State != retrieval.DeliveryConfirmed {
			t.Fatal(err, out.Groups)
		}
		return
	}
	if !access.IsProtectionFailure(err) || out.Body != "" || out.Groups != nil {
		t.Fatalf("r1 confirmed in incompatible pinned inventory: err=%v, bytes=%d", err, len(out.Body))
	}
}

func TestDeliveryOtherSelected(t *testing.T) {
	// Arrange. The mandatory part belongs to p, the second selected input does not.
	rs, o := deliveryFixture(t, "В")
	o.Render.DedupKey = nil
	o.Required["p"] = o.Required["p"][:1]
	ref := o.Required["p"][0].Location.Reference
	pub, err := access.PinPublication(
		"p",
		[]access.TargetRevision{
			{
				Target:            "search",
				Namespace:         ref.Namespace,
				Source:            ref.Source,
				Revision:          ref.Revision,
				Transformation:    ref.Transformation,
				AccessFingerprint: ref.AccessFingerprint,
			},
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	read, err := access.UnrestrictedAt(pub)
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	out, err := retrieval.CheckDelivery(t.Context(), read, rs, o)
	// Assert.
	if !access.IsProtectionFailure(err) || out.Body != "" || out.Groups != nil {
		t.Fatalf("confirmed with second selected r1 input outside inventory: err=%v bytes=%d", err, len(out.Body))
	}
}
