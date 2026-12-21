package retrieval_test

import (
	"context"
	"encoding/json"
	"errors"
	"html"
	"maps"
	"testing"
	"time"

	"github.com/skosovsky/ragy/access"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

type testProjection struct {
	ID    string   `json:"id"`
	Text  string   `json:"text"`
	Spans [][2]int `json:"spans"`
}

type deliveryMeta map[string]string

func deliveryFixture(
	t *testing.T,
	second string,
) (retrieval.ResultSet[deliveryMeta], retrieval.DeliveryOptions[string, deliveryMeta]) {
	t.Helper()
	var docs []retrieval.Document[deliveryMeta]
	parts := make([]retrieval.DeliveryPart, 0, 2)
	for i, text := range []string{"А & Б", second} {
		id := []string{"rate", "except"}[i]
		loc := artifactLocation(id)
		loc.Span = source.ByteSpan{End: len(text)}
		mapped, err := source.OriginalText(loc, text)
		if err != nil {
			t.Fatal(err)
		}
		docs = append(
			docs,
			retrieval.Document[deliveryMeta]{
				ID:            id,
				Content:       text,
				SourceMapping: mapped,
				Meta:          deliveryMeta{"page": "p"},
			},
		)
		parts = append(parts, retrieval.DeliveryPart{OriginalIndex: i, Span: loc.Span, Location: loc})
	}
	return retrieval.NewResultSet(docs, nil), retrieval.DeliveryOptions[string, deliveryMeta]{
		Required: map[string][]retrieval.DeliveryPart{"p": parts},
		Render: retrieval.ArtifactRenderOptions[deliveryMeta]{
			Resource:  retrieval.RuneResource(1000),
			CloneMeta: func(m deliveryMeta) (deliveryMeta, error) { return maps.Clone(m), nil },
			DedupKey:  func(retrieval.Document[deliveryMeta]) string { return "constant" },
		},
		Serialize: func(_ context.Context, id string, texts []string) (string, error) {
			projection := testProjection{ID: id}
			for _, text := range texts {
				projection.Spans = append(
					projection.Spans,
					[2]int{len(projection.Text), len(projection.Text) + len(text)},
				)
				projection.Text += text
			}
			wire, err := json.Marshal(projection)
			return string(wire), err
		},
		Decode: func(_ context.Context, body string) (retrieval.DeliveryProjection, error) {
			var decoded testProjection
			err := json.Unmarshal([]byte(body), &decoded)
			p := retrieval.DeliveryProjection{RenderID: decoded.ID, Text: decoded.Text}
			for i, pair := range decoded.Spans {
				p.Elements = append(
					p.Elements,
					retrieval.DeliveryElement{SnippetIndex: i, Span: source.ByteSpan{Start: pair[0], End: pair[1]}},
				)
			}
			return p, err
		},
	}
}

func TestDeliveryCollision(t *testing.T) {
	// Arrange.
	rs, o := deliveryFixture(t, "В")
	read := retrieval.UnrestrictedRead()
	// Act.
	artifact, err := (retrieval.DefaultArtifactRenderer[deliveryMeta]{}).Render(t.Context(), read, rs, o.Render)
	result, checkErr := retrieval.CheckDelivery(t.Context(), read, rs, o)
	// Assert.
	if err != nil || checkErr != nil || artifact.Resource.Packing != retrieval.ArtifactPackingComplete ||
		len(artifact.Snippets) != 1 {
		t.Fatal(artifact, err, checkErr)
	}
	contributors := artifact.Snippets[0].Contributors
	if len(contributors) != 1 || contributors[0].InputIndex != 0 || !contributors[0].FullDocument {
		t.Fatal(contributors)
	}
	g := result.Groups["p"]
	if g.State != retrieval.DeliveryMissing || len(g.Parts) != 2 || g.Parts[0] != retrieval.DeliveryConfirmed ||
		g.Parts[1] != retrieval.DeliveryMissing {
		t.Fatal(g)
	}
}

func TestDeliveryEscapedFormatFails(t *testing.T) {
	// Arrange.
	rs, o := deliveryFixture(t, "В")
	o.Render.FormatSnippet = func(s retrieval.ContextSnippet[deliveryMeta]) (retrieval.FormattedSnippet, error) {
		escaped := html.EscapeString(s.Content)
		return retrieval.FormattedSnippet{Text: escaped, ContentSpan: source.ByteSpan{End: len(escaped)}}, nil
	}
	// Act.
	a, err := (retrieval.DefaultArtifactRenderer[deliveryMeta]{}).Render(
		t.Context(),
		retrieval.UnrestrictedRead(),
		rs,
		o.Render,
	)
	// Assert.
	if !errors.Is(err, ragy.ErrProtocol) || len(a.Snippets) != 0 {
		t.Fatal(a, err)
	}
}

func TestDeliveryIndependentPrecision(t *testing.T) {
	for _, derived := range []int{-1, 0, 1} {
		// Arrange.
		rs, o := deliveryFixture(t, "А & Б")
		docs := rs.Documents()
		if derived >= 0 {
			loc := o.Required["p"][derived].Location
			m, err := source.DerivedText(docs[derived].Content, []source.Locator{loc})
			if err != nil {
				t.Fatal(err)
			}
			docs[derived].SourceMapping = m
		}
		// Act.
		r, err := retrieval.CheckDelivery(
			t.Context(),
			retrieval.UnrestrictedRead(),
			retrieval.NewResultSet(docs, nil),
			o,
		)
		// Assert.
		if err != nil {
			t.Fatal(err)
		}
		got := r.Groups["p"]
		if len(got.Parts) != 2 {
			t.Fatal(got)
		}
		for i, state := range got.Parts {
			want := retrieval.DeliveryConfirmed
			if i == derived {
				want = retrieval.DeliveryUnknown
			}
			if state != want {
				t.Fatal(derived, i, state, want)
			}
		}
	}
}

func TestDeliveryLostProof(t *testing.T) {
	for _, tc := range []string{"identity", "support", "rewrite", "drop", "reorder", "wrong-id", "overlap", "split-rune", "other-text", "other-revision", "wrong-index", "bad-selection", "tight"} {
		t.Run(tc, func(t *testing.T) {
			checkLostProof(t, tc)
		})
	}
}

func checkLostProof(t *testing.T, tc string) {
	t.Helper()
	// Arrange.
	rs, o := deliveryFixture(t, "В")
	o.Render.DedupKey = nil
	want := retrieval.DeliveryUnknown
	var cause error
	decode := o.Decode
	switch tc {
	case "identity":
		o.Render.Snippet = func(d retrieval.Document[deliveryMeta]) string { return d.Content }
	case "support":
		docs := rs.Documents()
		docs[1].SourceMapping = source.MappedText{}
		docs[1].SourceSupports = []source.Locator{o.Required["p"][1].Location}
		rs = retrieval.NewResultSet(docs, nil)
	case "other-revision":
		o.Required["p"][0].Location.Reference.Revision = "r2"
		cause = ragy.ErrInvalidArgument
	case "wrong-index":
		o.Required["p"][0].OriginalIndex = 2
		cause = ragy.ErrInvalidArgument
	case "bad-selection":
		o.Select = func(context.Context, []retrieval.Document[deliveryMeta]) ([]int, error) { return []int{1, 1}, nil }
		cause = ragy.ErrInvalidArgument
	case "tight":
		o.Render.Resource.Limit = 55
		cause = retrieval.ErrArtifactLimit
	default:
		cause = ragy.ErrProtocol
		if tc == "rewrite" {
			cause = nil
		}
		if tc == "drop" {
			cause = nil
			want = retrieval.DeliveryMissing
		}
		o.Decode = func(ctx context.Context, wire string) (retrieval.DeliveryProjection, error) {
			p, err := decode(ctx, wire)
			if err != nil {
				return p, err
			}
			alterProjection(tc, &p)
			return p, nil
		}
	}
	// Act.
	got, err := retrieval.CheckDelivery(t.Context(), retrieval.UnrestrictedRead(), rs, o)
	// Assert.
	if !errors.Is(err, cause) {
		t.Fatal(err, cause)
	}
	if cause != nil {
		if got.Body != "" || got.Groups != nil {
			t.Fatal("leaked report")
		}
	} else if got.Groups["p"].State != want {
		t.Fatal(got.Groups)
	}
}

func alterProjection(tc string, p *retrieval.DeliveryProjection) {
	switch tc {
	case "rewrite":
		p.Uncertain = true
		p.Elements = nil
	case "drop":
		p.Elements = p.Elements[:1]
	case "reorder":
		p.Elements[0], p.Elements[1] = p.Elements[1], p.Elements[0]
	case "wrong-id":
		p.RenderID = "other"
	case "overlap":
		p.Elements[1].Span.Start = 0
	case "split-rune":
		p.Elements[0].Span.Start = 1
	case "other-text":
		p.Text = "Б" + p.Text[len("А"):]
	}
}

func TestDeliveryFinalAuthority(t *testing.T) {
	for _, scenario := range []string{"expire", "revoke", "cancel", "both"} {
		t.Run(scenario, func(t *testing.T) {
			// Arrange. Arm the authority only after decoding the exact final body.
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			rs, o := deliveryFixture(t, "В")
			o.Render.DedupKey = nil
			clock := &cacheClock{instant: time.Unix(100, 0)}
			armed, entered := false, false
			read := finalGateBinding(
				t,
				cacheSchema(t),
				clock,
				access.AuthorityFunc(func(context.Context, access.Snapshot) error {
					if !armed {
						return nil
					}
					entered = true
					return interruptRead(scenario, clock, cancel)
				}),
			)
			decode := o.Decode
			o.Decode = func(ctx context.Context, wire string) (retrieval.DeliveryProjection, error) {
				p, err := decode(ctx, wire)
				armed = true
				return p, err
			}
			// Act.
			result, err := retrieval.CheckDelivery(ctx, read, rs, o)
			// Assert.
			if !entered || !access.IsProtectionFailure(err) || result.Body != "" || result.Groups != nil ||
				result.Used != 0 {
				t.Fatal("final delivery not protected", err)
			}
		})
	}
}

func TestDeliverySubrangeAndSelection(t *testing.T) {
	// Arrange. One Cyrillic letter, inside the first document.
	rs, o := deliveryFixture(t, "В")
	o.Required["p"][0].Span = source.ByteSpan{Start: 5, End: 7}
	o.Required["p"][0].Location.Span = o.Required["p"][0].Span
	o.Select = func(context.Context, []retrieval.Document[deliveryMeta]) ([]int, error) {
		// Changes made after capture must not erase the original requirement.
		delete(o.Required, "p")
		return []int{1, 0}, nil
	}
	// Act. Constant key now retains only the second original document.
	report, err := retrieval.CheckDelivery(t.Context(), retrieval.UnrestrictedRead(), rs, o)
	// Assert.
	if err != nil {
		t.Fatal(err)
	}
	g := report.Groups["p"]
	if g.State != retrieval.DeliveryMissing || len(g.Parts) != 2 || g.Parts[0] != retrieval.DeliveryMissing ||
		g.Parts[1] != retrieval.DeliveryConfirmed {
		t.Fatal(g)
	}
}
