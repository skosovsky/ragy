package delivery

import (
	"context"
	"errors"
	"io"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

func fixture(t *testing.T, pair [2]string) (retrieval.ResultSet[metadata], map[string][]retrieval.DeliveryPart) {
	t.Helper()
	var docs []retrieval.Document[metadata]
	required := make(map[string][]retrieval.DeliveryPart)
	for i, text := range pair {
		kind := []string{"web", "scrape"}[i]
		span := source.ByteSpan{End: len(text)}
		loc := source.Locator{
			Reference: source.Reference{
				Namespace:         "local",
				Source:            "page",
				Revision:          "r1",
				Transformation:    "plain",
				AccessFingerprint: "public",
				Artifact:          kind,
				Representation:    "utf8",
			},
			Kind: source.TextLocation,
			Span: span,
		}
		mapping, err := source.OriginalText(loc, text)
		if err != nil {
			t.Fatal(err)
		}
		docs = append(
			docs,
			retrieval.Document[metadata]{
				ID:            "duplicate",
				Content:       text,
				Meta:          metadata{Page: "page", URI: kind + "://page"},
				SourceMapping: mapping,
			},
		)
		required["page"] = append(required["page"], retrieval.DeliveryPart{OriginalIndex: i, Span: span, Location: loc})
	}
	return retrieval.NewResultSet(docs, nil), required
}

func TestOneSearch(t *testing.T) {
	for _, pair := range [][2]string{{"Тариф А & Б", "Исключение < 10"}, {"Адрес ул. Мира", "Цена 150 ₽"}} {
		for _, mode := range []string{"page", "both", "fragment", "messages", "tight", "removed", "reordered", "foreign"} {
			t.Run(pair[0]+"/"+mode, func(t *testing.T) {
				checkRequest(t, pair, mode)
			})
		}
	}
}

func checkRequest(t *testing.T, pair [2]string, mode string) {
	t.Helper()
	// Arrange.
	rs, required := fixture(t, pair)
	if mode == "fragment" {
		parts := required["page"]
		required = map[string][]retrieval.DeliveryPart{"first": parts[:1], "second": parts[1:]}
	}
	if mode == "messages" {
		docs := rs.Documents()
		docs[0].Meta.URI = "message://thread/1"
		docs[1].Meta.URI = "message://thread/2"
		rs = retrieval.NewResultSet(docs, nil)
	}
	calls, received := 0, 0
	search := func(context.Context) (retrieval.ResultSet[metadata], error) { calls++; return rs, nil }
	var measured string
	o := options(required, mode == "page" || mode == "messages")
	o.Render.Resource.Measure = func(ctx context.Context, text string) (int64, error) {
		measured = text
		return int64(len([]rune(text))), ctx.Err()
	}
	adjust(mode, &o)
	sink := func(body io.Reader) error {
		received++
		data, err := io.ReadAll(body)
		if err != nil || string(data) != measured || !strings.Contains(measured, "<untrusted ") {
			t.Fatal("wire mismatch")
		}
		return nil
	}
	// Act.
	_, err := send(t.Context(), retrieval.UnrestrictedRead(), search, o, sink)
	// Assert.
	if calls != 1 {
		t.Fatal(calls)
	}
	if mode == "fragment" || mode == "messages" || mode == "both" {
		if err != nil || received != 1 {
			t.Fatal(received, err)
		}
	} else if err == nil || received != 0 {
		t.Fatal(received, err)
	}
}

func adjust(mode string, o *retrieval.DeliveryOptions[string, metadata]) {
	if mode == "tight" {
		o.Render.Resource.Limit = 80
	}
	o.Serialize = func(ctx context.Context, id string, texts []string) (string, error) {
		switch mode {
		case "removed":
			texts = texts[:1]
		case "reordered":
			texts[0], texts[1] = texts[1], texts[0]
		case "foreign":
			id = "previous"
		}
		return serializeXML(ctx, id, texts)
	}
}

func TestTrailingXMLRejected(t *testing.T) {
	// Arrange.
	body, err := serializeXML(t.Context(), "render", []string{"А & Б"})
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	_, err = decodeXML(t.Context(), body+"<extra/>")
	// Assert.
	if !errors.Is(err, ragy.ErrProtocol) {
		t.Fatal(err)
	}
}
