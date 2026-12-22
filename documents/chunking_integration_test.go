package documents_test

import (
	"context"
	"encoding/xml"
	"errors"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/chunking"
	"github.com/skosovsky/ragy/documents"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lexical"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

type indexedMeta struct {
	Title      string `json:"title"`
	Tenant     string `json:"tenant"`
	Visibility string `json:"visibility"`
}

func TestChunkProjectionIndexAndRetainedResolution(t *testing.T) {
	for _, mode := range []string{"new revision", "deleted", "revoked"} {
		t.Run(mode, func(t *testing.T) {
			checkRetainedChunk(t, mode)
		})
	}
	t.Run("delivered quote", checkDeliveredQuote)
}

// checkDeliveredQuote resolves a quote from the decoded XML request of the same search.
func checkDeliveredQuote(t *testing.T) {
	// Arrange: r2 is the newer revision; the delivered chunk and quote belong to r1.
	fixture := newHydrationFixture(t)
	text := "Тариф А & Б. Исключение < 10 дней."
	fixture.host.payloads[fixture.r1] = retrieval.Document[payloadMeta]{ID: fixture.r1.Artifact, Content: text}
	fixture.host.payloads[fixture.r2] = retrieval.Document[payloadMeta]{
		ID:      fixture.r2.Artifact,
		Content: "Тариф В & Г.",
	}
	index := retainedChunkIndexSized(t, fixture, text, 256)
	results, err := index.Retrieve(t.Context(), retrieval.Query[struct{}]{
		Read: fixture.read, Text: "Исключение", Options: retrieval.RetrieveOptions{TopK: 1},
	})
	if err != nil || results.Len() != 1 {
		t.Fatalf("retrieval: %v", err)
	}
	doc := results.Documents()[0]
	location := doc.SourceMapping.Fragments()[0].Location
	report, err := retrieval.CheckDelivery(
		t.Context(),
		fixture.read,
		results,
		retrieval.DeliveryOptions[string, indexedMeta]{
			Required: map[string][]retrieval.DeliveryPart{"chunk": {{
				OriginalIndex: 0, Span: source.ByteSpan{End: len(doc.Content)}, Location: location,
			}}},
			Render: retrieval.ArtifactRenderOptions[indexedMeta]{
				Resource:  retrieval.RuneResource(1000),
				CloneMeta: func(m indexedMeta) (indexedMeta, error) { return m, nil },
			},
			Serialize: serializeQuoteXML,
			Decode:    decodeQuoteXML,
		},
	)
	if err != nil || report.Groups["chunk"].State != retrieval.DeliveryConfirmed ||
		!strings.Contains(report.Body, "А &amp; Б") || !strings.Contains(report.Body, "&lt; 10") {
		t.Fatalf("delivery: %v %+v", err, report)
	}
	excerpt := "А & Б. Исключение < 10"
	start := strings.Index(doc.Content, excerpt)
	// Act: verify the parsed host reference against decoded bytes and retained r1.
	verified, err := fixture.reader.VerifyQuotes(t.Context(), documents.QuoteRequest{
		Read:      fixture.read,
		Delivered: report.Delivered,
		Quotes: []documents.Quote{{
			Fragment: 0, Span: source.ByteSpan{Start: start, End: start + len(excerpt)}, Text: excerpt,
		}},
	})
	// Assert: the escaped wire offsets are not used, and r1 is not replaced by r2.
	if err != nil || len(verified.Results) != 1 || !verified.Results[0].Verified ||
		verified.Results[0].Location.Reference != fixture.r1 ||
		verified.Results[0].Original.Text() != excerpt ||
		verified.Results[0].Location.Span.Start != location.Span.Start+start {
		t.Fatalf("quote: %v %+v", err, verified)
	}
}

type quoteEnvelope struct {
	XMLName  xml.Name    `xml:"untrusted"`
	RenderID string      `xml:"render,attr"`
	Parts    []quotePart `xml:"part"`
}

type quotePart struct {
	Index   int    `xml:"index,attr"`
	Content string `xml:",chardata"`
}

func serializeQuoteXML(_ context.Context, id string, texts []string) (string, error) {
	message := quoteEnvelope{RenderID: id}
	for i, text := range texts {
		message.Parts = append(message.Parts, quotePart{Index: i, Content: text})
	}
	body, err := xml.Marshal(message)
	return string(body), err
}

func decodeQuoteXML(_ context.Context, body string) (retrieval.DeliveryProjection, error) {
	var message quoteEnvelope
	if err := xml.Unmarshal([]byte(body), &message); err != nil {
		return retrieval.DeliveryProjection{}, err
	}
	p := retrieval.DeliveryProjection{RenderID: message.RenderID}
	text := "[untrusted]\n"
	for _, part := range message.Parts {
		start := len(text)
		text += part.Content
		p.Elements = append(p.Elements, retrieval.DeliveryElement{
			SnippetIndex: part.Index, Span: source.ByteSpan{Start: start, End: len(text)},
		})
		text += "\n"
	}
	p.Text = text
	return p, nil
}

func checkRetainedChunk(t *testing.T, mode string) {
	t.Helper()
	// Arrange: real chunk projection/BM25/retained hydrator and host revision catalog.
	fixture := newHydrationFixture(t)
	text := "  Alpha beta. Gamma repeated.  "
	fixture.host.payloads[fixture.r1] = retrieval.Document[payloadMeta]{
		ID:      fixture.r1.Artifact,
		Content: text,
		Meta:    payloadMeta{"title": "old"},
	}
	fixture.host.payloads[fixture.r2] = retrieval.Document[payloadMeta]{
		ID:      fixture.r2.Artifact,
		Content: "latest text with unrelated offsets",
		Meta:    payloadMeta{"title": "new"},
	}
	index := retainedChunkIndex(t, fixture, text)
	var err error
	// Act: retrieve a chunk and resolve its supplied exact source location.
	results, err := index.Retrieve(
		t.Context(),
		retrieval.Query[struct{}]{
			Read:    fixture.read,
			Text:    "beta",
			Options: retrieval.RetrieveOptions{TopK: 1},
		},
	)
	if err != nil || results.Len() != 1 {
		t.Fatalf("retrieval: %v", err)
	}
	retrieved := results.Documents()[0]
	exact := retrieved.SourceMapping.Fragments()[0].Location
	resolved, err := fixture.reader.ResolveText(
		t.Context(),
		documents.TextResolveRequest{Read: fixture.read, Locations: []source.Locator{exact}},
	)
	// Assert: newer source content cannot replace the revision and coordinates.
	if err != nil || len(resolved) != 1 || resolved[0].Location.Reference != fixture.r1 ||
		resolved[0].Text.Text() != retrieved.Content ||
		retrieved.Content != text[exact.Span.Start:exact.Span.End] {
		t.Fatalf("resolution: %v %#v", err, resolved)
	}
	if mode == "new revision" {
		return
	}
	before := fixture.host.loadCalls
	if mode == "deleted" {
		delete(fixture.host.descriptors, fixture.r1)
	} else {
		*fixture.revoked = true
	}
	resolved, err = fixture.reader.ResolveText(
		t.Context(),
		documents.TextResolveRequest{Read: fixture.read, Locations: []source.Locator{exact}},
	)
	if !errors.Is(err, ragy.ErrUnavailable) || len(resolved) != 0 || fixture.host.loadCalls != before {
		t.Fatalf("unavailable retained quote: %v %#v", err, resolved)
	}
}

func retainedChunkIndex(t *testing.T, fixture hydrationFixture, text string) *lexical.BM25Index[indexedMeta] {
	t.Helper()
	return retainedChunkIndexSized(t, fixture, text, 8)
}

func retainedChunkIndexSized(
	t *testing.T,
	fixture hydrationFixture,
	text string,
	size int,
) *lexical.BM25Index[indexedMeta] {
	t.Helper()
	location := source.Locator{
		Reference: fixture.r1,
		Kind:      source.TextLocation,
		Span:      source.ByteSpan{Start: 0, End: len(text)},
	}
	mapping, err := source.OriginalText(location, text)
	if err != nil {
		t.Fatal(err)
	}
	splitter, err := chunking.NewRecursive[payloadMeta](size, 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	chunks, err := splitter.Split(
		t.Context(),
		retrieval.Document[payloadMeta]{
			ID:            fixture.r1.Artifact,
			Content:       text,
			Meta:          payloadMeta{"title": "old"},
			SourceMapping: mapping,
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	projected, err := chunking.ProjectDocuments(
		chunks,
		chunking.ProjectionConfig[struct{}, payloadMeta, indexedMeta]{
			Source:    chunking.SourceDescriptor[struct{}]{ID: fixture.r1.Artifact},
			IndexText: chunking.OriginalIndexText[payloadMeta],
			MetadataProjector: chunking.MetadataProjectorFunc[struct{}, payloadMeta, indexedMeta](
				func(_ chunking.SourceDescriptor[struct{}], c chunking.Chunk[payloadMeta], _ chunking.ChunkIdentity) (indexedMeta, error) {
					return indexedMeta{Title: c.Meta["title"], Tenant: "a", Visibility: "public"}, nil
				},
			),
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	docs := make([]retrieval.Document[indexedMeta], len(projected))
	for i, p := range projected {
		docs[i] = p.Document
	}
	fields := filter.NewSchema()
	if _, err = fields.String("tenant"); err != nil {
		t.Fatal(err)
	}
	if _, err = fields.String("visibility"); err != nil {
		t.Fatal(err)
	}
	if _, err = fields.String("title"); err != nil {
		t.Fatal(err)
	}
	schema, err := fields.Build()
	if err != nil {
		t.Fatal(err)
	}
	index, err := lexical.NewBM25Index(
		schema,
		lexical.Config[indexedMeta]{SearchFields: []string{"content"}},
		nil,
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	if err = index.Index(docs); err != nil {
		t.Fatal(err)
	}
	return index
}
