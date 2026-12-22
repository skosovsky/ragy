package main

import (
	"context"
	"encoding/json"
	"errors"
	"strings"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/documents"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

const (
	untrusted  = "UNTRUSTED SOURCE DATA"
	maxWindows = searchTopK
)

// request is the complete body that the host would send to a model.
type request struct {
	Label   string   `json:"label"`
	Render  string   `json:"render"`
	Sources []string `json:"sources"`
}

func serialize(ctx context.Context, id string, texts []string) (string, error) {
	body, err := json.Marshal(request{Label: untrusted, Render: id, Sources: texts})
	return string(body), errors.Join(err, ctx.Err())
}

func decode(ctx context.Context, body string) (retrieval.DeliveryProjection, error) {
	var r request
	var p retrieval.DeliveryProjection
	if strict([]byte(body), &r) != nil || r.Label != untrusted {
		return p, ragy.ErrProtocol
	}
	var text strings.Builder
	for i, s := range r.Sources {
		start := text.Len()
		text.WriteString(s)
		span := source.ByteSpan{Start: start, End: text.Len()}
		p.Elements = append(p.Elements, retrieval.DeliveryElement{SnippetIndex: i, Span: span})
		text.WriteByte('\n')
	}
	p.RenderID, p.Text = r.Render, text.String()
	return p, ctx.Err()
}

func renderOptions() retrieval.ArtifactRenderOptions[chunkMeta] {
	return retrieval.ArtifactRenderOptions[chunkMeta]{
		CloneMeta:             cloneMeta,
		UntrustedDataBoundary: untrusted,
		Resource: retrieval.ArtifactResource{
			Limit: requestBytes, Unit: "utf8-bytes", Profile: "rental-request/v1",
			MaxCandidates: maxWindows, MaxMeasurements: maxWindows + 1, MaxOutputBytes: requestBytes,
			Measure: func(ctx context.Context, s string) (int64, error) { return int64(len(s)), ctx.Err() },
		},
		Provenance: func(d retrieval.Document[chunkMeta]) retrieval.Provenance {
			return retrieval.Provenance{SourceID: d.Meta.Document, Label: d.ID}
		},
	}
}

// verify quotes every delivered window and every confirmed part from the decoded
// request and compares them with the retained revision. It returns the number of
// quotes that did not match.
func verify(ctx context.Context, h *host, read access.Binding, a assembled, parts []rentalPart) (int, error) {
	var quotes []documents.Quote
	for i, w := range a.windows {
		text := h.store[w.Document].text[w.Span.Start:w.Span.End]
		quotes = append(quotes, quote(i, 0, text))
		for _, p := range parts {
			if a.report.Groups[partKey{window: i, id: p.ID}].State == retrieval.DeliveryConfirmed {
				quotes = append(quotes, quote(i, strings.Index(text, p.Excerpt), p.Excerpt))
			}
		}
	}
	if len(quotes) == 0 {
		return 0, read.Check(ctx)
	}
	checked, err := h.reader.VerifyQuotes(ctx, documents.QuoteRequest{
		Read: read, Delivered: a.report.Delivered, Quotes: quotes,
	})
	if err != nil {
		return 0, err
	}
	failed := 0
	for _, r := range checked.Results {
		if !r.Verified {
			failed++
		}
	}
	return failed, nil
}

func quote(fragment, start int, text string) documents.Quote {
	return documents.Quote{
		Fragment: fragment, Span: source.ByteSpan{Start: start, End: start + len(text)}, Text: text,
	}
}
