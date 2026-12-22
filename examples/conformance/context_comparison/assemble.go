package main

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

const (
	neighborCount = 1
	parentLimit   = 2
	requestBytes  = 1800
)

// expansion selects how much retained text accompanies a found chunk.
type expansion string

const (
	expandNone      expansion = "none"
	expandNeighbors expansion = "neighbors"
	expandParent    expansion = "parent"
)

// hit is a found chunk. Search supplies its identity, never its delivered text.
type hit struct {
	Document string `json:"document_id"`
	Chunk    int    `json:"chunk"`
}

// window is a delivered interval of one retained revision.
type window struct {
	Document string          `json:"document_id"`
	Span     source.ByteSpan `json:"span"`
}

// partKey addresses a whole window or, with an ID, one mandatory part.
type partKey struct {
	window int
	id     string
}

type assembled struct {
	windows []window
	missing []string
	skipped int
	lookups int
	checks  int
	report  retrieval.DeliveryReport[partKey]
}

// assembler builds one request within the byte limit.
type assembler struct {
	host  *host
	read  access.Binding
	parts []rentalPart
	texts map[string]string
}

// assemble re-reads every source of the hits under the current binding, then
// adds hits in rank order. A denied or absent source is reported and skipped.
// Any other failure returns no windows.
func (a assembler) assemble(ctx context.Context, hits []hit, mode expansion) (assembled, error) {
	var out assembled
	sources := []string{}
	a.texts = map[string]string{}
	for _, h := range hits {
		if slices.Contains(sources, h.Document) {
			continue
		}
		sources = append(sources, h.Document)
		out.lookups++
		text, available, err := a.lookup(ctx, h.Document)
		if err != nil {
			return assembled{}, err
		}
		if !available {
			out.missing = append(out.missing, h.Document)
			continue
		}
		a.texts[h.Document] = text
	}
	for _, h := range hits {
		text, available := a.texts[h.Document]
		if !available {
			continue
		}
		own, wide := a.spans(h, mode, slices.Index(sources, h.Document), len(text))
		added, err := a.add(ctx, &out, window{Document: h.Document, Span: wide})
		if err == nil && !added && own != wide {
			added, err = a.add(ctx, &out, window{Document: h.Document, Span: own})
		}
		if err != nil {
			return assembled{}, err
		}
		if !added {
			out.skipped++
		}
	}
	if err := a.read.Check(ctx); err != nil {
		return assembled{}, err
	}
	return out, nil
}

func (a assembler) lookup(ctx context.Context, id string) (string, bool, error) {
	found, err := a.host.reader.Lookup(ctx, source.LookupRequest{
		Read: a.read, References: []source.Reference{a.host.store[id].reference},
	})
	if err == nil {
		return found[0].Payload.Content, true, nil
	}
	// Revocation, expiry and cancellation stop the request. Only a refusal of
	// this one source under a still valid binding lets the others continue.
	if gate := a.read.Check(ctx); gate != nil {
		return "", false, gate
	}
	if errors.Is(err, ragy.ErrUnavailable) {
		return "", false, nil
	}
	return "", false, err
}

// spans returns the found chunk and its expanded range.
func (a assembler) spans(h hit, mode expansion, sourceRank, size int) (source.ByteSpan, source.ByteSpan) {
	chunks := a.host.chunks[h.Document]
	own := chunks[h.Chunk].InputSpan
	switch mode {
	case expandNeighbors:
		first, last := max(0, h.Chunk-neighborCount), min(len(chunks)-1, h.Chunk+neighborCount)
		return own, source.ByteSpan{Start: chunks[first].InputSpan.Start, End: chunks[last].InputSpan.End}
	case expandParent:
		if sourceRank < parentLimit {
			return own, source.ByteSpan{Start: 0, End: size}
		}
	case expandNone:
	}
	return own, own
}

// add keeps the candidate only when the complete request with it is delivered.
func (a assembler) add(ctx context.Context, out *assembled, candidate window) (bool, error) {
	windows := merge(out.windows, candidate)
	if slices.Equal(windows, out.windows) {
		return true, nil
	}
	out.checks++
	report, err := a.deliver(ctx, windows)
	if errors.Is(err, retrieval.ErrArtifactLimit) {
		return false, a.read.Check(ctx)
	}
	if err != nil {
		return false, err
	}
	for i := range windows {
		if report.Groups[partKey{window: i}].State != retrieval.DeliveryConfirmed {
			return false, nil
		}
	}
	out.windows, out.report = windows, report
	return true, nil
}

// merge joins ranges of one document that overlap or touch. The result keeps
// the rank of the first joined window and never repeats a byte.
func merge(windows []window, next window) []window {
	out := []window{}
	at := -1
	for _, w := range windows {
		if w.Document != next.Document || w.Span.End < next.Span.Start || next.Span.End < w.Span.Start {
			out = append(out, w)
			continue
		}
		next.Span.Start = min(next.Span.Start, w.Span.Start)
		next.Span.End = max(next.Span.End, w.Span.End)
		if at < 0 {
			at = len(out)
		}
	}
	if at < 0 {
		return append(out, next)
	}
	return slices.Insert(out, at, next)
}

func (a assembler) deliver(ctx context.Context, windows []window) (retrieval.DeliveryReport[partKey], error) {
	var none retrieval.DeliveryReport[partKey]
	docs := make([]retrieval.Document[chunkMeta], len(windows))
	required := map[partKey][]retrieval.DeliveryPart{}
	for i, w := range windows {
		stored := a.host.store[w.Document]
		mapping, err := source.OriginalText(stored.location(w.Span), a.texts[w.Document])
		if err != nil {
			return none, err
		}
		text := mapping.Text()
		docs[i] = retrieval.Document[chunkMeta]{
			ID: fmt.Sprintf("%s:%d-%d", w.Document, w.Span.Start, w.Span.End), Content: text,
			SourceMapping: mapping, SourceSupports: mapping.Supports(),
			Meta: chunkMeta{Scope: stored.scope, Document: w.Document},
		}
		required[partKey{window: i}] = deliveryPart(i, w, stored, source.ByteSpan{Start: 0, End: len(text)})
		for _, p := range a.parts {
			if start := strings.Index(text, p.Excerpt); p.Document == w.Document && start >= 0 {
				span := source.ByteSpan{Start: start, End: start + len(p.Excerpt)}
				required[partKey{window: i, id: p.ID}] = deliveryPart(i, w, stored, span)
			}
		}
	}
	return retrieval.CheckDelivery(ctx, a.read,
		retrieval.NewResultSet(docs, retrieval.DocumentIDResolver[chunkMeta]{}),
		retrieval.DeliveryOptions[partKey, chunkMeta]{
			Required: required, Render: renderOptions(), Serialize: serialize, Decode: decode,
		})
}

func deliveryPart(index int, w window, stored retained, span source.ByteSpan) []retrieval.DeliveryPart {
	original := source.ByteSpan{Start: w.Span.Start + span.Start, End: w.Span.Start + span.End}
	return []retrieval.DeliveryPart{{OriginalIndex: index, Span: span, Location: stored.location(original)}}
}
