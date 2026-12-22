package documents

import (
	"context"
	"errors"
	"fmt"
	"unicode/utf8"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/internal/readfailure"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

// maxQuotes bounds one verification batch like other collection limits.
const maxQuotes = 1024

// Quote is one reference already parsed by the host. Fragment is the snippet
// ordinal serialized in the delivered request; Span addresses decoded bytes of
// that fragment's content, never the whole message or escaped wire offsets.
type Quote struct {
	Fragment int
	Span     source.ByteSpan
	Text     string
}

// QuoteRequest checks quotes against the decoded projection returned by
// retrieval.CheckDelivery for the same request. Read and Filters must be the
// binding and filters of that request; Read carries its publication.
type QuoteRequest struct {
	Read      access.Binding
	Filters   filter.Condition
	Delivered retrieval.DeliveredText
	Quotes    []Quote
}

// QuoteResult confirms only that Quote.Text is verbatim in the delivered
// request and in the authorized retained revision. It never judges the claim
// that cites it. Location and Original are set only when Verified.
type QuoteResult struct {
	Quote    Quote
	Verified bool
	Location source.Locator
	Original source.MappedText
}

// QuoteReport keeps request order. It is returned whole or not at all.
type QuoteReport struct {
	Results []QuoteResult
}

// VerifyQuotes rejects malformed quotes before any source I/O, matches each
// quote locally against its delivered fragment and exact original mapping, then
// re-authorizes all candidate locations in one ResolveText batch. Denial,
// revocation, cancellation or expiry, including during the last callback,
// returns an error and no results.
func (h *Hydrator[TAccess, TMeta]) VerifyQuotes(ctx context.Context, request QuoteRequest) (QuoteReport, error) {
	if h == nil {
		return QuoteReport{}, access.NonSkippable(ragy.ErrInvalidArgument)
	}
	captured := request
	captured.Quotes = append([]Quote(nil), request.Quotes...)
	captured.Delivered.Elements = append([]retrieval.DeliveredElement(nil), request.Delivered.Elements...)
	if err := captured.Read.Check(ctx); err != nil {
		return QuoteReport{}, err
	}
	report, err := h.verifyQuotes(ctx, captured)
	if err = readfailure.Check(ctx, captured.Read, err); err != nil {
		return QuoteReport{}, access.NonSkippable(err)
	}
	return report, nil
}

func (h *Hydrator[TAccess, TMeta]) verifyQuotes(ctx context.Context, request QuoteRequest) (QuoteReport, error) {
	if len(request.Quotes) > maxQuotes {
		return QuoteReport{}, fmt.Errorf("%w: too many quotes", ragy.ErrInvalidArgument)
	}
	for _, q := range request.Quotes {
		if q.Fragment < 0 || q.Span.Start < 0 || q.Span.End <= q.Span.Start ||
			len(q.Text) != q.Span.End-q.Span.Start || !utf8.ValidString(q.Text) {
			return QuoteReport{}, fmt.Errorf("%w: quote range", ragy.ErrInvalidArgument)
		}
	}
	results := make([]QuoteResult, len(request.Quotes))
	candidates := make([]*source.Locator, len(request.Quotes))
	var locations []source.Locator
	fragments := deliveredFragments(request.Delivered)
	for i, q := range request.Quotes {
		results[i].Quote = q
		if location, ok := deliveredLocation(fragments[q.Fragment], q); ok {
			candidates[i] = &location
			locations = append(locations, location)
		}
	}
	if len(locations) == 0 {
		return QuoteReport{Results: results}, nil
	}
	resolved, err := h.ResolveText(ctx, TextResolveRequest{
		Read: request.Read, Locations: locations, Filters: request.Filters,
	})
	if errors.Is(err, errRetainedText) {
		// The quote was valid; the retained revision no longer holds its bytes.
		// A read failure observed while resolving keeps its cause.
		damaged := fmt.Errorf("%w: retained quote text", ragy.ErrProtocol)
		return QuoteReport{}, readfailure.Join(readfailure.Gate(err), damaged)
	}
	if err != nil {
		return QuoteReport{}, err
	}
	originals := make(map[source.Locator]source.MappedText, len(resolved))
	for _, r := range resolved {
		originals[r.Location] = r.Text
	}
	for i, candidate := range candidates {
		if candidate == nil {
			continue
		}
		original, exists := originals[*candidate]
		if exists && original.Text() == results[i].Quote.Text {
			results[i].Verified, results[i].Location, results[i].Original = true, *candidate, original
		}
	}
	return QuoteReport{Results: results}, nil
}

// deliveredFragments validates each delivered element once and indexes its
// mapping by snippet. An element without an exact mapping of its own bytes, or
// a repeated snippet, cannot confirm a quote.
func deliveredFragments(delivered retrieval.DeliveredText) map[int]source.MappedText {
	fragments := make(map[int]source.MappedText, len(delivered.Elements))
	for _, el := range delivered.Elements {
		var usable source.MappedText
		if _, repeated := fragments[el.SnippetIndex]; !repeated && el.Span.Start >= 0 &&
			el.Span.Start < el.Span.End && el.Span.End <= len(delivered.Text) &&
			el.Mapping.Text() == delivered.Text[el.Span.Start:el.Span.End] {
			// A whole-range slice is a validated owned copy, so later slices do not rescan it.
			if whole, err := el.Mapping.Slice(source.ByteSpan{Start: 0, End: len(el.Mapping.Text())}); err == nil {
				usable = whole
			}
		}
		fragments[el.SnippetIndex] = usable
	}
	return fragments
}

// deliveredLocation returns the single exact original location of a quote
// whose bytes equal its delivered fragment content at the quoted range.
func deliveredLocation(fragment source.MappedText, q Quote) (source.Locator, bool) {
	var none source.Locator
	sliced, err := fragment.Slice(q.Span)
	if err != nil || sliced.Text() != q.Text {
		return none, false
	}
	parts := sliced.Fragments()
	if len(parts) != 1 || parts[0].Precision != source.ExactPrecision ||
		parts[0].Origin != source.OriginalContent || parts[0].Location.Kind != source.TextLocation {
		return none, false
	}
	return parts[0].Location, true
}
