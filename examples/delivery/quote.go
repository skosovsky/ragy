package delivery

import (
	"context"
	"errors"
	"regexp"
	"strconv"
	"strings"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/documents"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

// The host owns its citation syntax: «quote»{fragment:start-end}, where the byte
// range addresses the decoded content of that fragment, not the whole message.
var citation = regexp.MustCompile(`«([^»]*)»\{(\d+):(\d+)-(\d+)\}`)

// citationMarks belong to citations only. One left outside a recognized
// citation means the answer cites something this host cannot check.
const citationMarks = "«»{}"

var errUnverified = errors.New("quote not confirmed by the delivered request and retained source")

func parseQuotes(answer string) ([]documents.Quote, error) {
	var quotes []documents.Quote
	matches := citation.FindAllStringSubmatch(answer, -1)
	if strings.ContainsAny(citation.ReplaceAllString(answer, ""), citationMarks) {
		return nil, errUnverified
	}
	for _, match := range matches {
		var numbers [3]int
		for i, raw := range match[2:] {
			n, err := strconv.Atoi(raw)
			if err != nil {
				return nil, ragy.ErrInvalidArgument
			}
			numbers[i] = n
		}
		quotes = append(quotes, documents.Quote{
			Fragment: numbers[0],
			Span:     source.ByteSpan{Start: numbers[1], End: numbers[2]},
			Text:     match[1],
		})
	}
	return quotes, nil
}

// verifyAnswer checks every parsed quote against the request that was actually
// delivered and the retained revision. It refuses an answer without a parsed
// quote or with an unconfirmed one instead of returning a subset; claim truth
// and answer release stay with the host.
func verifyAnswer(
	ctx context.Context,
	read access.Binding,
	sources *documents.Hydrator[string, metadata],
	delivered retrieval.DeliveredText,
	answer string,
) ([]documents.QuoteResult, error) {
	quotes, err := parseQuotes(answer)
	if err != nil {
		return nil, err
	}
	if len(quotes) == 0 {
		return nil, errUnverified
	}
	report, err := sources.VerifyQuotes(ctx, documents.QuoteRequest{Read: read, Delivered: delivered, Quotes: quotes})
	if err != nil {
		return nil, err
	}
	for _, result := range report.Results {
		if !result.Verified {
			return nil, errUnverified
		}
	}
	return report.Results, nil
}

// retained is an in-memory stand-in for the host's revision-pinned source store.
// Access metadata is the page used by the binding's mandatory filter.
type retained map[source.Reference]string

func (r retained) Describe(ctx context.Context, req source.LookupRequest) ([]source.Descriptor[string], error) {
	var out []source.Descriptor[string]
	for _, ref := range req.References {
		if _, exists := r[ref]; exists {
			out = append(out, source.Descriptor[string]{Reference: ref, Access: "page"})
		}
	}
	return out, ctx.Err()
}

func (r retained) Load(
	ctx context.Context,
	req source.LookupRequest,
) ([]source.Materialized[retrieval.Document[metadata]], error) {
	var out []source.Materialized[retrieval.Document[metadata]]
	for _, ref := range req.References {
		if text, exists := r[ref]; exists {
			out = append(out, source.Materialized[retrieval.Document[metadata]]{
				Reference: ref,
				Payload:   retrieval.Document[metadata]{ID: ref.Artifact, Content: text},
			})
		}
	}
	return out, ctx.Err()
}

func retainedSources(schema filter.Schema, store retained) (*documents.Hydrator[string, metadata], error) {
	return documents.NewHydrator(documents.HydrationConfig[string, metadata]{
		Target:     "local",
		Schema:     schema,
		Catalog:    store,
		Loader:     store,
		Attributes: func(page string) (filter.RawAttributes, error) { return filter.RawAttributes{"page": page}, nil },
		CloneMeta:  func(m metadata) (metadata, error) { return m, nil },
	})
}
