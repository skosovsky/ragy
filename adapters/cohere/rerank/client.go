package rerank

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"unicode/utf8"

	cohere "github.com/cohere-ai/cohere-go/v2"
	cohereclient "github.com/cohere-ai/cohere-go/v2/client"
	"github.com/cohere-ai/cohere-go/v2/core"
	"github.com/cohere-ai/cohere-go/v2/option"

	"github.com/skosovsky/ragy/internal/nilvalue"
	"github.com/skosovsky/ragy/internal/providerpolicy"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/embedding"

	"github.com/skosovsky/ragy/retrieval"
)

// DefaultBaseURL is the default Cohere API endpoint.
const DefaultBaseURL = "https://api.cohere.com"

type Config struct {
	SDK    *SDK
	Model  string
	Limits embedding.Limits
}
type Client[TMeta any] struct {
	model  string
	sdk    *cohereclient.Client
	limits embedding.Limits
}

// New constructs a reranker.
func New[TMeta any](cfg Config) (*Client[TMeta], error) {
	if cfg.SDK == nil || cfg.SDK.client == nil || strings.TrimSpace(cfg.Model) == "" || !utf8.ValidString(cfg.Model) {
		return nil, ragy.ErrInvalidArgument
	}
	limits, err := cfg.Limits.Resolve()
	if err != nil {
		return nil, err
	}
	if len(cfg.Model) > limits.MaxInputBytes {
		return nil, ragy.ErrInvalidArgument
	}
	return &Client[TMeta]{model: cfg.Model, sdk: cfg.SDK.client, limits: limits}, nil
}

// Result retains the ordinary retrieval result and observed provider accounting.
// BilledUnits are Cohere search units. InputTokens are the billed input tokens or, without
// them, the input tokens of the model. A counter that the answer lacks is unknown.
type Result[TMeta any] struct {
	Documents retrieval.ResultSet[TMeta]
	Usage     embedding.Usage
}

func emptyResultSet[TMeta any](resolver retrieval.IdentityResolver[TMeta]) retrieval.ResultSet[TMeta] {
	if resolver == nil {
		resolver = retrieval.DocumentIDResolver[TMeta]{}
	}
	return retrieval.NewResultSet[TMeta](nil, resolver)
}

// validDocuments drops the documents that ValidateDocument refuses and keeps the first refusal.
func validDocuments[TMeta any](docs []retrieval.Document[TMeta]) ([]retrieval.Document[TMeta], error) {
	valid := make([]retrieval.Document[TMeta], 0, len(docs))
	var defect error
	for _, doc := range docs {
		if err := retrieval.ValidateDocument(doc); err == nil {
			valid = append(valid, doc)
		} else if defect == nil {
			defect = ragy.WrapProjectionError(err, "rerank validate")
		}
	}
	return valid, defect
}

func (c *Client[TMeta]) postRerank(
	ctx context.Context,
	query string,
	payloadDocs []string,
) (*cohere.V2RerankResponse, error) {
	topN := len(payloadDocs)
	//nolint:exhaustruct_v5 // SDK options outside the complete-ranking domain profile remain omitted.
	body := &cohere.V2RerankRequest{Model: c.model, Query: query, Documents: payloadDocs, TopN: &topN}
	// SDK-L01: public representation cap, not wire retention.
	if err := providerpolicy.Size(body, c.limits.MaxRequestBytes, ragy.ErrInvalidArgument); err != nil {
		return nil, err
	}
	decoded, err := c.sdk.V2.Rerank(ctx, body, option.WithMaxAttempts(1))
	// SDK-L08: typed decode failure exposes no completed usage DTO.
	if err != nil {
		if _, ok := errors.AsType[*transportError](err); ok {
			return nil, providerpolicy.Failure(ctx, err, 0)
		}
		if apiErr, ok := errors.AsType[*core.APIError](err); ok {
			return nil, providerpolicy.Failure(ctx, err, apiErr.StatusCode)
		}
		class := ragy.ErrProtocol
		if gateErr := ctx.Err(); gateErr != nil {
			class = gateErr
		}
		return nil, &providerpolicy.SDKError{Class: class, Cause: err}
	}
	return decoded, nil
}

// complete tells a received zero from a missing or null field. The SDK decodes both to
// zero, but its String returns the received JSON (SDK-L05). A null result is incomplete too.
func complete(result *cohere.V2RerankResponseResultsItem) bool {
	var received struct {
		Index *int     `json:"index"`
		Score *float64 `json:"relevance_score"`
	}
	return json.Unmarshal([]byte(result.String()), &received) == nil && received.Index != nil && received.Score != nil
}

func applyRerankResults[TMeta any](
	normalizedDocs []retrieval.Document[TMeta],
	decoded *cohere.V2RerankResponse,
) ([]retrieval.Document[TMeta], error) {
	if len(decoded.Results) != len(normalizedDocs) {
		return nil, fmt.Errorf("%w: rerank cardinality mismatch", ragy.ErrProtocol)
	}

	out := make([]retrieval.Document[TMeta], len(normalizedDocs))
	seen := make([]bool, len(normalizedDocs))
	for _, result := range decoded.Results {
		if !complete(result) || math.IsNaN(result.RelevanceScore) || math.IsInf(result.RelevanceScore, 0) {
			return nil, ragy.ErrProtocol
		}
		if result.Index < 0 || result.Index >= len(normalizedDocs) || seen[result.Index] {
			return nil, fmt.Errorf("%w: rerank index", ragy.ErrProtocol)
		}

		doc := normalizedDocs[result.Index]
		doc.ScoreHistory = doc.ObservedScores()
		doc.Score = result.RelevanceScore
		doc.ScoreState = retrieval.ScorePresent
		doc.ScoreSemantics = "rerank.model-native"
		out[result.Index] = doc
		seen[result.Index] = true
	}

	for _, ok := range seen {
		if !ok {
			return nil, fmt.Errorf("%w: rerank missing index", ragy.ErrProtocol)
		}
	}

	sort.SliceStable(out, func(i, j int) bool {
		return out[i].Score > out[j].Score
	})
	for i := range out {
		out[i].Rank = i + 1
	}

	return out, nil
}

// Rerank implements retrieval.QueryReranker. An ordinary error comes with the documents of the
// input and their old scores and places, except documents that ValidateDocument refuses. A blank
// query, a zero client, a refused read, a cancellation of ctx and the timeout of Limits give no
// documents.
func (c *Client[TMeta]) Rerank(
	ctx context.Context,
	read access.Binding,
	query string,
	rs retrieval.ResultSet[TMeta],
) (retrieval.ResultSet[TMeta], error) {
	result, err := c.RerankWithUsage(ctx, read, query, rs)
	return result.Documents, err
}

// RerankWithUsage exposes actual accounting without changing QueryReranker.
// Unknown counters remain zero with Known=false, including calls not dispatched.
func (c *Client[TMeta]) RerankWithUsage(
	ctx context.Context,
	read access.Binding,
	query string,
	rs retrieval.ResultSet[TMeta],
) (Result[TMeta], error) {
	if c != nil && c.sdk != nil {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, c.limits.Timeout)
		defer cancel()
	}
	var usage embedding.Usage
	docs, err := c.rerank(ctx, read, query, rs, &usage)
	docs, err = retrieval.DeliverRead(ctx, read, docs, err, retrieval.ResolverFor(rs))
	return Result[TMeta]{Documents: docs, Usage: usage}, err
}

func (c *Client[TMeta]) rerank(
	ctx context.Context,
	read access.Binding, query string,
	rs retrieval.ResultSet[TMeta],
	usage *embedding.Usage,
) (retrieval.ResultSet[TMeta], error) {
	if c == nil || c.sdk == nil {
		return emptyResultSet[TMeta](retrieval.ResolverFor(rs)), ragy.ErrInvalidArgument
	}
	if err := read.Check(ctx); err != nil {
		return emptyResultSet[TMeta](retrieval.ResolverFor(rs)), err
	}
	if strings.TrimSpace(query) == "" {
		return emptyResultSet[TMeta](retrieval.ResolverFor(rs)), fmt.Errorf("%w: rerank query", ragy.ErrEmptyText)
	}
	resolver := retrieval.ResolverFor(rs)
	if nilvalue.IsNil(rs) {
		return emptyResultSet[TMeta](resolver), nil
	}
	docs, err := validDocuments(rs.Documents())
	if err != nil {
		return retrieval.PreserveResultOnError(retrieval.NewResultSet(docs, resolver), err, resolver)
	}
	if len(docs) == 0 {
		return emptyResultSet[TMeta](resolver), nil
	}
	// The set is read once: what is checked is also sent and comes back with an error.
	rs = retrieval.NewResultSet(docs, resolver)
	if len(docs) > c.limits.MaxInputs {
		return retrieval.PreserveResultOnError(rs, ragy.ErrInvalidArgument, resolver)
	}
	texts := make([]string, 0, len(docs)+1)
	texts = append(texts, query)
	for _, doc := range docs {
		texts = append(texts, doc.Content)
	}
	// The query participates in aggregate bytes; MaxInputs counts query plus documents.
	if validationErr := providerpolicy.ValidateTexts(ctx, texts, c.limits); validationErr != nil {
		return retrieval.PreserveResultOnError(rs, validationErr, resolver)
	}
	if gateErr := read.Check(ctx); gateErr != nil {
		return emptyResultSet[TMeta](resolver), gateErr
	}
	decoded, err := c.postRerank(ctx, query, texts[1:])
	if err != nil {
		return retrieval.PreserveResultOnError(rs, err, resolver)
	}

	if decoded == nil {
		return retrieval.PreserveResultOnError(rs, ragy.ErrProtocol, resolver)
	}
	observed, usageErr := readRerankUsage(decoded)
	*usage = observed
	if usageErr != nil {
		return retrieval.PreserveResultOnError(rs, usageErr, resolver)
	}
	if gateErr := ctx.Err(); gateErr != nil {
		return retrieval.PreserveResultOnError(rs, gateErr, resolver)
	}
	// SDK-L01: public representation cap, not wire retention.
	if sizeErr := providerpolicy.Size(decoded, c.limits.MaxResponseBytes, ragy.ErrProtocol); sizeErr != nil {
		return retrieval.PreserveResultOnError(rs, sizeErr, resolver)
	}
	if model, ok := decoded.GetExtraProperties()["model"]; ok && model != c.model {
		return retrieval.PreserveResultOnError(rs, ragy.ErrProtocol, resolver)
	}
	out, err := applyRerankResults(docs, decoded)
	if err != nil {
		return retrieval.PreserveResultOnError(rs, err, resolver)
	}

	return retrieval.NewResultSet(out, resolver), nil
}

var _ retrieval.QueryReranker[any] = (*Client[any])(nil)

// readRerankUsage keeps every valid counter, also next to an invalid one.
func readRerankUsage(decoded *cohere.V2RerankResponse) (embedding.Usage, error) {
	var usage embedding.Usage
	if decoded.Meta == nil {
		return usage, nil
	}
	var units, tokens *float64
	if billed := decoded.Meta.BilledUnits; billed != nil {
		units, tokens = billed.SearchUnits, billed.InputTokens
	}
	if tokens == nil && decoded.Meta.Tokens != nil {
		tokens = decoded.Meta.Tokens.InputTokens
	}
	var unitsErr, tokensErr error
	usage.BilledUnits, usage.BilledUnitsKnown, unitsErr = readCounter(units)
	usage.InputTokens, usage.InputTokensKnown, tokensErr = readCounter(tokens)
	if unitsErr != nil {
		return usage, unitsErr
	}
	return usage, tokensErr
}

func readCounter(value *float64) (int64, bool, error) {
	if value == nil {
		return 0, false, nil
	}
	// SDK-L04: 2^53 and 2^53+1 decode to the same float64. Reject ambiguous counts.
	if math.IsNaN(*value) || *value < 0 || *value >= 1<<53 || math.Trunc(*value) != *value {
		return 0, false, ragy.ErrProtocol
	}
	return int64(*value), true, nil
}
