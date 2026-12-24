// Package rerank reorders documents with Jina Reranker v3.5. The model reads the question
// and the whole list in one call, so a score depends on the other documents of the call.
// The package reads no environment variable.
package rerank

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"slices"
	"strings"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/internal/nilvalue"
	"github.com/skosovsky/ragy/internal/providerhttp"
	"github.com/skosovsky/ragy/internal/providerpolicy"
	"github.com/skosovsky/ragy/retrieval"
)

const (
	// DefaultBaseURL ends before /rerank.
	DefaultBaseURL = "https://api.jina.ai/v1"
	// Score names the model. A score may be zero or negative and is not a probability.
	// Scores of two calls are not comparable, also with the same model.
	Score retrieval.ScoreSemantics = "rerank.jina.jina-reranker-v3.5"

	endpoint = "/rerank"
	modelV35 = "jina-reranker-v3.5"
	// maxDocument is the most tokens of one document that the service reads.
	maxDocument = 8192
)

// Doer must honor the request context and perform no hidden retries or redirects.
type Doer = providerhttp.Doer

// Config describes the calls. APIKey and Model are required.
type Config struct {
	APIKey string
	// Model is jina-reranker-v3.5. It has no default and is never replaced.
	Model string
	// BaseURL is DefaultBaseURL when empty.
	BaseURL string
	// HTTPClient is optional. An *http.Client is copied, and the copy follows no redirect.
	HTTPClient Doer
	// TopN keeps the best documents after the whole answer is checked. Zero keeps all.
	TopN int
	// Limits.MaxInputs counts documents. A longer list is refused and never divided.
	// Limits.MaxInputBytes counts the query and the documents together.
	Limits embedding.Limits
}

// Client is immutable. It supports concurrent calls when its Doer does.
type Client[TMeta any] struct {
	http    *providerhttp.Client
	headers http.Header
	topN    int
}

// New checks the configuration without a call to the service.
func New[TMeta any](cfg Config) (*Client[TMeta], error) {
	if err := providerhttp.ValidateAPIKey(cfg.APIKey); err != nil {
		return nil, err
	}
	if cfg.Model == "" || cfg.TopN < 0 {
		return nil, ragy.ErrInvalidArgument
	}
	if cfg.Model != modelV35 {
		return nil, ragy.ErrUnsupported
	}
	if cfg.BaseURL == "" {
		cfg.BaseURL = DefaultBaseURL
	}
	client, err := providerhttp.New(
		providerhttp.Config{BaseURL: cfg.BaseURL, HTTPClient: cfg.HTTPClient, Limits: cfg.Limits},
	)
	if err != nil {
		return nil, err
	}
	return &Client[TMeta]{
		http: client, headers: http.Header{"Authorization": {"Bearer " + cfg.APIKey}}, topN: cfg.TopN,
	}, nil
}

// Result has the tokens that the service counted. They are kept when the ranking is refused.
type Result[TMeta any] struct {
	Documents retrieval.ResultSet[TMeta]
	Usage     embedding.Usage
}

// Rerank implements retrieval.QueryReranker. An ordinary error comes with the documents of the
// input and their old scores, except documents that ValidateDocument refuses. A blank query,
// a zero client, a refused read, a cancellation of ctx and the timeout of Limits give no
// documents. The README of the module lists the errors in the order of the checks.
func (c *Client[TMeta]) Rerank(
	ctx context.Context,
	read access.Binding,
	query string,
	rs retrieval.ResultSet[TMeta],
) (retrieval.ResultSet[TMeta], error) {
	result, err := c.RerankWithUsage(ctx, read, query, rs)
	return result.Documents, err
}

// RerankWithUsage is Rerank with the counted tokens, also next to an error if the whole answer was
// read and is JSON.
func (c *Client[TMeta]) RerankWithUsage(
	ctx context.Context,
	read access.Binding,
	query string,
	rs retrieval.ResultSet[TMeta],
) (Result[TMeta], error) {
	if c != nil && c.http != nil {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, c.http.Limits().Timeout)
		defer cancel()
	}
	var usage embedding.Usage
	docs, err := c.rerank(ctx, read, query, rs, &usage)
	docs, err = retrieval.DeliverRead(ctx, read, docs, err, retrieval.ResolverFor(rs))
	return Result[TMeta]{Documents: docs, Usage: usage}, err
}

type request struct {
	Model            string   `json:"model"`
	Query            string   `json:"query"`
	Documents        []string `json:"documents"`
	TopN             int      `json:"top_n"`
	MaxDocLength     int      `json:"max_doc_length"`
	ReturnDocuments  bool     `json:"return_documents"`
	ReturnEmbeddings bool     `json:"return_embeddings"`
}

type response struct {
	Model   json.RawMessage `json:"model"`
	Results json.RawMessage `json:"results"`
	Usage   *struct {
		TotalTokens *int64 `json:"total_tokens"`
	} `json:"usage"`
}

type rank struct {
	Index *int     `json:"index"`
	Score *float64 `json:"relevance_score"`
}

func (c *Client[TMeta]) rerank(
	ctx context.Context,
	read access.Binding,
	query string,
	rs retrieval.ResultSet[TMeta],
	usage *embedding.Usage,
) (retrieval.ResultSet[TMeta], error) {
	resolver := retrieval.ResolverFor(rs)
	empty := retrieval.NewResultSet[TMeta](nil, resolver)
	if c == nil || c.http == nil {
		return empty, ragy.ErrInvalidArgument
	}
	if err := read.Check(ctx); err != nil {
		return empty, err
	}
	if strings.TrimSpace(query) == "" {
		return empty, ragy.ErrEmptyText
	}
	if nilvalue.IsNil(rs) {
		return empty, nil
	}
	docs, err := validDocuments(rs.Documents())
	if err != nil {
		return retrieval.PreserveResultOnError(retrieval.NewResultSet(docs, resolver), err, resolver)
	}
	if len(docs) == 0 {
		return empty, nil
	}
	// The set is read once: what is checked is also sent and comes back with an error.
	rs = retrieval.NewResultSet(docs, resolver)
	if len(docs) > c.http.Limits().MaxInputs {
		return retrieval.PreserveResultOnError(rs, ragy.ErrInvalidArgument, resolver)
	}
	docs, err = c.exchange(ctx, read, query, docs, usage)
	if err != nil {
		return retrieval.PreserveResultOnError(rs, err, resolver)
	}
	return retrieval.NewResultSet(docs, resolver), nil
}

// validDocuments returns, in a new slice, the documents that are fit for delivery and the first defect.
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

func (c *Client[TMeta]) exchange(
	ctx context.Context,
	read access.Binding,
	query string,
	docs []retrieval.Document[TMeta],
	usage *embedding.Usage,
) ([]retrieval.Document[TMeta], error) {
	texts := make([]string, 0, len(docs)+1)
	texts = append(texts, query)
	for _, doc := range docs {
		texts = append(texts, doc.Content)
	}
	limits := c.http.Limits()
	limits.MaxInputs = len(texts) // The number of documents is already checked.
	if err := providerpolicy.ValidateTexts(ctx, texts, limits); err != nil {
		return nil, err
	}
	if err := read.Check(ctx); err != nil {
		return nil, err
	}
	var decoded response
	err := c.http.Post(ctx, endpoint, c.headers, request{
		Model: modelV35, Query: query, Documents: texts[1:],
		// Every document is asked for, so that a lost one is noticed. TopN is applied later.
		TopN: len(docs),
		// Stated, because the sources of Jina name two defaults.
		MaxDocLength: maxDocument, ReturnDocuments: false, ReturnEmbeddings: false,
	}, &decoded)
	if err != nil && !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
		return nil, err
	}
	// Cancellation after the whole answer still leaves the counted tokens.
	counted, usageErr := readUsage(decoded)
	*usage = counted
	if err = cmp.Or(err, usageErr); err != nil {
		return nil, err
	}
	return c.apply(docs, decoded)
}

func readUsage(decoded response) (embedding.Usage, error) {
	var usage embedding.Usage
	if decoded.Usage == nil || decoded.Usage.TotalTokens == nil {
		return usage, nil
	}
	usage.InputTokens, usage.InputTokensKnown = *decoded.Usage.TotalTokens, true
	if err := usage.Validate(); err != nil {
		return embedding.Usage{}, err
	}
	return usage, nil
}

// apply needs one finite score for every document. It changes docs, the own slice of the call.
func (c *Client[TMeta]) apply(docs []retrieval.Document[TMeta], decoded response) ([]retrieval.Document[TMeta], error) {
	echo, present, err := providerhttp.ModelEcho(decoded.Model)
	if err != nil {
		return nil, err
	}
	var ranks []rank
	if present && echo != modelV35 || json.Unmarshal(decoded.Results, &ranks) != nil || len(ranks) != len(docs) {
		return nil, ragy.ErrProtocol
	}
	seen := make([]bool, len(docs))
	for _, r := range ranks {
		if r.Index == nil || r.Score == nil || *r.Index < 0 || *r.Index >= len(docs) || seen[*r.Index] ||
			math.IsNaN(*r.Score) || math.IsInf(*r.Score, 0) {
			return nil, ragy.ErrProtocol
		}
		seen[*r.Index] = true
		doc := &docs[*r.Index]
		doc.ScoreHistory = doc.ObservedScores()
		doc.Score, doc.ScoreState, doc.ScoreSemantics = *r.Score, retrieval.ScorePresent, Score
	}
	slices.SortStableFunc(docs, func(a, b retrieval.Document[TMeta]) int { return cmp.Compare(b.Score, a.Score) })
	for i := range docs {
		docs[i].Rank = i + 1
	}
	if c.topN > 0 && c.topN < len(docs) {
		docs = docs[:c.topN]
	}
	return docs, nil
}

var _ retrieval.QueryReranker[any] = (*Client[any])(nil)
