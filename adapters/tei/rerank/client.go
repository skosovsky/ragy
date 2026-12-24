// Package rerank reorders documents with a reranker model served by Hugging Face
// Text Embeddings Inference (TEI). The protocol is POST /rerank of TEI v1.10.1. The
// package has no default address and reads no environment variable.
package rerank

import (
	"cmp"
	"context"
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
	endpoint = "/rerank"
	// defaultMaxInputs is --max-client-batch-size of a server started without that option.
	defaultMaxInputs = 32
)

const (
	// SigmoidScore is the score that TEI passes through a sigmoid. It is not a probability.
	SigmoidScore retrieval.ScoreSemantics = "rerank.tei.sigmoid"
	// RawScore is the unchanged output of the model. Negative values and zero are ordinary.
	RawScore retrieval.ScoreSemantics = "rerank.tei.raw"
)

// Doer must honor the request context and perform no hidden retries or redirects.
type Doer = providerhttp.Doer

// Config describes one server. The server chooses the model when it starts and does not
// name it in an answer, so the adapter cannot check it.
type Config struct {
	// BaseURL is required and ends before /rerank, as in http://localhost:8081.
	BaseURL string
	// HTTPClient is optional. An *http.Client is copied, and the copy follows no redirect.
	HTTPClient Doer
	// APIKey is optional. Without it the request has no Authorization header.
	APIKey string
	// RawScores asks for the unchanged output of the model instead of its sigmoid.
	RawScores bool
	// TopN keeps the best documents after the whole answer is checked. Zero keeps all.
	TopN int
	// Limits.MaxInputs counts documents and is 32 by default, as on the server.
	// Limits.MaxInputBytes counts the query and the documents together.
	Limits embedding.Limits
}

// Client is immutable. It supports concurrent calls when its Doer does.
type Client[TMeta any] struct {
	http      *providerhttp.Client
	headers   http.Header
	raw       bool
	semantics retrieval.ScoreSemantics
	topN      int
}

// New checks the configuration without a call to the server.
func New[TMeta any](cfg Config) (*Client[TMeta], error) {
	base, err := providerhttp.ParseBaseURL(cfg.BaseURL)
	if err != nil {
		return nil, err
	}
	path := base.EscapedPath()
	// net/url would encode raw characters again and lose %2F, so the path must be encoded.
	if !strings.HasSuffix(cfg.BaseURL, path) || strings.HasSuffix(strings.TrimRight(path, "/"), endpoint) ||
		cfg.TopN < 0 {
		return nil, ragy.ErrInvalidArgument
	}
	headers := http.Header{}
	if cfg.APIKey != "" {
		if err = providerhttp.ValidateAPIKey(cfg.APIKey); err != nil {
			return nil, err
		}
		headers.Set("Authorization", "Bearer "+cfg.APIKey)
	}
	if cfg.Limits.MaxInputs == 0 {
		cfg.Limits.MaxInputs = defaultMaxInputs
	}
	client, err := providerhttp.New(
		providerhttp.Config{BaseURL: cfg.BaseURL, HTTPClient: cfg.HTTPClient, Limits: cfg.Limits},
	)
	if err != nil {
		return nil, err
	}
	semantics := SigmoidScore
	if cfg.RawScores {
		semantics = RawScore
	}
	return &Client[TMeta]{
		http: client, headers: headers, raw: cfg.RawScores, semantics: semantics, topN: cfg.TopN,
	}, nil
}

// Result has the same form as the result of other rerankers. TEI reports no usage in its
// documented answer, so every counter is unknown, which is not a zero.
type Result[TMeta any] struct {
	Documents retrieval.ResultSet[TMeta]
	Usage     embedding.Usage
}

// Rerank implements retrieval.QueryReranker. An ordinary error comes with the documents of the
// input and their old scores, except documents that ValidateDocument refuses. A failure,
// a timeout or a cancellation inside the host HTTP client is an ordinary error too. A blank query, a zero client,
// a refused read, a cancellation of ctx and the timeout of Limits give no documents. The README
// of the module lists the errors in the order of the checks.
func (c *Client[TMeta]) Rerank(
	ctx context.Context,
	read access.Binding,
	query string,
	rs retrieval.ResultSet[TMeta],
) (retrieval.ResultSet[TMeta], error) {
	if c != nil && c.http != nil {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, c.http.Limits().Timeout)
		defer cancel()
	}
	docs, err := c.rerank(ctx, read, query, rs)
	return retrieval.DeliverRead(ctx, read, docs, err, retrieval.ResolverFor(rs))
}

// RerankWithUsage is Rerank with the usage, which is always unknown.
func (c *Client[TMeta]) RerankWithUsage(
	ctx context.Context,
	read access.Binding,
	query string,
	rs retrieval.ResultSet[TMeta],
) (Result[TMeta], error) {
	docs, err := c.Rerank(ctx, read, query, rs)
	var unknown embedding.Usage
	return Result[TMeta]{Documents: docs, Usage: unknown}, err
}

type request struct {
	Query      string   `json:"query"`
	Texts      []string `json:"texts"`
	RawScores  bool     `json:"raw_scores"`
	ReturnText bool     `json:"return_text"`
	Truncate   bool     `json:"truncate"`
}

type rank struct {
	Index *int     `json:"index"`
	Score *float64 `json:"score"`
}

func (c *Client[TMeta]) rerank(
	ctx context.Context,
	read access.Binding,
	query string,
	rs retrieval.ResultSet[TMeta],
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
	docs, err = c.exchange(ctx, read, query, docs)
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
	var ranks []rank
	// A refusal is better than a silent cut, so truncate is always false.
	body := request{Query: query, Texts: texts[1:], RawScores: c.raw, ReturnText: false, Truncate: false}
	if err := c.http.Post(ctx, endpoint, c.headers, body, &ranks); err != nil {
		return nil, err
	}
	return c.apply(docs, ranks)
}

// apply needs one finite score for every document. It changes docs, the own slice of the call.
func (c *Client[TMeta]) apply(docs []retrieval.Document[TMeta], ranks []rank) ([]retrieval.Document[TMeta], error) {
	if len(ranks) != len(docs) {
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
		doc.Score, doc.ScoreState, doc.ScoreSemantics = *r.Score, retrieval.ScorePresent, c.semantics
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
