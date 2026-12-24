// Package compatible embeds texts on a server that speaks the OpenAI embeddings
// format, such as Text Embeddings Inference. It has no default address and reads
// no environment variable. For OpenAI itself use package dense.
package compatible

import (
	"context"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/adapters/openai/internal/exchange"
	rootdense "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/internal/providerhttp"
	"github.com/skosovsky/ragy/internal/providerpolicy"
)

const endpoint = "/embeddings"

// Config describes one server. The host answers for every statement about the model.
type Config struct {
	// BaseURL is required and ends before /embeddings, as in http://localhost:8080/v1.
	BaseURL string
	// HTTPClient is optional. It is copied, and the copy follows no redirect.
	HTTPClient *http.Client
	// APIKey is optional. Without it the request has no Authorization header.
	APIKey string
	// Space names the model as the server does. Another name in the answer is an error.
	Space embedding.Space
	// SendDimensions states that the server accepts the dimensions field.
	SendDimensions bool
	// QueryPrefix and DocumentPrefix are put before every input of that purpose.
	// A change of them needs another Space.Configuration and a new index.
	QueryPrefix    string
	DocumentPrefix string
	Limits         embedding.Limits
}

// Client is immutable and safe for concurrent requests.
type Client struct {
	service openai.EmbeddingService
	profile exchange.Profile
	query   string
	doc     string
}

// New checks the configuration without a call to the server.
func New(cfg Config) (*Client, error) {
	base, err := providerhttp.ParseBaseURL(cfg.BaseURL)
	if err != nil {
		return nil, err
	}
	// net/url would encode raw characters again and lose %2F, so the path must be encoded.
	encoded := strings.HasSuffix(cfg.BaseURL, base.EscapedPath())
	if !encoded || hasDots(base) || strings.HasSuffix(strings.TrimRight(base.EscapedPath(), "/"), endpoint) ||
		!utf8.ValidString(cfg.QueryPrefix) || !utf8.ValidString(cfg.DocumentPrefix) {
		return nil, ragy.ErrInvalidArgument
	}
	if err = cfg.Space.Validate(); err != nil {
		return nil, err
	}
	limits, err := cfg.Limits.Resolve()
	if err != nil {
		return nil, err
	}
	var transport http.Client
	if cfg.HTTPClient != nil {
		transport = *cfg.HTTPClient
	}
	transport.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	// The SDK keeps an escaped path, such as /a%2Fb, only if the address ends with a slash (SDK-L07).
	address := base.String()
	if !strings.HasSuffix(address, "/") {
		address += "/"
	}
	options := []option.RequestOption{option.WithBaseURL(address), option.WithHTTPClient(&transport)}
	if cfg.APIKey != "" {
		if err = providerhttp.ValidateAPIKey(cfg.APIKey); err != nil {
			return nil, err
		}
		options = append(options, option.WithAPIKey(cfg.APIKey))
	}
	return &Client{
		// openai.NewClient would read OPENAI_* variables, the service alone does not.
		service: openai.NewEmbeddingService(options...),
		profile: exchange.Profile{
			Space:          cfg.Space,
			Limits:         limits,
			SendDimensions: cfg.SendDimensions,
			SendFormat:     false,
		},
		query: cfg.QueryPrefix,
		doc:   cfg.DocumentPrefix,
	}, nil
}

// hasDots finds the segments . and .., which the SDK would resolve to another path.
func hasDots(base *url.URL) bool {
	return slices.ContainsFunc(strings.Split(base.EscapedPath(), "/"), func(segment string) bool {
		return segment == "." || segment == ".."
	})
}

// Space returns the identity that the host declared.
func (c *Client) Space() embedding.Space { return c.profile.Space }

// Embed sends the inputs in one call without a retry or another address. On an
// error it returns no embeddings and the usage that was received.
func (c *Client) Embed(ctx context.Context, request rootdense.Request) (rootdense.Result, error) {
	if err := ctx.Err(); err != nil {
		return rootdense.Result{}, err
	}
	if request.RequireRemoteTokenBound {
		return rootdense.Result{}, ragy.ErrUnsupported
	}
	if err := request.Validate(); err != nil {
		return rootdense.Result{}, err
	}
	if err := providerpolicy.ValidateTexts(ctx, request.Inputs, c.profile.Limits); err != nil {
		return rootdense.Result{}, err
	}
	inputs, err := c.prepare(request)
	if err != nil {
		return rootdense.Result{}, err
	}
	if err = providerpolicy.ValidateTexts(ctx, inputs, c.profile.Limits); err != nil {
		return rootdense.Result{}, err
	}
	return exchange.Embed(ctx, c.service, c.profile, inputs)
}

func (c *Client) prepare(request rootdense.Request) ([]string, error) {
	prefix := ""
	switch request.Purpose {
	case embedding.Query:
		prefix = c.query
	case embedding.Document:
		prefix = c.doc
	case embedding.Similarity:
		if c.query != "" || c.doc != "" {
			return nil, ragy.ErrUnsupported
		}
	}
	inputs := make([]string, len(request.Inputs))
	for i, input := range request.Inputs {
		inputs[i] = prefix + input
	}
	return inputs, nil
}

var _ rootdense.Embedder = (*Client)(nil)
