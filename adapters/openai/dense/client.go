package dense

import (
	"context"

	"github.com/openai/openai-go/v3"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/adapters/openai/internal/exchange"
	rootdense "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/internal/providerpolicy"
)

const smallDimension = 1536
const largeDimension = 3072
const DefaultBaseURL = "https://api.openai.com/v1"

// Config declares the host-owned space and finite local work limits. Model, when
// supplied, must equal Space.Model. No normalization or remote token cap is inferred.
type Config struct {
	SDK    *openai.Client
	Model  string
	Space  embedding.Space
	Limits embedding.Limits
}
type Client struct {
	sdk    *openai.Client
	space  embedding.Space
	limits embedding.Limits
}

// New validates the borrowed SDK client, space, profile and finite local limits.
func New(cfg Config) (*Client, error) {
	if cfg.SDK == nil || (cfg.Model != "" && cfg.Model != cfg.Space.Model) {
		return nil, ragy.ErrInvalidArgument
	}
	if err := cfg.Space.Validate(); err != nil {
		return nil, err
	}
	switch cfg.Space.Model {
	case "text-embedding-3-small":
		if cfg.Space.Dimension > smallDimension {
			return nil, ragy.ErrUnsupported
		}
	case "text-embedding-3-large":
		if cfg.Space.Dimension > largeDimension {
			return nil, ragy.ErrUnsupported
		}
	case "text-embedding-ada-002":
		if cfg.Space.Dimension != smallDimension {
			return nil, ragy.ErrUnsupported
		}
	default:
		return nil, ragy.ErrUnsupported
	}
	limits, err := cfg.Limits.Resolve()
	if err != nil {
		return nil, err
	}
	return &Client{sdk: cfg.SDK, space: cfg.Space, limits: limits}, nil
}

// Space returns the host-declared identity, not a remote revision attestation.
func (c *Client) Space() embedding.Space { return c.space }

// Embed borrows immutable inputs during one exchange and transfers successful
// embeddings to caller. On rejected materialization it returns no embeddings,
// an error and independently valid observed usage.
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
	if err := providerpolicy.ValidateTexts(ctx, request.Inputs, c.limits); err != nil {
		return rootdense.Result{}, err
	}
	return exchange.Embed(ctx, c.sdk.Embeddings, exchange.Profile{
		Space: c.space, Limits: c.limits, SendDimensions: c.space.Model != "text-embedding-ada-002", SendFormat: true,
	}, request.Inputs)
}

var _ rootdense.Embedder = (*Client)(nil)
