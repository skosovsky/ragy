package dense

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"slices"

	ragy "github.com/skosovsky/ragy"
	rootdense "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/internal/providerhttp"
)

const DefaultBaseURL = "https://api.jina.ai/v1"

const (
	modelV3      = "jina-embeddings-v3"
	modelV5Small = "jina-embeddings-v5-text-small"
	modelV5Nano  = "jina-embeddings-v5-text-nano"
	maxDimension = 1024
)

// Doer must honor context and perform no hidden retries or redirects.
type Doer = providerhttp.Doer

// Config declares the host-owned space and finite local work limits. Space.Model selects
// jina-embeddings-v3, jina-embeddings-v5-text-small or jina-embeddings-v5-text-nano and is
// never replaced. Model, when supplied, must equal it. The adapter does not normalize
// vectors and infers no remote token cap.
type Config struct {
	APIKey     string
	Model      string
	Space      embedding.Space
	Limits     embedding.Limits
	BaseURL    string
	HTTPClient Doer
}

// Client captures configuration and supports concurrent calls when its Doer does.
type Client struct {
	apiKey string
	space  embedding.Space
	http   *providerhttp.Client
}

// New validates credentials, space, supported profile and finite local limits.
func New(cfg Config) (*Client, error) {
	if providerhttp.ValidateAPIKey(cfg.APIKey) != nil || (cfg.Model != "" && cfg.Model != cfg.Space.Model) {
		return nil, ragy.ErrInvalidArgument
	}
	if err := cfg.Space.Validate(); err != nil {
		return nil, err
	}
	if !supports(cfg.Space) {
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
	return &Client{apiKey: cfg.APIKey, space: cfg.Space, http: client}, nil
}

// supports admits a model only with the dimensions that it was trained for. The service
// itself takes any dimension up to 1024, also one wider than the nano model.
func supports(space embedding.Space) bool {
	switch space.Model {
	case modelV3:
		return space.Dimension <= maxDimension
	case modelV5Small:
		return space.Dimension == maxDimension || slices.Contains(v5Dimensions(), space.Dimension)
	case modelV5Nano:
		return slices.Contains(v5Dimensions(), space.Dimension)
	default:
		return false
	}
}

func v5Dimensions() []int { return []int{32, 64, 128, 256, 512, 768} }

// Space returns the host-declared identity, not a remote revision attestation.
func (c *Client) Space() embedding.Space { return c.space }

type embedRequest struct {
	Model         string   `json:"model"`
	Input         []string `json:"input"`
	Dimensions    int      `json:"dimensions,omitempty"`
	Task          string   `json:"task"`
	EmbeddingType string   `json:"embedding_type"`
	Normalized    *bool    `json:"normalized,omitempty"`
	Truncate      *bool    `json:"truncate,omitempty"`
	LateChunking  *bool    `json:"late_chunking,omitempty"`
}
type embedItem struct {
	Index     *int                `json:"index"`
	Embedding providerhttp.Vector `json:"embedding"`
}
type embedResponse struct {
	Model json.RawMessage `json:"model"`
	Data  json.RawMessage `json:"data"`
	Usage *struct {
		TotalTokens      *int64 `json:"total_tokens"`
		TotalTokensCheck *int64 `json:"prompt_tokens"`
	} `json:"usage"`
}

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
	if err := c.http.ValidateTexts(ctx, request.Inputs); err != nil {
		return rootdense.Result{}, err
	}
	body := embedRequest{
		Model:         c.space.Model,
		Input:         request.Inputs,
		Dimensions:    c.space.Dimension,
		Task:          "",
		EmbeddingType: "",
		Normalized:    nil,
		Truncate:      nil,
		LateChunking:  nil,
	}
	if c.space.Model == modelV3 {
		body.LateChunking = new(false)
	} else {
		// Stated, so that a new default of the service changes no vector silently.
		body.Normalized, body.Truncate = new(true), new(false)
	}
	body.EmbeddingType = "float"
	switch request.Purpose {
	case embedding.Query:
		body.Task = "retrieval.query"
	case embedding.Document:
		body.Task = "retrieval.passage"
	case embedding.Similarity:
		body.Task = "text-matching"
	}
	var decoded embedResponse
	if err := c.http.Post(
		ctx,
		"/embeddings",
		http.Header{"Authorization": {"Bearer " + c.apiKey}},
		body,
		&decoded,
	); err != nil {
		// Post only returns a context error with populated output after complete
		// JSON admission; earlier transport/read failures leave decoded zero.
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			if usage, usageErr := readUsage(decoded); usageErr == nil {
				return rootdense.Result{Embeddings: nil, Usage: usage}, err
			}
		}
		return rootdense.Result{}, err
	}
	return c.materialize(ctx, len(request.Inputs), decoded)
}

func (c *Client) materialize(ctx context.Context, inputCount int, decoded embedResponse) (rootdense.Result, error) {
	usage, err := readUsage(decoded)
	if gateErr := ctx.Err(); gateErr != nil {
		return rootdense.Result{Embeddings: nil, Usage: usage}, gateErr
	}
	if err != nil {
		return rootdense.Result{Embeddings: nil, Usage: usage}, err
	}
	model, present, modelErr := providerhttp.ModelEcho(decoded.Model)
	if gateErr := ctx.Err(); gateErr != nil {
		return rootdense.Result{Embeddings: nil, Usage: usage}, gateErr
	}
	if modelErr != nil {
		return rootdense.Result{Embeddings: nil, Usage: usage}, modelErr
	}
	if present && model != c.space.Model {
		return rootdense.Result{Embeddings: nil, Usage: usage}, ragy.ErrProtocol
	}
	var data []embedItem
	decodeErr := json.Unmarshal(decoded.Data, &data)
	if gateErr := ctx.Err(); gateErr != nil {
		return rootdense.Result{Embeddings: nil, Usage: usage}, gateErr
	}
	if decodeErr != nil {
		return rootdense.Result{Embeddings: nil, Usage: usage}, ragy.ErrProtocol
	}
	if len(data) != inputCount {
		return rootdense.Result{Embeddings: nil, Usage: usage}, ragy.ErrProtocol
	}
	out := rootdense.Result{Embeddings: make([]rootdense.Embedding, inputCount), Usage: usage}
	seen := make([]bool, inputCount)
	for _, item := range data {
		if err := ctx.Err(); err != nil {
			return rootdense.Result{Embeddings: nil, Usage: usage}, err
		}
		if item.Index == nil || *item.Index < 0 || *item.Index >= len(seen) || seen[*item.Index] {
			return rootdense.Result{Embeddings: nil, Usage: usage}, ragy.ErrProtocol
		}
		value := rootdense.Embedding{Space: c.space, Vector: item.Embedding}
		if err := value.Validate(); err != nil {
			return rootdense.Result{Embeddings: nil, Usage: usage}, ragy.ErrProtocol
		}
		out.Embeddings[*item.Index] = value
		seen[*item.Index] = true
	}
	if err := ctx.Err(); err != nil {
		return rootdense.Result{Embeddings: nil, Usage: usage}, err
	}
	return out, nil
}

var _ rootdense.Embedder = (*Client)(nil)

func readUsage(decoded embedResponse) (embedding.Usage, error) {
	usage := unknownUsage()
	if decoded.Usage != nil {
		if decoded.Usage.TotalTokensCheck != nil && *decoded.Usage.TotalTokensCheck < 0 {
			return embedding.Usage{}, ragy.ErrProtocol
		}
		if decoded.Usage.TotalTokens != nil {
			usage.InputTokens = *decoded.Usage.TotalTokens
			usage.InputTokensKnown = true
		}
	}
	if err := usage.Validate(); err != nil {
		return embedding.Usage{}, err
	}
	return usage, nil
}

func unknownUsage() embedding.Usage {
	return embedding.Usage{InputTokens: 0, InputTokensKnown: false, BilledUnits: 0, BilledUnitsKnown: false}
}
