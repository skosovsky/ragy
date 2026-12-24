// Package contextual encodes the chunks of one document together with voyage-context-4.
// Every vector depends on all chunks of its group. The client is not a dense.Embedder on
// purpose: an ordinary dense call never becomes a contextual one.
package contextual

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"unicode/utf8"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/internal/providerhttp"
	"github.com/skosovsky/ragy/source"
)

// DefaultBaseURL is the public address of Voyage AI.
const DefaultBaseURL = "https://api.voyageai.com/v1"

const (
	model    = "voyage-context-4"
	endpoint = "/contextualizedembeddings"
	profile  = "voyage-contextual/v1"

	document = "document"
	query    = "query"

	// Limits of the service for one request. The documentation names 120,000 tokens for
	// automatic division and 32,000 without it.
	maxGroups = 1000
	maxChunks = 16_000
	maxTokens = 32_000
)

// Doer must honor context and perform no hidden retries or redirects.
type Doer = providerhttp.Doer

// Config declares the space of the host and finite local limits.
type Config struct {
	APIKey string
	// BaseURL is DefaultBaseURL when empty.
	BaseURL    string
	HTTPClient Doer
	// Space.Model must be voyage-context-4 and Space.Dimension 256, 512, 1024 or 2048.
	Space embedding.Space
	// CountTokens is the tokenizer of the host. With it a request over 32,000 tokens is
	// refused before it is sent. Without it only numbers and bytes are checked.
	CountTokens func(text string) (int, error)
	// Limits.MaxInputs counts the chunks or the queries of one request.
	Limits embedding.Limits
}

// Chunk is one part of a document. Reference is returned with its vector.
type Chunk struct {
	Reference source.Reference
	Text      string
}

// Group is one context: all chunks of one document that one access scope may see, in the
// order of the document. The references differ in Artifact and may differ in Representation.
type Group struct {
	Chunks []Chunk
}

// EmbeddedChunk is a vector with the reference of its chunk.
type EmbeddedChunk struct {
	Reference source.Reference
	Embedding dense.Embedding
}

// EmbeddedGroup keeps the order of the chunks. Fingerprint names the whole context.
type EmbeddedGroup struct {
	Fingerprint string
	Chunks      []EmbeddedChunk
}

// Result keeps the order of the groups. After an error it has no groups, but it may still
// have the tokens that the service has counted.
type Result struct {
	Groups []EmbeddedGroup
	Usage  embedding.Usage
}

// Client is immutable and safe for concurrent calls when its Doer and CountTokens are.
type Client struct {
	apiKey      string
	space       embedding.Space
	countTokens func(string) (int, error)
	http        *providerhttp.Client
}

// New checks the key, the space, the address and the limits. It sends nothing.
func New(cfg Config) (*Client, error) {
	if err := providerhttp.ValidateAPIKey(cfg.APIKey); err != nil {
		return nil, err
	}
	if err := cfg.Space.Validate(); err != nil {
		return nil, err
	}
	if cfg.Space.Model != model {
		return nil, ragy.ErrUnsupported
	}
	switch cfg.Space.Dimension {
	case 256, 512, 1024, 2048: //nolint:mnd // the widths of the model
	default:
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
	return &Client{apiKey: cfg.APIKey, space: cfg.Space, countTokens: cfg.CountTokens, http: client}, nil
}

// Space returns the identity that the host has declared.
func (c *Client) Space() embedding.Space { return c.space }

// Fingerprint names the context of a group: the space, the order, the references and all
// texts. A change of any chunk changes it, so use it as the key of a cache. For the
// Transformation of an indexed vector add your own operation, because an earlier context may
// return.
func (c *Client) Fingerprint(group Group) (string, error) {
	if c == nil || c.http == nil {
		return "", ragy.ErrInvalidArgument
	}
	if err := validateGroup(group); err != nil {
		return "", err
	}
	parts := []any{profile, c.space}
	for _, chunk := range group.Chunks {
		parts = append(parts, chunk.Reference, chunk.Text)
	}
	encoded, err := json.Marshal(parts)
	if err != nil {
		return "", ragy.ErrInvalidArgument
	}
	sum := sha256.Sum256(encoded)
	return hex.EncodeToString(sum[:]), nil
}

// EmbedGroups encodes every group as one context in one request. A request over a limit is
// refused as a whole: a context is never divided.
func (c *Client) EmbedGroups(ctx context.Context, groups []Group) (Result, error) {
	if c == nil || c.http == nil {
		return Result{}, ragy.ErrInvalidArgument
	}
	type scope struct{ namespace, source, access string }
	seen := make(map[scope]bool, len(groups))
	inputs := make([][]string, len(groups))
	fingerprints := make([]string, len(groups))
	for g, group := range groups {
		if err := ctx.Err(); err != nil {
			return Result{}, err
		}
		fingerprint, err := c.Fingerprint(group)
		if err != nil {
			return Result{}, err
		}
		fingerprints[g] = fingerprint
		first := group.Chunks[0].Reference
		key := scope{first.Namespace, first.Source, first.AccessFingerprint}
		if seen[key] {
			return Result{}, ragy.ErrInvalidArgument
		}
		seen[key] = true
		for _, chunk := range group.Chunks {
			inputs[g] = append(inputs[g], chunk.Text)
		}
	}
	vectors, usage, err := c.embed(ctx, document, inputs)
	if err != nil {
		return Result{Groups: nil, Usage: usage}, err
	}
	out := Result{Groups: make([]EmbeddedGroup, len(groups)), Usage: usage}
	for g, group := range groups {
		out.Groups[g] = EmbeddedGroup{Fingerprint: fingerprints[g], Chunks: make([]EmbeddedChunk, len(group.Chunks))}
		for i, chunk := range group.Chunks {
			out.Groups[g].Chunks[i] = EmbeddedChunk{Reference: chunk.Reference, Embedding: vectors[g][i]}
		}
	}
	return out, nil
}

// EmbedQueries encodes every query alone, for the vectors of EmbedGroups.
func (c *Client) EmbedQueries(ctx context.Context, queries []string) (dense.Result, error) {
	if c == nil || c.http == nil {
		return dense.Result{}, ragy.ErrInvalidArgument
	}
	inputs := make([][]string, len(queries))
	for i, text := range queries {
		inputs[i] = []string{text}
	}
	vectors, usage, err := c.embed(ctx, query, inputs)
	if err != nil {
		return dense.Result{Embeddings: nil, Usage: usage}, err
	}
	out := dense.Result{Embeddings: make([]dense.Embedding, len(queries)), Usage: usage}
	for i := range queries {
		out.Embeddings[i] = vectors[i][0]
	}
	return out, nil
}

func validateGroup(group Group) error {
	if len(group.Chunks) == 0 {
		return ragy.ErrInvalidArgument
	}
	context := group.Chunks[0].Reference
	artifacts := make(map[string]bool, len(group.Chunks))
	for _, chunk := range group.Chunks {
		if strings.TrimSpace(chunk.Text) == "" || !utf8.ValidString(chunk.Text) {
			return ragy.ErrInvalidArgument
		}
		ref := chunk.Reference
		if err := ref.Validate(); err != nil {
			return err
		}
		if artifacts[ref.Artifact] {
			return ragy.ErrInvalidArgument
		}
		artifacts[ref.Artifact] = true
		ref.Artifact, ref.Representation = context.Artifact, context.Representation
		if ref != context {
			return ragy.ErrInvalidArgument
		}
	}
	return nil
}

type embedRequest struct {
	Inputs             [][]string `json:"inputs"`
	Model              string     `json:"model"`
	InputType          string     `json:"input_type"`
	OutputDimension    int        `json:"output_dimension"`
	OutputDtype        string     `json:"output_dtype"`
	EnableAutoChunking bool       `json:"enable_auto_chunking"`
}

type embedResponse struct {
	Data  json.RawMessage `json:"data"`
	Model json.RawMessage `json:"model"`
	Usage *struct {
		TotalTokens *int64 `json:"total_tokens"`
	} `json:"usage"`
}

type embedGroup struct {
	Index *int `json:"index"`
	Data  []struct {
		Index     *int                `json:"index"`
		Embedding providerhttp.Vector `json:"embedding"`
	} `json:"data"`
}

func (c *Client) embed(
	ctx context.Context, kind string, inputs [][]string,
) ([][]dense.Embedding, embedding.Usage, error) {
	var unknown embedding.Usage
	if err := c.admit(ctx, inputs); err != nil {
		return nil, unknown, err
	}
	var decoded embedResponse
	err := c.http.Post(ctx, endpoint, http.Header{"Authorization": {"Bearer " + c.apiKey}}, embedRequest{
		Inputs: inputs, Model: c.space.Model, InputType: kind, OutputDimension: c.space.Dimension,
		// Stated, so that a new default of the service divides no text silently.
		OutputDtype: "float", EnableAutoChunking: false,
	}, &decoded)
	if err != nil && !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
		return nil, unknown, err
	}
	// Cancellation after the whole answer still leaves the counted tokens.
	usage, usageErr := readUsage(decoded)
	if err == nil {
		err = ctx.Err()
	}
	if err != nil {
		return nil, usage, err
	}
	if usageErr != nil {
		return nil, usage, usageErr
	}
	vectors, err := c.materialize(ctx, inputs, decoded)
	return vectors, usage, err
}

func (c *Client) admit(ctx context.Context, inputs [][]string) error {
	var texts []string
	for _, group := range inputs {
		texts = append(texts, group...)
	}
	if len(inputs) > maxGroups || len(texts) > maxChunks {
		return ragy.ErrInvalidArgument
	}
	if err := c.http.ValidateTexts(ctx, texts); err != nil {
		return err
	}
	if c.countTokens == nil {
		return nil
	}
	left := maxTokens
	for _, text := range texts {
		tokens, err := c.countTokens(text)
		if gateErr := ctx.Err(); gateErr != nil {
			return gateErr
		}
		if err != nil {
			return fmt.Errorf("voyage contextual: count tokens: %w", err)
		}
		if tokens < 0 || tokens > left {
			return ragy.ErrInvalidArgument
		}
		left -= tokens
	}
	return nil
}

func readUsage(decoded embedResponse) (embedding.Usage, error) {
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

// materialize accepts the answer only as a whole: every group and every chunk exactly once.
func (c *Client) materialize(
	ctx context.Context, inputs [][]string, decoded embedResponse,
) ([][]dense.Embedding, error) {
	echo, present, err := providerhttp.ModelEcho(decoded.Model)
	if err != nil {
		return nil, err
	}
	var groups []embedGroup
	if present && echo != c.space.Model || json.Unmarshal(decoded.Data, &groups) != nil || len(groups) != len(inputs) {
		return nil, ragy.ErrProtocol
	}
	out := make([][]dense.Embedding, len(inputs))
	for _, group := range groups {
		if err = ctx.Err(); err != nil {
			return nil, err
		}
		g, ok := place(group.Index, len(out))
		if !ok || out[g] != nil || len(group.Data) != len(inputs[g]) {
			return nil, ragy.ErrProtocol
		}
		out[g] = make([]dense.Embedding, len(inputs[g]))
		for _, item := range group.Data {
			i, ok := place(item.Index, len(out[g]))
			if !ok || out[g][i].Vector != nil {
				return nil, ragy.ErrProtocol
			}
			out[g][i] = dense.Embedding{Space: c.space, Vector: item.Embedding}
			if out[g][i].Validate() != nil {
				return nil, ragy.ErrProtocol
			}
		}
	}
	return out, ctx.Err()
}

func place(index *int, size int) (int, bool) {
	if index == nil || *index < 0 || *index >= size {
		return 0, false
	}
	return *index, true
}
