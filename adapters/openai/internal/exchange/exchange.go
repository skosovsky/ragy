// Package exchange sends one embedding request through the OpenAI SDK and checks
// the answer. The profiles that use it admit the request.
package exchange

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"

	ragy "github.com/skosovsky/ragy"
	rootdense "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/internal/providerhttp"
	"github.com/skosovsky/ragy/internal/providerpolicy"
)

// Profile is the part of a client that the exchange needs. Limits are resolved.
type Profile struct {
	Space          embedding.Space
	Limits         embedding.Limits
	SendDimensions bool
	// SendFormat names the default number format of the answer explicitly.
	SendFormat bool
}

// Embed makes one call without a retry. On a rejected answer it returns no embeddings,
// an error and the usage that was received.
func Embed(
	ctx context.Context,
	service openai.EmbeddingService,
	p Profile,
	inputs []string,
) (rootdense.Result, error) {
	//nolint:exhaustruct_v5 // Domain text embeddings omit unrelated SDK options.
	body := openai.EmbeddingNewParams{
		Model: p.Space.Model,
		//nolint:exhaustruct_v5 // The SDK union selects ordered text input.
		Input: openai.EmbeddingNewParamsInputUnion{OfArrayOfStrings: inputs},
	}
	if p.SendDimensions {
		body.Dimensions = openai.Int(int64(p.Space.Dimension))
	}
	if p.SendFormat {
		body.EncodingFormat = openai.EmbeddingNewParamsEncodingFormatFloat
	}
	// SDK-L01: public representation cap, not wire retention.
	if err := providerpolicy.Size(body, p.Limits.MaxRequestBytes, ragy.ErrInvalidArgument); err != nil {
		return rootdense.Result{}, err
	}
	ctx, cancel := context.WithTimeout(ctx, p.Limits.Timeout)
	defer cancel()
	var httpResponse *http.Response
	// Public SDK status observation only; no body capture or parser.
	decoded, err := service.New(ctx, body, option.WithMaxRetries(0), option.WithResponseInto(&httpResponse))
	if err != nil {
		status := 0
		if httpResponse != nil {
			status = httpResponse.StatusCode
		}
		if apiErr, ok := errors.AsType[*openai.Error](err); ok {
			status = apiErr.StatusCode
		}

		return rootdense.Result{}, providerpolicy.Failure(ctx, err, status)
	}
	// The SDK takes every status below 400 for an answer, a redirect with a body too (SDK-L11).
	if decoded == nil || httpResponse == nil || httpResponse.StatusCode != http.StatusOK {
		var usage embedding.Usage
		if decoded != nil {
			usage, _ = readUsage(*decoded) // The answer is already refused.
		}
		if gateErr := ctx.Err(); gateErr != nil {
			return rootdense.Result{Embeddings: nil, Usage: usage}, gateErr
		}
		return rootdense.Result{Embeddings: nil, Usage: usage}, ragy.ErrProtocol
	}
	return materialize(ctx, p, len(inputs), *decoded)
}

func materialize(
	ctx context.Context,
	p Profile,
	inputCount int,
	decoded openai.CreateEmbeddingResponse,
) (rootdense.Result, error) {
	usage, err := readUsage(decoded)
	if gateErr := ctx.Err(); gateErr != nil {
		return rootdense.Result{Embeddings: nil, Usage: usage}, gateErr
	}
	if err != nil {
		return rootdense.Result{Embeddings: nil, Usage: usage}, err
	}
	// SDK-L10: the SDK also decodes a number to the text of a model.
	if raw := decoded.JSON.Model.Raw(); raw != "" && !isText(raw, p.Space.Model) {
		return rootdense.Result{Embeddings: nil, Usage: usage}, ragy.ErrProtocol
	}
	// SDK-L01: public representation cap, not wire retention.
	if err := providerpolicy.Size(decoded, p.Limits.MaxResponseBytes, ragy.ErrProtocol); err != nil {
		return rootdense.Result{Embeddings: nil, Usage: usage}, err
	}
	data := decoded.Data
	if len(data) != inputCount {
		return rootdense.Result{Embeddings: nil, Usage: usage}, ragy.ErrProtocol
	}
	out := rootdense.Result{Embeddings: make([]rootdense.Embedding, inputCount), Usage: usage}
	seen := make([]bool, inputCount)
	for _, item := range data {
		if err := ctx.Err(); err != nil {
			return rootdense.Result{Embeddings: nil, Usage: usage}, err
		}
		index, ok := whole(item.JSON.Index.Raw())
		if !ok || index < 0 || index >= int64(len(seen)) || seen[index] {
			return rootdense.Result{Embeddings: nil, Usage: usage}, ragy.ErrProtocol
		}
		// The SDK decodes null, text and logical values to numbers. The received field shows them.
		var vector providerhttp.Vector
		if err := json.Unmarshal([]byte(item.JSON.Embedding.Raw()), &vector); err != nil {
			return rootdense.Result{Embeddings: nil, Usage: usage}, ragy.ErrProtocol
		}
		value := rootdense.Embedding{Space: p.Space, Vector: vector}
		if err := value.Validate(); err != nil {
			return rootdense.Result{Embeddings: nil, Usage: usage}, ragy.ErrProtocol
		}
		out.Embeddings[index] = value
		seen[index] = true
	}
	if err := ctx.Err(); err != nil {
		return rootdense.Result{Embeddings: nil, Usage: usage}, err
	}
	return out, nil
}

func readUsage(decoded openai.CreateEmbeddingResponse) (embedding.Usage, error) {
	var usage embedding.Usage
	if raw := decoded.JSON.Usage.Raw(); raw != "" && raw != "null" && raw[0] != '{' {
		return usage, ragy.ErrProtocol
	}
	received := decoded.Usage.JSON
	if received.PromptTokens.Raw() != "" {
		count, ok := whole(received.PromptTokens.Raw())
		if !ok || count < 0 {
			return usage, ragy.ErrProtocol
		}
		usage.InputTokens, usage.InputTokensKnown = count, true
	}
	if received.TotalTokens.Raw() != "" {
		if total, ok := whole(received.TotalTokens.Raw()); !ok || total < 0 {
			return usage, ragy.ErrProtocol
		}
	}
	return usage, nil
}

func isText(raw, want string) bool {
	var value *string
	return json.Unmarshal([]byte(raw), &value) == nil && value != nil && *value == want
}

// whole reads a received integer. The SDK also accepts "1", 1.5 and true for it.
func whole(raw string) (int64, bool) {
	var value *int64
	if err := json.Unmarshal([]byte(raw), &value); err != nil || value == nil {
		return 0, false
	}
	return *value, true
}
