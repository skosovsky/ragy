package exchange

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/openai/openai-go/v3"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/embedding"
)

func decode(t *testing.T, body string) openai.CreateEmbeddingResponse {
	t.Helper()
	var decoded openai.CreateEmbeddingResponse
	if err := json.Unmarshal([]byte(body), &decoded); err != nil {
		t.Fatal(err)
	}
	return decoded
}

func TestMaterializationCancellationPreservesAccounting(t *testing.T) {
	// Arrange: complete decoded envelope, then cancellation before materialization.
	decoded := decode(t, `{"data":[],"usage":{"prompt_tokens":7}}`)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	// Act.
	out, err := materialize(ctx, Profile{}, 1, decoded)
	// Assert: context wins over rejected cardinality, payload suppressed, actual usage retained.
	if !errors.Is(err, context.Canceled) || len(out.Embeddings) != 0 || !out.Usage.InputTokensKnown ||
		out.Usage.InputTokens != 7 {
		t.Fatalf("late gate: %#v %v", out, err)
	}
}

// SDK-L10: the SDK marks these fields as valid.
func TestCounterIsAReceivedInteger(t *testing.T) {
	seven := embedding.Usage{InputTokens: 7, InputTokensKnown: true}
	for usage, c := range map[string]struct {
		want embedding.Usage
		err  error
	}{
		`{"prompt_tokens":7}`:                    {seven, nil},
		`{"prompt_tokens":7,"total_tokens":7}`:   {seven, nil},
		`{"prompt_tokens":0}`:                    {embedding.Usage{InputTokensKnown: true}, nil},
		`{"total_tokens":7}`:                     {embedding.Usage{}, nil},
		`{}`:                                     {embedding.Usage{}, nil},
		`{"prompt_tokens":"7"}`:                  {embedding.Usage{}, ragy.ErrProtocol},
		`{"prompt_tokens":7.0}`:                  {embedding.Usage{}, ragy.ErrProtocol},
		`{"prompt_tokens":1e3}`:                  {embedding.Usage{}, ragy.ErrProtocol},
		`{"prompt_tokens":7,"total_tokens":7.0}`: {seven, ragy.ErrProtocol},
		`{"prompt_tokens":7.5}`:                  {embedding.Usage{}, ragy.ErrProtocol},
		`{"prompt_tokens":true}`:                 {embedding.Usage{}, ragy.ErrProtocol},
		`{"prompt_tokens":null}`:                 {embedding.Usage{}, ragy.ErrProtocol},
		`{"prompt_tokens":-7}`:                   {embedding.Usage{}, ragy.ErrProtocol},
		`{"prompt_tokens":99999999999999999999}`: {embedding.Usage{}, ragy.ErrProtocol},
		`{"prompt_tokens":7,"total_tokens":-7}`:  {seven, ragy.ErrProtocol},
		`{"prompt_tokens":7,"total_tokens":"7"}`: {seven, ragy.ErrProtocol},
	} {
		got, err := readUsage(decode(t, `{"data":[],"usage":`+usage+`}`))
		if got != c.want || !errors.Is(err, c.err) || (c.err == nil && err != nil) {
			t.Errorf("%s: %+v, %v", usage, got, err)
		}
	}
}

func TestModelIsReceivedText(t *testing.T) {
	// Arrange: the SDK decodes the number 5 to the text "5".
	profile := Profile{Space: embedding.Space{Model: "5"}, Limits: embedding.Limits{MaxResponseBytes: 1 << 10}}
	for model, refused := range map[string]bool{`"5"`: false, `5`: true, `null`: true, `"6"`: true} {
		decoded := decode(t, `{"data":[],"model":`+model+`}`)

		// Act
		_, err := materialize(t.Context(), profile, 0, decoded)

		// Assert
		if refused != errors.Is(err, ragy.ErrProtocol) || (!refused && err != nil) {
			t.Errorf("%s: %v", model, err)
		}
	}
}
