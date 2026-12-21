package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"

	ragy "github.com/skosovsky/ragy"
	adapter "github.com/skosovsky/ragy/adapters/openai/dense"
	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
)

func TestRetryPreservesRejectedUsage(t *testing.T) {
	// Arrange. The provider exposes seven prompt tokens, but the dimension is wrong.
	var calls atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"data":[{"index":0,"embedding":[1]}],"usage":{"prompt_tokens":7}}`)
	}))
	defer s.Close()
	sdk := openai.NewClient(
		option.WithAPIKey("fixture"),
		option.WithBaseURL(s.URL),
		option.WithHTTPClient(s.Client()),
		option.WithMaxRetries(0),
	)
	e, err := adapter.New(
		adapter.Config{
			SDK: &sdk,
			Space: embedding.Space{
				Model:         "text-embedding-3-small",
				ModelRevision: "fixture",
				Configuration: "fixture",
				VectorSpace:   "fixture",
				Dimension:     2,
				Metric:        embedding.Dot,
			},
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	req := dense.Request{Inputs: []string{"local"}, Purpose: embedding.Query}
	for _, tc := range []struct {
		name string
		call func(context.Context, dense.Request) (dense.Result, error)
	}{{"direct", e.Embed}, {"wrapper", retryEmbedder{inner: e, max: 3}.Embed}} {
		t.Run(tc.name, func(t *testing.T) {
			before := calls.Load()
			// Act.
			result, err := tc.call(t.Context(), req)
			// Assert.
			t.Logf(
				"usage=%+v err=%v hits=%d vectors=%d",
				result.Usage,
				err,
				calls.Load()-before,
				len(result.Embeddings),
			)
			if !errors.Is(err, ragy.ErrProtocol) || calls.Load() != before+1 || len(result.Embeddings) != 0 ||
				!result.Usage.InputTokensKnown ||
				result.Usage.InputTokens != 7 {
				t.Fatal("lost observed usage")
			}
		})
	}
}

type transientEmbedder struct {
	calls int
	usage embedding.Usage
}

func (*transientEmbedder) Space() dense.Space { return dense.Space{} }
func (e *transientEmbedder) Embed(context.Context, dense.Request) (dense.Result, error) {
	e.calls++
	return dense.Result{Usage: e.usage}, ragy.ErrUnavailable
}

func TestRetryStopsAtObservedUsage(t *testing.T) {
	for _, tc := range []struct {
		name  string
		usage embedding.Usage
		calls int
	}{
		{"unknown", embedding.Usage{}, 3},
		{"zero", embedding.Usage{InputTokensKnown: true}, 1},
		{"billed", embedding.Usage{BilledUnitsKnown: true, BilledUnits: 1}, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange.
			inner := &transientEmbedder{usage: tc.usage}
			wrapper := retryEmbedder{inner: inner, max: 3}
			// Act.
			out, err := wrapper.Embed(t.Context(), dense.Request{Inputs: []string{"text"}, Purpose: embedding.Query})
			// Assert.
			if !errors.Is(err, ragy.ErrUnavailable) || out.Usage != tc.usage || inner.calls != tc.calls {
				t.Fatalf("calls=%d usage=%+v err=%v", inner.calls, out.Usage, err)
			}
		})
	}
}
