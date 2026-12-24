package rerank

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	cohere "github.com/cohere-ai/cohere-go/v2"
	cohereclient "github.com/cohere-ai/cohere-go/v2/client"
	"github.com/cohere-ai/cohere-go/v2/core"
	"github.com/cohere-ai/cohere-go/v2/option"

	"github.com/skosovsky/ragy/retrieval"
)

func TestSDKL04BillingPrecision(t *testing.T) {
	// Arrange: integer above float64 exact integer range.
	var dto cohere.V2RerankResponse
	// Act: official public decoder, with no corrective envelope parser.
	err := json.Unmarshal([]byte(`{"results":[],"meta":{"billed_units":{"search_units":9007199254740993}}}`), &dto)
	// Assert: known limitation of v2.20.1, not an upstream correctness assertion.
	if err != nil || dto.Meta == nil || dto.Meta.BilledUnits == nil || dto.Meta.BilledUnits.SearchUnits == nil ||
		*dto.Meta.BilledUnits.SearchUnits != 9007199254740992 {
		t.Fatalf("SDK-L04 changed: %v %+v", err, dto.Meta)
	}
}

func TestSDKL05AbsentScalars(t *testing.T) {
	// Arrange.
	var dto cohere.V2RerankResponse
	// Act.
	err := json.Unmarshal([]byte(`{"results":[{}]}`), &dto)
	// Assert: the fields lose required-field absence in v2.20.1, only String keeps the received JSON.
	if err != nil || len(dto.Results) != 1 || dto.Results[0].Index != 0 || dto.Results[0].RelevanceScore != 0 ||
		dto.Results[0].String() != "{}" {
		t.Fatalf("SDK-L05 changed: %v %+v", err, dto.Results)
	}
}

func TestSDKL08DecodeBarrier(t *testing.T) {
	// Arrange: valid counter coexists with an SDK-invalid typed rank field.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(
			w,
			`{"results":[{"index":0,"relevance_score":"bad"}],"meta":{"billed_units":{"search_units":7}}}`,
		)
	}))
	t.Cleanup(server.Close)
	sdk := newSDK("fixture", server.URL, nil)
	// Act: real SDK local HTTP fixture, no alternate envelope parser.
	dto, err := sdk.client.V2.Rerank(
		context.Background(),
		&cohere.V2RerankRequest{Model: "fixture-model", Query: "query", Documents: []string{"text"}},
	)
	// Assert: no completed DTO/counter available on typed decode failure.
	if err == nil || dto != nil {
		t.Fatalf("SDK-L08 changed: %+v %v", dto, err)
	}
}

func TestSDKL09TrailingAndRepeated(t *testing.T) {
	const whole = `{"results":[{"index":1,"relevance_score":0.9},{"index":0,"relevance_score":0.1}]}`
	for name, body := range map[string]string{
		"text after the answer":   whole + `<html>`,
		"object after the answer": whole + `{"results":[]}`,
		"repeated index":          strings.Replace(whole, `"index":1`, `"index":7,"index":1`, 1),
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_, _ = io.WriteString(w, body)
			}))
			defer server.Close()
			client, err := New[struct{}](Config{SDK: newSDK("fixture", server.URL, nil), Model: "fixture-model"})
			if err != nil {
				t.Fatal(err)
			}
			// Act.
			out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "query", fixtureDocs())
			// Assert: the SDK hides the rest, the ranking is whole.
			if err != nil || out.Len() != 2 || out.Documents()[0].ID != "b" || out.Documents()[1].ID != "a" {
				t.Fatalf("SDK-L09 changed: %v %+v", err, out.Documents())
			}
		})
	}
}

func TestSDKL12CutOffErrorBody(t *testing.T) {
	// Arrange: the official client without the transport of NewSDK.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", "100")
		w.WriteHeader(http.StatusForbidden)
		_, _ = io.WriteString(w, `{"message":"no`)
	}))
	defer server.Close()
	client := cohereclient.NewClient(option.WithBaseURL(server.URL), option.WithToken("fixture"),
		option.WithHTTPClient(server.Client()), option.WithMaxAttempts(1))

	request := &cohere.V2RerankRequest{Model: "fixture-model", Query: "q", Documents: []string{"text"}}

	// Act
	_, err := client.V2.Rerank(t.Context(), request)

	// Assert: the received status is lost.
	if _, ok := errors.AsType[*core.APIError](err); ok || !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("SDK-L12 changed: %v", err)
	}
}
