package rerank

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/retrieval"
)

func fixtureDocs() retrieval.ResultSet[struct{}] {
	return retrieval.NewResultSet(
		[]retrieval.Document[struct{}]{{ID: "a", Content: "alpha"}, {ID: "b", Content: "beta"}},
		nil,
	)
}

// Official wire source: https://docs.cohere.com/v2/reference/rerank
// Verified 2026-10-06. Fixtures test protocol; they do not claim a live call.
func TestIntegrationSDKCohereRerank(t *testing.T) {
	// Arrange.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v2/rerank" ||
			r.Header.Get("Authorization") != "Bearer fixture-key" ||
			r.Header.Get("Content-Type") != "application/json" {
			t.Errorf("wrong request envelope")
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if len(body) != 4 || body["model"] != "fixture-model" || body["query"] != "query" {
			t.Errorf("wrong body: %#v", body)
		}
		docs, ok := body["documents"].([]any)
		if !ok || len(docs) != 2 || docs[0] != "alpha" || docs[1] != "beta" {
			t.Error("wrong documents")
		}
		_, _ = io.WriteString(
			w,
			`{"results":[{"index":1,"relevance_score":0.9},{"index":0,"relevance_score":0.1}],"meta":{"billed_units":{"search_units":1}}}`,
		)
	}))
	defer server.Close()
	client, err := New[struct{}](Config{SDK: newSDK("fixture-key", server.URL, nil), Model: "fixture-model"})
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	result, err := client.RerankWithUsage(context.Background(), retrieval.UnrestrictedRead(), "query", fixtureDocs())
	// Assert.
	if err != nil || !result.Usage.BilledUnitsKnown || result.Usage.BilledUnits != 1 || result.Usage.InputTokensKnown ||
		result.Documents.Documents()[0].ID != "b" {
		t.Fatalf("result=%#v err=%v", result, err)
	}
}

func TestAdversarialResponse(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		valid      bool
		known      bool
	}{
		{"unknown-usage", `{"results":[{"index":0,"relevance_score":0},{"index":1,"relevance_score":1}]}`, true, false},
		{"known-zero", `{"results":[{"index":0,"relevance_score":0},{"index":1,"relevance_score":1}],"meta":{"billed_units":{"search_units":0}}}`, true, true},
		{"negative-usage", `{"results":[],"meta":{"billed_units":{"search_units":-1}}}`, false, false},
		{"wrong-model", `{"model":"other","results":[]}`, false, false},
		{"duplicate", `{"results":[{"index":0,"relevance_score":0},{"index":0,"relevance_score":1}]}`, false, false},
		{"missing-index", `{"results":[{"relevance_score":0},{"index":1,"relevance_score":1}]}`, false, false},
		{"missing-score", `{"results":[{"index":0},{"index":1,"relevance_score":1}]}`, false, false},
		{"out-of-range", `{"results":[{"index":-1,"relevance_score":0},{"index":1,"relevance_score":1}]}`, false, false},
		{"nonfinite", `{"results":[{"index":0,"relevance_score":1e1000},{"index":1,"relevance_score":1}]}`, false, false},
		{"refusal", `{"message":"secret"}`, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange.
			server := httptest.NewServer(
				http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { _, _ = io.WriteString(w, tc.body) }),
			)
			defer server.Close()
			client, err := New[struct{}](Config{SDK: newSDK("key", server.URL, nil), Model: "fixture-model"})
			if err != nil {
				t.Fatal(err)
			}
			// Act.
			out, err := client.RerankWithUsage(
				context.Background(),
				retrieval.UnrestrictedRead(),
				"query",
				fixtureDocs(),
			)
			// Assert.
			if tc.valid {
				if err != nil || out.Usage.BilledUnitsKnown != tc.known {
					t.Fatalf("out=%#v err=%v", out, err)
				}
			} else if !errors.Is(err, ragy.ErrProtocol) || out.Documents.Len() != 2 {
				t.Fatalf("err=%v docs=%v", err, out.Documents)
			}
		})
	}
}

func TestLocalLimitsPreventDispatch(t *testing.T) {
	for _, limits := range []embedding.Limits{{MaxInputs: 2}, {MaxInputBytes: 12}, {MaxRequestBytes: 10}} {
		// Arrange.
		var calls atomic.Int64
		server := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, _ *http.Request) { calls.Add(1) }))
		client, err := New[struct{}](Config{SDK: newSDK("secret-key", server.URL, nil), Model: "model", Limits: limits})
		if err != nil {
			t.Fatal(err)
		}
		// Act.
		out, err := client.Rerank(context.Background(), retrieval.UnrestrictedRead(), "query", fixtureDocs())
		// Assert.
		server.Close()
		if !errors.Is(err, ragy.ErrInvalidArgument) || calls.Load() != 0 || out.Len() != 2 {
			t.Fatalf("err=%v calls=%d", err, calls.Load())
		}
	}
}

type deadlineTransport struct {
	calls atomic.Int64
}

func (d *deadlineTransport) Do(req *http.Request) (*http.Response, error) {
	d.calls.Add(1)
	defer req.Body.Close()
	<-req.Context().Done()
	return nil, req.Context().Err()
}

func TestTransportDeadline(t *testing.T) {
	// Arrange.
	transport := &deadlineTransport{}
	client, err := New[struct{}](Config{
		SDK:    newSDK("secret-key", "https://fixture.invalid", transport),
		Model:  "model",
		Limits: embedding.Limits{MaxResponseBytes: 32, Timeout: 20 * time.Millisecond},
	})
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	_, err = client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "secret-input", fixtureDocs())
	// Assert.
	if !errors.Is(err, context.DeadlineExceeded) || transport.calls.Load() != 1 ||
		strings.Contains(err.Error(), "secret") || strings.Contains(err.Error(), "fixture.invalid") {
		t.Fatalf("deadline or redaction failure: %v calls=%d", err, transport.calls.Load())
	}
}

func TestTransportBoundsAndSanitization(t *testing.T) {
	for _, mode := range []string{"oversized", "redirect", "error", "canceled"} {
		t.Run(mode, func(t *testing.T) {
			// Arrange.
			var calls atomic.Int64
			server := httptest.NewServer(transportHandler(mode, &calls))
			defer server.Close()
			client, err := New[struct{}](
				Config{
					SDK:    newSDK("secret-key", server.URL, nil),
					Model:  "model",
					Limits: embedding.Limits{MaxResponseBytes: 32},
				},
			)
			if err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			if mode == "canceled" {
				cancel()
			}
			// Act.
			_, err = client.Rerank(ctx, retrieval.UnrestrictedRead(), "secret-input", fixtureDocs())
			// Assert.
			if err == nil || strings.Contains(err.Error(), "secret") || strings.Contains(err.Error(), server.URL) {
				t.Fatalf("unsafe error: %v", err)
			}
			want := int64(1)
			if mode == "canceled" {
				want = 0
			}
			if calls.Load() != want {
				t.Fatalf("calls=%d want=%d", calls.Load(), want)
			}
			if errors.Is(err, context.DeadlineExceeded) {
				t.Fatal("deadline masked the expected response")
			}
		})
	}
}

func transportHandler(mode string, calls *atomic.Int64) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		switch mode {
		case "oversized":
			_, _ = io.WriteString(w, strings.Repeat("secret-input", 100))
		case "redirect":
			http.Redirect(w, r, "/secret-key", http.StatusTemporaryRedirect)
		case "error":
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, "secret-key secret-input")
		}
	}
}

func TestBillingAdmission(t *testing.T) {
	const valid = `[{"index":0,"relevance_score":1},{"index":1,"relevance_score":0}]`
	for _, tc := range []struct {
		name, units, results string
		known, ok            bool
		want                 int64
	}{
		{"safe", "9007199254740991", valid, true, true, 9007199254740991},
		{"ambiguous", "9007199254740992", valid, false, false, 0},
		{"rounded", "9007199254740993", valid, false, false, 0},
		{"typed", "7", `[{"index":0,"relevance_score":"bad"}]`, false, false, 0},
		{"cardinality", "7", `[]`, true, false, 7},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange.
			var attempts atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				attempts.Add(1)
				_, _ = io.WriteString(
					w,
					`{"results":`+tc.results+`,"meta":{"billed_units":{"search_units":`+tc.units+`}}}`,
				)
			}))
			t.Cleanup(server.Close)
			client, err := New[struct{}](Config{SDK: newSDK("key", server.URL, nil), Model: "fixture-model"})
			if err != nil {
				t.Fatal(err)
			}
			// Act.
			out, err := client.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "query", fixtureDocs())
			// Assert.
			if attempts.Load() != 1 || (err == nil) != tc.ok || out.Usage.BilledUnitsKnown != tc.known ||
				out.Usage.BilledUnits != tc.want ||
				(!tc.ok && tc.results == valid && !errors.Is(err, ragy.ErrProtocol)) {
				t.Fatalf("attempts=%d usage=%+v err=%v", attempts.Load(), out.Usage, err)
			}
		})
	}
}

func TestSDKL01ResponseRepresentationBound(t *testing.T) {
	// Arrange. Simulate a provider returning only a prefix in its document field.
	text := strings.Repeat("x", 8192)
	docs := retrieval.NewResultSet([]retrieval.Document[struct{}]{{ID: "a", Content: text}}, nil)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Documents []string `json:"documents"`
		}
		if err := json.NewDecoder(r.Body).
			Decode(&req); err != nil || len(req.Documents) != 1 ||
			req.Documents[0] != text {
			t.Error("expected entire host document")
		}
		_, _ = io.WriteString(
			w,
			strings.Repeat(
				" ",
				4096,
			)+`{"unused":"ignored","results":[{"index":0,"relevance_score":1,"document":{"text":"x"}}]}`,
		)
	}))
	t.Cleanup(server.Close)
	c, err := New[struct{}](
		Config{
			SDK:    newSDK("key", server.URL, nil),
			Model:  "fixture-model",
			Limits: embedding.Limits{MaxResponseBytes: 2048},
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	out, err := c.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "query", docs)
	// Assert.
	if err != nil || out.Documents.Len() != 1 || out.Documents.Documents()[0].Content != text {
		t.Fatalf("host content lost: %v", err)
	}
}
