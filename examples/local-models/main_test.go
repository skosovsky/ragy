package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
)

// Both fixtures answer in the documented formats and have no model. The scores are fixed.
type fixture struct {
	path     string
	status   int
	requests []string
	answer   func(body []byte) any
}

func (f *fixture) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	f.requests = append(f.requests, string(body))
	w.Header().Set("Content-Type", "application/json")
	if r.URL.Path != f.path {
		w.WriteHeader(http.StatusNotFound)
		return
	}
	if f.status != 0 {
		w.WriteHeader(f.status)
	}
	_ = json.NewEncoder(w).Encode(f.answer(body))
}

// embeddings puts every text with the word "account" near the question.
func embeddings(body []byte) any {
	var request struct {
		Input []string `json:"input"`
	}
	_ = json.Unmarshal(body, &request)
	data := make([]map[string]any, 0, len(request.Input))
	for i, text := range request.Input {
		vector := make([]float32, dimension)
		vector[0] = 1
		if !strings.Contains(text, "account") {
			vector[1] = 1
		}
		data = append(data, map[string]any{"index": i, "embedding": vector})
	}
	return map[string]any{"data": data}
}

// ranks prefers the text about a password, which the embeddings put last.
func ranks(body []byte) any {
	var request struct {
		Texts []string `json:"texts"`
	}
	_ = json.Unmarshal(body, &request)
	out := make([]map[string]any, 0, len(request.Texts))
	for i, text := range request.Texts {
		score := -4.0
		switch {
		case strings.Contains(text, "password"):
			score = 3
		case strings.Contains(text, "unlocked"):
			score = -0.5
		}
		out = append(out, map[string]any{"index": i, "score": score})
	}
	return out
}

func serve(t *testing.T, f *fixture) string {
	t.Helper()
	host := httptest.NewServer(f)
	t.Cleanup(host.Close)
	return host.URL
}

func TestTwoServices(t *testing.T) {
	// Arrange
	encoder := &fixture{path: "/v1/embeddings", answer: embeddings}
	ranker := &fixture{path: "/rerank", answer: ranks}
	var out strings.Builder

	// Act
	err := run(t.Context(), serve(t, encoder)+"/v1", serve(t, ranker), &out)

	// Assert
	if err != nil || out.String() != "1 reset 3.00\n2 unlock -0.50\n" {
		t.Fatalf("%q, %v", out.String(), err)
	}
	// The notes and the question are encoded once each, and one request reorders the candidates.
	if len(encoder.requests) != 2 || len(ranker.requests) != 1 {
		t.Fatalf("%d and %d calls", len(encoder.requests), len(ranker.requests))
	}
	prefix := "Represent this sentence for searching relevant passages: "
	if strings.Contains(encoder.requests[0], prefix) || !strings.Contains(encoder.requests[1], prefix+question) ||
		!strings.Contains(ranker.requests[0], `"raw_scores":true`) {
		t.Fatalf("sent: %q, %q", encoder.requests, ranker.requests)
	}
	if sent := ranker.requests[0]; strings.Contains(sent, "salaries") || strings.Count(sent, "account") != 3 {
		t.Fatalf("sent to the reranker: %s", sent)
	}
}

func TestFailureOfOneService(t *testing.T) {
	for name, c := range map[string]struct{ encoder, ranker, ranked int }{
		"embeddings": {http.StatusServiceUnavailable, 0, 0},
		"rerank":     {0, http.StatusServiceUnavailable, 1},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			encoder := &fixture{path: "/v1/embeddings", status: c.encoder, answer: embeddings}
			ranker := &fixture{path: "/rerank", status: c.ranker, answer: ranks}
			var out strings.Builder

			// Act
			err := run(t.Context(), serve(t, encoder)+"/v1", serve(t, ranker), &out)

			// Assert: the order of the first search is not shown as the final one.
			if !errors.Is(err, ragy.ErrUnavailable) || out.Len() != 0 || len(ranker.requests) != c.ranked {
				t.Fatalf("%q, %v, %d calls of the reranker", out.String(), err, len(ranker.requests))
			}
		})
	}
}

func TestRightsRevokedDuringTheSearch(t *testing.T) {
	for name, c := range map[string]struct {
		byRanker bool
		ranked   int
	}{
		"while the question is embedded":  {false, 0},
		"while the candidates are ranked": {true, 1},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			revoked := false
			ranker := &fixture{path: "/rerank", answer: func(body []byte) any {
				revoked = revoked || c.byRanker
				return ranks(body)
			}}
			encoder := &fixture{path: "/v1/embeddings"}
			encoder.answer = func(body []byte) any {
				revoked = !c.byRanker && len(encoder.requests) == 2
				return embeddings(body)
			}
			var out strings.Builder

			// Act
			err := runAs(t.Context(), serve(t, encoder)+"/v1", serve(t, ranker), &out,
				func(ctx context.Context, _ access.Snapshot) error {
					if revoked {
						return errRevoked
					}
					return ctx.Err()
				})

			// Assert
			if !errors.Is(err, errRevoked) || out.Len() != 0 || len(ranker.requests) != c.ranked {
				t.Fatalf("%q, %v, %d requests to the reranker", out.String(), err, len(ranker.requests))
			}
		})
	}
}

func TestBothAddressesAreRequired(t *testing.T) {
	const address = "http://localhost:1"
	for _, c := range [][3]string{{"", address, "-embeddings"}, {address, "", "-rerank"}} {
		// Act
		err := run(t.Context(), c[0], c[1], io.Discard)

		// Assert
		if !errors.Is(err, ragy.ErrInvalidArgument) || !strings.HasPrefix(fmt.Sprint(err), c[2]) {
			t.Errorf("%q %q: %v", c[0], c[1], err)
		}
	}
}
