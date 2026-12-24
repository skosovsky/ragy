package rerank_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"

	"github.com/skosovsky/ragy/adapters/tei/rerank"
	"github.com/skosovsky/ragy/retrieval"
)

// localServer stands in for TEI. It answers in the documented format and has no model:
// a text about a password gets a positive score, any other text a negative one.
func localServer() *httptest.Server {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /rerank", func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Texts []string `json:"texts"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		ranks := make([]map[string]any, 0, len(request.Texts))
		for i, text := range request.Texts {
			score := -4.5
			if strings.Contains(text, "password") {
				score = 2.5
			}
			ranks = append(ranks, map[string]any{"index": i, "score": score})
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(ranks)
	})
	return httptest.NewServer(mux)
}

func Example() {
	server := localServer()
	defer server.Close()
	ranker, err := rerank.New[struct{}](rerank.Config{
		BaseURL:   server.URL, // for a real server: http://localhost:8081
		RawScores: true,
	})
	if err != nil {
		panic(err)
	}
	// In an application the documents come from a protected search with the same binding.
	found := retrieval.NewResultSet([]retrieval.Document[struct{}]{
		{ID: "invoice", Content: "Pay an invoice"},
		{ID: "reset", Content: "Reset a password"},
	}, retrieval.DocumentIDResolver[struct{}]{})
	result, err := ranker.RerankWithUsage(
		context.Background(), retrieval.UnrestrictedRead(), "I forgot my password", found,
	)
	if err != nil {
		panic(err)
	}
	for _, document := range result.Documents.Documents() {
		fmt.Println(document.Rank, document.ID, document.Score)
	}
	fmt.Println("usage is known:", result.Usage.InputTokensKnown)
	// Output:
	// 1 reset 2.5
	// 2 invoice -4.5
	// usage is known: false
}
