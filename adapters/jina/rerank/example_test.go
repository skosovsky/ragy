package rerank_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"

	"github.com/skosovsky/ragy/adapters/jina/rerank"
	"github.com/skosovsky/ragy/retrieval"
)

// localService stands in for Jina. It answers in the documented format and has no model:
// a text about a password gets a positive score, any other text a negative one.
func localService() *httptest.Server {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/rerank", func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Model     string   `json:"model"`
			Documents []string `json:"documents"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		results := make([]map[string]any, 0, len(request.Documents))
		for i, text := range request.Documents {
			score := -0.03
			if strings.Contains(text, "password") {
				score = 0.34
			}
			results = append(results, map[string]any{"index": i, "relevance_score": score})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model": request.Model, "usage": map[string]int{"total_tokens": 24}, "results": results,
		})
	})
	return httptest.NewServer(mux)
}

func Example() {
	service := localService()
	defer service.Close()
	client, err := rerank.New[struct{}](rerank.Config{
		APIKey: "local", Model: "jina-reranker-v3.5",
		BaseURL: service.URL + "/v1", // Leave it out to call Jina.
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	// A real application takes the documents from a protected search with the same binding.
	found := retrieval.NewResultSet([]retrieval.Document[struct{}]{
		{ID: "colors", Content: "Pick a color theme."},
		{ID: "reset", Content: "Reset a forgotten password."},
	}, nil)
	out, err := client.RerankWithUsage(
		context.Background(), retrieval.UnrestrictedRead(), "How do I sign in again?", found)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, doc := range out.Documents.Documents() {
		fmt.Println(doc.Rank, doc.ID, doc.Score)
	}
	fmt.Println("tokens:", out.Usage.InputTokens)
	// Output:
	// 1 reset 0.34
	// 2 colors -0.03
	// tokens: 24
}
