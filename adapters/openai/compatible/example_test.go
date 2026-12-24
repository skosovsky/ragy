package compatible_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"

	"github.com/skosovsky/ragy/adapters/openai/compatible"
	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
)

// localServer stands in for a model server. It answers in the documented format and
// has no model: a text about a password gets one vector, any other text another.
func localServer() *httptest.Server {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/embeddings", func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Input []string `json:"input"`
			Model string   `json:"model"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		data := make([]map[string]any, 0, len(request.Input))
		for i, text := range request.Input {
			vector := []float32{0, 1}
			if strings.Contains(text, "password") {
				vector = []float32{1, 0}
			}
			data = append(data, map[string]any{"object": "embedding", "index": i, "embedding": vector})
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"object": "list", "data": data, "model": request.Model,
			"usage": map[string]int{"prompt_tokens": len(request.Input), "total_tokens": len(request.Input)},
		})
	})
	return httptest.NewServer(mux)
}

func Example() {
	server := localServer()
	defer server.Close()
	encoder, err := compatible.New(compatible.Config{
		BaseURL: server.URL + "/v1", // for a real server: http://localhost:8080/v1
		Space: embedding.Space{
			Model: "team/our-model", ModelRevision: "2026-12-01", Configuration: "prefixes-1",
			VectorSpace: "manuals", Dimension: 2, Metric: embedding.Cosine,
		},
		QueryPrefix: "query: ", DocumentPrefix: "passage: ",
	})
	if err != nil {
		panic(err)
	}
	ctx := context.Background()
	documents, err := encoder.Embed(ctx, dense.Request{
		Inputs: []string{"Reset a password", "Pay an invoice"}, Purpose: embedding.Document,
	})
	if err != nil {
		panic(err)
	}
	question, err := encoder.Embed(ctx, dense.Request{
		Inputs: []string{"I forgot my password"}, Purpose: embedding.Query,
	})
	if err != nil {
		panic(err)
	}
	for i, document := range documents.Embeddings {
		score, scoreErr := dense.Similarity(ctx, question.Embeddings[0], document)
		if scoreErr != nil {
			panic(scoreErr)
		}
		fmt.Printf("document %d: %.1f\n", i, score)
	}
	fmt.Println("tokens:", documents.Usage.InputTokens, documents.Usage.InputTokensKnown)
	// Output:
	// document 0: 1.0
	// document 1: 0.0
	// tokens: 2 true
}
