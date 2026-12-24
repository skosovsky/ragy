//go:build live

package rerank_test

import (
	"context"
	"os"
	"testing"

	"github.com/skosovsky/ragy/adapters/jina/rerank"
	"github.com/skosovsky/ragy/retrieval"
)

func TestLiveJinaRerank(t *testing.T) {
	// Arrange: a paid call needs an explicit choice.
	key := os.Getenv("JINA_API_KEY")
	if os.Getenv("RAGY_LIVE_PROVIDERS") != "1" || key == "" {
		t.Fatal("set RAGY_LIVE_PROVIDERS=1 and JINA_API_KEY for a paid live call")
	}
	client, err := rerank.New[struct{}](rerank.Config{APIKey: key, Model: "jina-reranker-v3.5"})
	if err != nil {
		t.Fatal(err)
	}
	docs := retrieval.NewResultSet([]retrieval.Document[struct{}]{
		{ID: "colors", Content: "Pick a color theme."}, {ID: "reset", Content: "Reset a password."},
	}, nil)

	// Act
	out, err := client.RerankWithUsage(context.Background(), retrieval.UnrestrictedRead(), "password", docs)
	usage := out.Usage
	t.Logf("RAGY_USAGE tokens=%d known=%t units=%d known=%t",
		usage.InputTokens, usage.InputTokensKnown, usage.BilledUnits, usage.BilledUnitsKnown)

	// Assert
	if err != nil || out.Documents.Len() != 2 {
		t.Fatalf("live rerank failed: %v", err)
	}
}
