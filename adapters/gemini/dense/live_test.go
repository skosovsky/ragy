//go:build live

package dense

import (
	"os"
	"testing"

	root "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
)

func TestLiveGemini(t *testing.T) {
	if os.Getenv("RAGY_LIVE_GEMINI") != "1" || os.Getenv("GEMINI_API_KEY") == "" {
		t.Fatal("opt-in live request requires RAGY_LIVE_GEMINI=1 and GEMINI_API_KEY")
	}
	space := profile("gemini-embedding-001")
	space.Dimension = 768
	client, err := New(Config{SDK: newSDK(os.Getenv("GEMINI_API_KEY"), "", nil), Space: space})
	if err != nil {
		t.Fatal(err)
	}
	result, err := client.Embed(t.Context(), root.Request{Inputs: []string{"test retrieval"}, Purpose: embedding.Query})
	usage := result.Usage
	t.Logf(
		"RAGY_USAGE tokens=%d known=%t units=%d known=%t",
		usage.InputTokens,
		usage.InputTokensKnown,
		usage.BilledUnits,
		usage.BilledUnitsKnown,
	)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Embeddings) != 1 {
		t.Fatal("missing embedding")
	}
}
