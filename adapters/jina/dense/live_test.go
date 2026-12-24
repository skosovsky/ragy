//go:build live

package dense

import (
	"context"
	"os"
	"testing"

	rootdense "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
)

func TestLiveProviderSmoke(t *testing.T) {
	if os.Getenv("RAGY_LIVE_PROVIDERS") != "1" {
		t.Fatal("opt-in live provider smoke disabled")
	}
	key, model := os.Getenv("JINA_API_KEY"), os.Getenv("JINA_DENSE_MODEL")
	if key == "" || model == "" {
		t.Fatal("provider credentials or JINA_DENSE_MODEL absent")
	}
	c, err := New(Config{APIKey: key, Space: spaceOf(model, 32)})
	if err != nil {
		t.Fatal(err)
	}
	result, err := c.Embed(
		context.Background(),
		rootdense.Request{Inputs: []string{"retrieval smoke"}, Purpose: embedding.Document},
	)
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
		t.Fatal("cardinality")
	}
}
