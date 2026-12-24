//go:build live

package contextual_test

import (
	"os"
	"testing"

	"github.com/skosovsky/ragy/adapters/voyage/contextual"
)

func TestLiveVoyageContextual(t *testing.T) {
	apiKey := os.Getenv("VOYAGE_API_KEY")
	if os.Getenv("RAGY_LIVE_PROVIDERS") != "1" || apiKey == "" {
		t.Fatal("the diagnostic is not enabled")
	}
	c, err := contextual.New(contextual.Config{APIKey: apiKey, Space: space(256)})
	if err != nil {
		t.Fatal(err)
	}
	result, err := c.EmbedGroups(t.Context(), []contextual.Group{{Chunks: []contextual.Chunk{
		chunk("north", "staff", "title", "North, million EUR"), chunk("north", "staff", "row", "Revenue 12"),
	}}})
	usage := result.Usage
	t.Logf("RAGY_USAGE tokens=%d known=%t units=%d known=%t",
		usage.InputTokens, usage.InputTokensKnown, usage.BilledUnits, usage.BilledUnitsKnown)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Groups) != 1 || len(result.Groups[0].Chunks) != 2 {
		t.Fatal("cardinality")
	}
}
