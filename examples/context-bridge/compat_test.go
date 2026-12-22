package bridge_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/skosovsky/ragy/retrieval"

	bridge "github.com/skosovsky/ragy/examples/context-bridge"
)

// TestV011SnapshotsDecode guards A6-01: snapshots written by the unchanged
// v0.11.1 example, including normalized and mixed score scales, still decode
// under host.retrieval-context/1 with their score evidence intact.
func TestV011SnapshotsDecode(t *testing.T) {
	for _, tc := range []struct {
		name   string
		state  retrieval.ScoreState
		scales int
	}{
		{"absent", retrieval.ScoreAbsent, 0},
		{"zero", retrieval.ScorePresent, 1},
		{"incompatible", retrieval.ScorePresent, 2},
		{"normalized", retrieval.ScoreNormalized, 1},
		{"large-ranks", retrieval.ScoreAbsent, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange
			raw, err := os.ReadFile(filepath.Join("testdata", "v0.11.1", tc.name+".json"))
			check(t, err)
			// Act
			decoded, err := bridge.Decode[uncertainty](
				t.Context(),
				raw,
				bridge.Registry[uncertainty]("host.uncertainty/1"),
			)
			// Assert: no stored-data migration; score states and scales are preserved as written.
			check(t, err)
			scales := map[retrieval.ScoreSemantics]bool{}
			for _, input := range decoded.Evidence.Inputs {
				if input.ScoreState != tc.state {
					t.Fatalf("score state %v, want %v", input.ScoreState, tc.state)
				}
				if input.ScoreState.IsScored() {
					scales[input.ScoreSemantics] = true
				}
			}
			if len(decoded.Evidence.Inputs) != 2 || len(scales) != tc.scales {
				t.Fatalf("inputs %d scales %v", len(decoded.Evidence.Inputs), scales)
			}
		})
	}
}
