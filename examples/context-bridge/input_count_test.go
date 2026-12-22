package bridge

import (
	"strconv"
	"testing"

	"github.com/skosovsky/memy"

	"github.com/skosovsky/ragy/retrieval"
)

// TestInputCountFollowsRecallLimit checks the largest recall and one input more.
func TestInputCountFollowsRecallLimit(t *testing.T) {
	for _, n := range []int{memy.MaxSearchCandidates, memy.MaxSearchCandidates + 1} {
		t.Run(strconv.Itoa(n), func(t *testing.T) {
			// Arrange: the measurement budget covers only the boundary, so no snippet is rendered.
			side := Sidecar[struct{}]{
				Boundary: "b",
				Coverage: []memy.Coverage{{Backend: searchBackend, Status: "ready"}},
				Progress: memy.RecallProgress{ReturnedCandidates: n, CanonicalChecked: n},
				Resource: retrieval.ArtifactResourceUsage{
					Limit: 1, Used: 1, Unit: "rune", Profile: "p", MaxCandidates: n,
					Measurements: 1, MaxMeasurements: 1, MaxOutputBytes: 1,
					Packing: retrieval.ArtifactPackingMeasurementLimited,
				},
			}
			for i := range n {
				side.Inputs = append(side.Inputs, Input[struct{}]{
					Reference: Reference{RecordID: strconv.Itoa(i)},
					Extractor: "extractor",
					Sources:   []SourceIdentity{{ID: "source", Revision: "1"}},
				})
			}
			// Act
			err := validateInventory(side)
			// Assert
			if (err == nil) != (n <= memy.MaxSearchCandidates) {
				t.Fatalf("%d inputs: %v", n, err)
			}
		})
	}
}
