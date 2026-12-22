package bridge

import (
	"strconv"
	"testing"
	"time"

	"github.com/skosovsky/memy"

	"github.com/skosovsky/ragy/source"
)

// TestSourceValidationIsLinear guards B5-02: a forged snapshot with many
// supports and sources must not cost their product during Decode. Ten times
// more of both costs about ten times more, and a quadratic scan a hundred.
func TestSourceValidationIsLinear(t *testing.T) {
	// Arrange
	const small, large, allowed = 3_000, 30_000, 50
	// Act, Assert: a scheduler stall can distort one comparison but not three.
	for range 3 {
		base, scaled := fastestSourceValidation(t, small), fastestSourceValidation(t, large)
		t.Logf("validation %s against %s, ratio %.2f", scaled, base, float64(scaled)/float64(base))
		if scaled <= allowed*base {
			return
		}
	}
	t.Fatal("source validation grows faster than its input")
}

func TestSourceValidationRejectsUnknownSource(t *testing.T) {
	// Arrange
	scope, snippet, sources := manySources(3)
	snippet.Supports[0].Reference.Source = "unknown"
	// Act
	err := validateSnippetSources(scope, snippet, sources)
	// Assert
	if err == nil {
		t.Fatal("unknown source accepted")
	}
}

func fastestSourceValidation(t *testing.T, n int) time.Duration {
	t.Helper()
	scope, snippet, sources := manySources(n)
	best := time.Duration(1<<63 - 1)
	for range 3 {
		started := time.Now()
		err := validateSnippetSources(scope, snippet, sources)
		best = min(best, time.Since(started))
		if err != nil {
			t.Fatalf("valid sources rejected: %v", err)
		}
	}
	return best
}

// manySources lists sources in the reverse order of their supports.
func manySources(n int) (memy.Scope, Snippet, []SourceIdentity) {
	scope := memy.Scope{Tenant: "tenant", Namespace: "knowledge", Subject: "reader"}
	sources, supports := make([]SourceIdentity, n), make([]source.Locator, n)
	for i := range n {
		sources[i] = SourceIdentity{ID: "source-" + strconv.Itoa(n-1-i), Revision: "r1"}
		supports[i] = source.Locator{Reference: source.Reference{
			Namespace: scope.Key(), Source: "source-" + strconv.Itoa(i), Revision: "r1",
		}}
	}
	return scope, Snippet{Supports: supports}, sources
}
