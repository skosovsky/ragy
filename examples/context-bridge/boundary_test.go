package bridge

import (
	"strings"
	"testing"
)

// TestContainsLinearMatchesStrings compares every short binary text and marker with [strings.Contains].
func TestContainsLinearMatchesStrings(t *testing.T) {
	// Arrange
	words := []string{""}
	for start, length := 0, 1; length <= 8; length++ {
		end := len(words)
		for _, word := range words[start:end] {
			words = append(words, word+"a", word+"b")
		}
		start = end
	}
	for _, text := range words {
		for _, marker := range words {
			// Act
			got := containsLinear(text, marker)
			// Assert
			if got != strings.Contains(text, marker) {
				t.Fatalf("containsLinear(%q, %q) = %t", text, marker, got)
			}
		}
	}
}
