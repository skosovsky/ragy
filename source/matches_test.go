package source_test

import (
	"testing"

	"github.com/skosovsky/ragy/source"
)

func TestByteSpanMatches(t *testing.T) {
	// Arrange.
	text := "[Я]"
	span := source.ByteSpan{Start: 1, End: 3}
	split := source.ByteSpan{Start: 1, End: 2}
	// Act.
	same := span.Matches(text, "Я")
	partial := split.Matches(text, text[1:2])
	// Assert.
	if !same || partial || span.Matches(text, "я") || span.Matches(text+"\xff", "Я") || span.Matches("Я", "Я") {
		t.Fatal("invalid match")
	}
}
