package bridge

import (
	"slices"
	"testing"

	"github.com/skosovsky/ragy/source"
)

// TestDeliveryConsistentMatchesRenderer compares every delivery of up to three
// snippets with the three projections that the renderer supports.
func TestDeliveryConsistentMatchesRenderer(t *testing.T) {
	// Arrange: each document is unmapped, original or derived, and its snippet full or uncertain.
	loc := source.Locator{
		Reference: source.Reference{
			Namespace:         "n",
			Source:            "s",
			Revision:          "1",
			Transformation:    "t",
			AccessFingerprint: "f",
			Artifact:          "a",
			Representation:    "r",
		},
		Kind: source.TextLocation,
		Span: source.ByteSpan{Start: 0, End: 1},
	}
	original, err := source.OriginalText(loc, "x")
	if err != nil {
		t.Fatal(err)
	}
	derived, err := source.DerivedText("x", []source.Locator{loc})
	if err != nil {
		t.Fatal(err)
	}
	var states []Snippet
	for _, mapping := range []source.MappedText{{}, original, derived} {
		states = append(states, Snippet{Mapping: mapping, FullDocument: true}, Snippet{Mapping: mapping})
	}
	var visit func(snippets []Snippet)
	visit = func(snippets []Snippet) {
		// Act
		got := deliveryConsistent(snippets)
		// Assert
		if want := renderable(snippets); got != want {
			t.Fatalf("deliveryConsistent = %t, renderer = %t: %+v", got, want, snippets)
		}
		if len(snippets) == 3 {
			return
		}
		for _, state := range states {
			visit(append(slices.Clip(snippets), state))
		}
	}
	visit(nil)
}

// renderable states each renderer configuration separately: no projection
// callback, a mapping callback, and a snippet callback.
func renderable(snippets []Snippet) bool {
	plain, mapped, rewritten := true, true, true
	for _, s := range snippets {
		isDerived := s.Mapping.Text() != "" && s.Mapping.Fragments()[0].Origin == source.DerivedContent
		plain = plain && s.FullDocument != isDerived
		mapped = mapped && !s.FullDocument && s.Mapping.Text() != ""
		rewritten = rewritten && !s.FullDocument && s.Mapping.Text() == ""
	}
	return plain || mapped || rewritten
}
