package bridge_test

import (
	"context"
	"testing"

	bridge "github.com/skosovsky/ragy/examples/context-bridge"
)

// TestShortestTextWithoutSpans guards B9-01: truncation keeps at least one rune,
// while a host rewrite can return no text at all.
func TestShortestTextWithoutSpans(t *testing.T) {
	registry := bridge.Registry[uncertainty]("host.uncertainty/1")
	for _, mode := range []string{"truncated", "rewritten"} {
		t.Run(mode, func(t *testing.T) {
			// Arrange
			f := newFixture(t)
			want := "<"
			if mode == "truncated" {
				f.b.Options.Message.TruncateRunes = 1
			} else {
				want = ""
				f.b.Options.Message.Prefix, f.b.Options.Message.Suffix = "", ""
				f.b.Options.Message.Rewrite = func(ctx context.Context, _ string) (string, error) { return "", ctx.Err() }
			}
			// Act
			out, err := f.b.Run(t.Context())
			check(t, err)
			decoded, err := bridge.Decode[uncertainty](t.Context(), out.Durable, registry)
			// Assert
			if err != nil || decoded.Evidence.Text != want || decoded.Evidence.Truncated != (mode == "truncated") {
				t.Fatalf("text %q truncated %t: %v", decoded.Evidence.Text, decoded.Evidence.Truncated, err)
			}
			// Act: the empty text now claims truncation, digest recomputed.
			if mode == "rewritten" {
				raw := reseal(t, out.Durable, out.Evidence.Text, func(side *bridge.Sidecar[uncertainty]) string {
					side.Truncated = true
					return ""
				})
				_, err = bridge.Decode[uncertainty](t.Context(), raw, registry)
				// Assert
				if err == nil {
					t.Fatal("empty truncated text accepted")
				}
			}
		})
	}
}
