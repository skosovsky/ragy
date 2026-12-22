package bridge_test

import (
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"

	bridge "github.com/skosovsky/ragy/examples/context-bridge"
)

// TestDecodeCostIsLinear guards B6-01: each snippet span is checked against the
// already validated text, not by revalidating the whole text per snippet. With
// the same 1 MB text, 1 000 snippets must cost about as much as one; a
// per-snippet text scan makes the ratio grow with the snippet count.
func TestDecodeCostIsLinear(t *testing.T) {
	// Arrange: two forged but consistent snapshots, digests recomputed.
	const filler = 500_000
	f := newFixture(t)
	out, err := f.b.Run(t.Context())
	check(t, err)
	wire := func(n int) []byte {
		return reseal(t, out.Durable, out.Evidence.Text, func(side *bridge.Sidecar[uncertainty]) string {
			return manySnippets(side, n, filler)
		})
	}
	one, many := wire(1), wire(1000)
	// Act, Assert
	requireDecodeRatio(t, one, many)
}

// TestDecodeBoundaryCostIsLinear guards B7-02: a boundary whose ending collides
// with repeated text in the [strings.Contains] rolling hash must cost about as
// much as an ordinary boundary of the same length.
func TestDecodeBoundaryCostIsLinear(t *testing.T) {
	// Arrange: no snippet is rendered, so the whole text is searched for the boundary.
	const size = 200_000
	f := newFixture(t)
	out, err := f.b.Run(t.Context())
	check(t, err)
	wire := func(ending string) []byte {
		return reseal(t, out.Durable, out.Evidence.Text, func(side *bridge.Sidecar[uncertainty]) string {
			side.Snippets, side.RenderedSnippetCount = nil, 0
			side.Resource.Packing = retrieval.ArtifactPackingResourceLimited
			side.Resource.MaxOutputBytes = 1 << 40
			side.Boundary = strings.Repeat("a", size) + ending
			side.Text = strings.Repeat("a", 3*size) + "zzzzzzzz" + side.Boundary
			return side.Text
		})
	}
	ordinary, colliding := wire("zzzzzzzz"), wire(rollingCollision(t))
	// Act, Assert
	requireDecodeRatio(t, ordinary, colliding)
}

// requireDecodeRatio allows a fivefold cost. A scheduler stall can distort one
// comparison but not three, while a superlinear decode exceeds the limit every time.
func requireDecodeRatio(t *testing.T, small, large []byte) {
	t.Helper()
	for range 3 {
		base, scaled := fastestDecode(t, small), fastestDecode(t, large)
		t.Logf("decode %s against %s, ratio %.2f", scaled, base, float64(scaled)/float64(base))
		if scaled <= 5*base {
			return
		}
	}
	t.Fatal("decode cost grows faster than its input")
}

// rollingCollision finds eight bytes other than "aaaaaaaa" with the same rolling
// hash that package strings uses for long patterns.
func rollingCollision(t *testing.T) string {
	t.Helper()
	const prime, letters = 16777619, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
	hash := func(s string) uint32 {
		var h uint32
		for i := range len(s) {
			h = h*prime + uint32(s[i])
		}
		return h
	}
	word := func(n int) string {
		return string([]byte{letters[n%64], letters[n/64%64], letters[n/4096%64], letters[n/262144%64]})
	}
	target, shift := hash("aaaaaaaa"), uint32(1)
	for range 4 {
		shift *= prime
	}
	endings := make(map[uint32]string, 1<<17)
	for n := range 1 << 17 {
		endings[hash(word(n))] = word(n)
	}
	for n := range 1 << 24 {
		if ending, ok := endings[target-hash(word(n))*shift]; ok && word(n)+ending != "aaaaaaaa" {
			return word(n) + ending
		}
	}
	t.Fatal("no collision")
	return ""
}

// fastestDecode returns the best of two decodes to damp scheduler noise.
func fastestDecode(t *testing.T, raw []byte) time.Duration {
	t.Helper()
	best := time.Duration(1<<63 - 1)
	for range 2 {
		started := time.Now()
		_, err := bridge.Decode[uncertainty](t.Context(), raw, bridge.Registry[uncertainty]("host.uncertainty/1"))
		best = min(best, time.Since(started))
		check(t, err)
	}
	return best
}

// manySnippets rebuilds the sidecar as n rank-zero inputs with uncertain
// one-byte snippets followed by filler text, and returns the new public text.
func manySnippets(side *bridge.Sidecar[uncertainty], n, filler int) string {
	input, snippet := side.Inputs[0], side.Snippets[0]
	prefix, _, _ := strings.Cut(side.Text, side.Boundary)
	suffix := side.Text[side.Snippets[len(side.Snippets)-1].Span.End:]
	var text strings.Builder
	text.WriteString(prefix + side.Boundary)
	side.Inputs, side.References, side.Snippets = nil, nil, nil
	for i := range n {
		ref := input.Reference
		ref.RecordID = "r" + strconv.Itoa(i)
		in := input
		in.Reference, in.Rank, in.ArtifactID = ref, 0, "a"
		in.Losses, in.Uncertainties, in.Uncertainty = nil, nil, nil
		side.References = append(side.References, ref)
		side.Inputs = append(side.Inputs, in)
		text.WriteString("\n\n")
		start := text.Len()
		text.WriteString("x")
		s := snippet
		s.DocumentID, s.Content = ref.RecordID, "x"
		s.Span = &source.ByteSpan{Start: start, End: start + 1}
		s.Mapping, s.Supports = source.MappedText{}, nil
		s.FullDocument, s.DeliveryUncertain = false, true
		s.Contributors = []retrieval.ArtifactContribution{{InputIndex: i, DeliveryUncertain: true}}
		s.Provenance = retrieval.Provenance{}
		s.Rank, s.ScoreHistory = i+1, nil
		side.Snippets = append(side.Snippets, s)
	}
	text.WriteString(strings.Repeat("ж", filler))
	text.WriteString(suffix)
	side.Text = text.String()
	side.ProjectionCount, side.RenderedSnippetCount = n, n
	side.Progress.ReturnedCandidates, side.Progress.CanonicalChecked = n, n
	side.Resource.MaxCandidates, side.Resource.Measurements, side.Resource.MaxMeasurements = n, n+1, n+2
	side.Resource.MaxOutputBytes = 1 << 40
	return side.Text
}
