package bridge_test

import (
	"context"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/skosovsky/contexty"
	"github.com/skosovsky/memy"

	bridge "github.com/skosovsky/ragy/examples/context-bridge"
	"github.com/skosovsky/ragy/retrieval"
)

// TestDecodeNumberCostIsBounded guards B8-01: JSON Schema expands a number into
// an exact fraction, so an extreme exponent or a very long literal must be
// rejected before the schema sees it.
func TestDecodeNumberCostIsBounded(t *testing.T) {
	f := newFixture(t)
	out, err := f.b.Run(t.Context())
	check(t, err)
	for name, literal := range map[string]string{
		"underflow":     "1e-1000000",
		"long-zeros":    "0." + strings.Repeat("0", 10_000) + "1e10001",
		"long-fraction": "0." + strings.Repeat("7", 10_000),
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange: 200 malformed contributors, about 21 KB, once needed 15 s with 1e-1000000.
			forged := func(number string) []byte {
				item := `{"InputIndex":` + number + `,"FullDocument":true,"DeliveryUncertain":false}`
				list := `"contributors":[` + strings.TrimSuffix(strings.Repeat(item+",", 200), ",") + "],"
				before, after, _ := strings.Cut(string(out.Durable), `"contributors":[`)
				_, rest, _ := strings.Cut(after, "],")
				return []byte(before + list + rest)
			}
			bad := forged(literal)
			// Same size without the expensive number.
			plain := forged("1" + strings.Repeat(" ", len(literal)-1))
			for path, decode := range decodePaths() {
				t.Run(path, func(t *testing.T) {
					// Act, Assert
					for range 3 {
						base, cost := fastestRejection(t, plain, decode), fastestRejection(t, bad, decode)
						t.Logf("rejected in %s against %s", cost, base)
						if cost <= 5*base {
							return
						}
					}
					t.Fatal("number cost exceeds its input")
				})
			}
		})
	}
}

// decodePaths are the two supported readers of a stored message: the bridge
// decoder and the contexty codec with the exported registry (B10-01).
func decodePaths() map[string]func(context.Context, []byte) error {
	registry := bridge.Registry[uncertainty]("host.uncertainty/1")
	return map[string]func(context.Context, []byte) error{
		"decode": func(ctx context.Context, raw []byte) error {
			_, err := bridge.Decode[uncertainty](ctx, raw, registry)
			return err
		},
		"registry": func(_ context.Context, raw []byte) error {
			_, err := contexty.UnmarshalMessageJSON(raw, contexty.MessageCodec{Extensions: registry})
			return err
		},
	}
}

// fastestRejection returns the best of two rejected decodes to damp scheduler noise.
func fastestRejection(t *testing.T, raw []byte, decode func(context.Context, []byte) error) time.Duration {
	t.Helper()
	best := time.Duration(1<<63 - 1)
	for range 2 {
		started := time.Now()
		err := decode(t.Context(), raw)
		best = min(best, time.Since(started))
		if err == nil {
			t.Fatal("malformed contributors accepted")
		}
	}
	return best
}

// TestDecodeAcceptsBridgeCoverage compares Decode with Run for every coverage state.
func TestDecodeAcceptsBridgeCoverage(t *testing.T) {
	ready := memy.Coverage{Backend: "retrieval", Status: "ready", MinimumSatisfied: true}
	for name, coverage := range map[string][]memy.Coverage{
		"ready":                 {ready},
		"degraded":              {{Backend: "retrieval", Status: "degraded"}},
		"pending":               {{Backend: "retrieval", Status: "pending"}},
		"eventual":              {{Backend: "retrieval", Status: "eventual"}},
		"other-unavailable":     {ready, {Backend: "graph", Status: "unavailable"}},
		"empty":                 nil,
		"blank":                 {ready, {Backend: " ", Status: "ready"}},
		"duplicate":             {ready, ready},
		"duplicate-unavailable": {ready, {Backend: "retrieval", Status: "unavailable"}},
		"unavailable":           {{Backend: "retrieval", Status: "unavailable"}},
		"retrieval-unavailable": {{Backend: "retrieval", Status: "unavailable"}, {Backend: "graph", Status: "ready"}},
		"other-only":            {{Backend: "graph", Status: "ready"}},
		"too-many":              append(manyBackends(memy.MaxSearchBackends), ready),
		"most":                  append(manyBackends(memy.MaxSearchBackends-1), ready),
	} {
		for _, inputs := range []string{"filled", "no-inputs"} {
			t.Run(name+"/"+inputs, func(t *testing.T) {
				// Arrange
				f := newFixture(t)
				if inputs == "no-inputs" {
					f.batch.Documents = nil
				}
				good, err := f.b.Run(t.Context())
				check(t, err)
				f.batch.Coverage = coverage
				_, runErr := f.b.Run(t.Context())
				raw := reseal(t, good.Durable, good.Evidence.Text, func(side *bridge.Sidecar[uncertainty]) string {
					side.Coverage = coverage
					return ""
				})
				// Act
				_, decodeErr := bridge.Decode[uncertainty](
					t.Context(),
					raw,
					bridge.Registry[uncertainty]("host.uncertainty/1"),
				)
				// Assert
				if (runErr == nil) != (decodeErr == nil) {
					t.Fatalf("Run error %v, Decode error %v", runErr, decodeErr)
				}
			})
		}
	}
}

func manyBackends(n int) []memy.Coverage {
	coverage := make([]memy.Coverage, 0, n+1)
	for i := range n {
		coverage = append(coverage, memy.Coverage{Backend: "backend-" + strconv.Itoa(i), Status: "ready"})
	}
	return coverage
}

// TestDecodeAcceptsRespelledNumbers guards B15-01: a store may keep every number
// and still write it differently, as Python, C libraries and decimal columns do.
func TestDecodeAcceptsRespelledNumbers(t *testing.T) {
	const written = `"score":3.2e-7`
	// Arrange
	f := newFixture(t)
	for i := range f.batch.Documents {
		d := &f.batch.Documents[i]
		d.Score, d.ScoreState, d.ScoreSemantics = 3.2e-7, retrieval.ScorePresent, "native"
	}
	out, err := f.b.Run(t.Context())
	check(t, err)
	if !strings.Contains(string(out.Durable), written) {
		t.Fatal("fixture score mismatch")
	}
	for _, tc := range []struct {
		name, score string
		valid       bool
	}{
		{"python", "3.2e-07", true},
		{"decimal", "0.00000032", true},
		{"seventeen-digits", "3.2000000000000001e-07", true},
		{"other-value", "3.3e-7", false},
	} {
		for path, decode := range decodePaths() {
			t.Run(tc.name+"/"+path, func(t *testing.T) {
				// Act
				raw := strings.ReplaceAll(string(out.Durable), written, `"score":`+tc.score)
				err := decode(t.Context(), []byte(raw))
				// Assert
				if (err == nil) != tc.valid {
					t.Fatalf("error %v, want valid %t", err, tc.valid)
				}
			})
		}
	}
}
