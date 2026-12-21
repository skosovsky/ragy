package observation_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	adapter "github.com/skosovsky/ragy/adapters/observability/otel"
	"github.com/skosovsky/ragy/observation"
	"github.com/skosovsky/ragy/retrieval"
)

type failingExporter struct {
	*tracetest.InMemoryExporter
}

func (e failingExporter) ExportSpans(ctx context.Context, spans []sdktrace.ReadOnlySpan) error {
	if err := e.InMemoryExporter.ExportSpans(ctx, spans); err != nil {
		return err
	}
	return errors.New("offline exporter unavailable")
}

func TestHostAttemptAccounting(t *testing.T) {
	for _, tc := range []struct {
		name    string
		sampler sdktrace.Sampler
		want    int
	}{{"sampled", sdktrace.AlwaysSample(), 1}, {"unsampled", sdktrace.NeverSample(), 0}} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange. One completion fits. The exporter returns an error after recording it.
			sink := failingExporter{tracetest.NewInMemoryExporter()}
			provider := sdktrace.NewTracerProvider(sdktrace.WithSampler(tc.sampler), sdktrace.WithSyncer(sink))
			defer func() { _ = provider.Shutdown(t.Context()) }()
			observer, err := adapter.NewObserver(provider.Tracer("host"))
			if err != nil {
				t.Fatal(err)
			}
			session, err := observation.New(observation.Config{MaxEvents: 2, Observer: observer})
			if err != nil {
				t.Fatal(err)
			}
			b := fixture(t)
			p := pipeline(t, retrieval.BackendNode[struct{}, metadata, retrieval.NoExecutionMeta]{Backend: b})
			attempts := map[string]int{}
			ctx := observation.WithSession(t.Context(), session)
			// Act. The evaluation ledger belongs to the host, outside the sampled observer.
			for _, id := range []string{"private-attempt-a", "private-attempt-b", "private-attempt-c"} {
				attempts[id]++
				result, runErr := p.Execute(ctx, query())
				if runErr != nil || result.Len() != 1 {
					t.Fatal(id, runErr)
				}
			}
			// Assert.
			spans := sink.GetSpans()
			if len(spans) != tc.want || session.Stats().Dropped == 0 || len(attempts) != 3 || b.calls.Load() != 3 {
				t.Fatal(len(spans), session.Stats(), attempts, b.calls.Load())
			}
			assertPrivateSpans(t, spans)
		})
	}
}

func assertPrivateSpans(t *testing.T, spans tracetest.SpanStubs) {
	t.Helper()
	exported := fmt.Sprint(spans)
	for _, marker := range []string{"needle", "private-id", "private-content", "private-attempt", "tenant-secret", "credential-secret"} {
		if strings.Contains(exported, marker) {
			t.Fatalf("exported %q", marker)
		}
	}
}
