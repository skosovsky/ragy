package otel

import (
	"math"
	"testing"

	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/skosovsky/ragy/observation"
)

func TestEmbeddingCompletionProfile(t *testing.T) {
	// Arrange. Three pairs fit. A fourth completion must not escape the budget.
	recorder := tracetest.NewInMemoryExporter()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSyncer(recorder))
	defer func() { _ = provider.Shutdown(t.Context()) }()
	tracer := provider.Tracer("profile")
	observer, err := NewObserver(tracer)
	if err != nil {
		t.Fatal(err)
	}
	session, err := observation.New(observation.Config{MaxEvents: 6, Observer: observer})
	if err != nil {
		t.Fatal(err)
	}
	ctx, parent := tracer.Start(observation.WithSession(t.Context(), session), "host")
	defer parent.End()
	counts := []observation.Count{
		{Known: true},
		{Value: 42},
		{Known: true, Value: math.MaxUint64},
		{Known: true, Value: 9},
	}
	// Act.
	for _, count := range counts {
		_, span := observation.Begin(ctx, observation.StageEncoding)
		completion := observation.Completion{
			Outcome: observation.OutcomeSuccess,
			Usage:   observation.Usage{InputTokens: count},
		}
		span.End(completion)
		span.End(completion)
	}
	// Assert.
	spans := recorder.GetSpans()
	if len(spans) != 3 || session.Stats().Dropped == 0 {
		t.Fatal(len(spans), session.Stats())
	}
	for n, span := range spans {
		attrs := attribute.NewSet(span.Attributes...)
		op, _ := attrs.Value("gen_ai.operation.name")
		got, ok := attrs.Value("gen_ai.usage.input_tokens")
		saturated, marked := attrs.Value("ragy.usage.input_tokens.saturated")
		if !span.Parent.Equal(parent.SpanContext()) || op.AsString() != "embeddings" ||
			attrs.HasValue("ragy.usage.input_tokens") {
			t.Fatalf("unexpected encoding span %d: %v", n, span.Attributes)
		}
		if ok != counts[n].Known || marked != ok ||
			(ok && (got.Type() != attribute.INT64 || got.AsInt64() != int64(min(counts[n].Value, uint64(math.MaxInt64))) || saturated.AsBool() != (n == 2))) {
			t.Fatalf("wrong usage %d: %v", n, span.Attributes)
		}
	}
}
