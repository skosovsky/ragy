package main

import (
	"context"
	"errors"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
)

func TestRescueSearch_EmptySecondaryPropagatesPrimaryError(t *testing.T) {
	schema, err := filter.NewSchema().Build()
	if err != nil {
		t.Fatalf("Build(): %v", err)
	}

	primary := &stubBackend{schema: schema, fail: true}
	secondary := &stubBackend{schema: schema}

	pipeline, err := retrieval.NewExecutionPipelineBuilder[intent, struct{}, retrieval.NoExecutionMeta]().
		WithRoot(retrieval.RescueNode[intent, struct{}, retrieval.NoExecutionMeta]{
			Primary:   retrieval.BackendNode[intent, struct{}, retrieval.NoExecutionMeta]{Backend: primary},
			Secondary: retrieval.BackendNode[intent, struct{}, retrieval.NoExecutionMeta]{Backend: secondary},
		}).
		Build()
	if err != nil {
		t.Fatalf("Build(): %v", err)
	}

	result, err := pipeline.Execute(context.Background(), retrieval.Query[intent]{Read: retrieval.UnrestrictedRead(),
		Text: "hello",
		Options: retrieval.RetrieveOptions{
			TopK: defaultTopK,
			Vector: []float32{
				1,
				0,
				0,
			},
			Space: embedding.Space{
				Model:         "example",
				ModelRevision: "v1",
				Configuration: "host",
				VectorSpace:   "example",
				Dimension:     3,
				Metric:        embedding.Dot,
			},
		},
	})
	if err == nil {
		t.Fatal("Retrieve() error = nil, want primary error")
	}
	if !errors.Is(err, ragy.ErrUnavailable) {
		t.Fatalf("Retrieve() error = %v, want unavailable", err)
	}
	if !result.IsEmpty() {
		t.Fatalf("Documents() = %#v, want empty", result.Documents())
	}
}

// countingBackend observes whether rescue reached the secondary branch.
type countingBackend struct {
	stubBackend

	err   error
	calls int
}

func (b *countingBackend) Retrieve(
	ctx context.Context,
	q retrieval.Query[intent],
) (retrieval.ResultSet[struct{}], error) {
	b.calls++
	if b.err != nil {
		return retrieval.NewResultSet[struct{}](nil, retrieval.DocumentIDResolver[struct{}]{}), b.err
	}
	return b.stubBackend.Retrieve(ctx, q)
}

func TestRescueSearch_OnlyOrdinaryFailureReachesSecondary(t *testing.T) {
	schema, err := filter.NewSchema().Build()
	if err != nil {
		t.Fatalf("Build(): %v", err)
	}
	for name, tc := range map[string]struct {
		err   error
		calls int
	}{
		"unavailable": {err: ragy.ErrUnavailable, calls: 1},
		"denied":      {err: access.Protect(errors.New("revoked"))},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			primary := &countingBackend{schema: schema, err: tc.err}
			secondary := &countingBackend{
				schema: schema,
				docs: []retrieval.Document[struct{}]{
					{
						ScoreSemantics: "fixture-similarity",
						ScoreState:     retrieval.ScorePresent,
						ID:             "rescue",
						Content:        "hit",
						Score:          1,
					},
				},
			}
			pipeline, err := retrieval.NewExecutionPipelineBuilder[intent, struct{}, retrieval.NoExecutionMeta]().
				WithRoot(retrieval.RescueNode[intent, struct{}, retrieval.NoExecutionMeta]{
					Primary:   retrieval.BackendNode[intent, struct{}, retrieval.NoExecutionMeta]{Backend: primary},
					Secondary: retrieval.BackendNode[intent, struct{}, retrieval.NoExecutionMeta]{Backend: secondary},
				}).
				Build()
			if err != nil {
				t.Fatalf("Build(): %v", err)
			}
			// Act.
			result, err := pipeline.Execute(context.Background(), retrieval.Query[intent]{
				Read:    retrieval.UnrestrictedRead(),
				Text:    "hello",
				Options: retrieval.RetrieveOptions{TopK: defaultTopK},
			})
			// Assert.
			if primary.calls != 1 || secondary.calls != tc.calls || len(result.Documents()) != tc.calls {
				t.Fatalf("calls=%d/%d docs=%#v", primary.calls, secondary.calls, result.Documents())
			}
			if tc.calls == 0 && !access.IsProtectionFailure(err) {
				t.Fatalf("Execute() error = %v, want protection failure", err)
			}
			if tc.calls == 1 && err != nil {
				t.Fatalf("Execute() error = %v", err)
			}
		})
	}
}
