package main

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/examples/conformance/internal/task19"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
)

type docs = []retrieval.Document[task19.Meta]

func newWeights(t *testing.T, dense float64) *namedMerger {
	t.Helper()
	merger, err := newNamedMerger(task19.RRFK, branchWeight{lexicalBranch, 1}, branchWeight{denseBranch, dense})
	if err != nil {
		t.Fatal(err)
	}
	return merger
}

func TestNamedWeightsRejectInvalidConfiguration(t *testing.T) {
	for name, weights := range map[string][]branchWeight{
		"none": nil, "empty-name": {{"", 1}}, "duplicate": {{"a", 1}, {"a", 2}}, "zero": {{"a", 0}}, "negative": {{"a", -1}},
		"subnormal": {{"a", 5e-324}}, "overflow": {{"a", math.MaxFloat64}},
		"nan": {{"a", math.NaN()}}, "inf": {{"a", math.Inf(1)}}, "negative-inf": {{"a", math.Inf(-1)}},
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			_, err := newNamedMerger(task19.RRFK, weights...)
			// Assert.
			if !errors.Is(err, ragy.ErrInvalidArgument) {
				t.Fatal(err)
			}
		})
	}
	if _, err := newNamedMerger(0, branchWeight{"a", 1}); !errors.Is(err, ragy.ErrInvalidArgument) {
		t.Fatal("zero k accepted")
	}
}

func TestNamedFusionRejectsUnknownRepeatedAndConflictingInput(t *testing.T) {
	// Arrange.
	merger := newWeights(t, 2)
	notFinite := goodDocument("a")
	notFinite.Score = math.NaN()
	for name, sets := range map[string][]namedSet{
		"unknown":     {{"other", docs{goodDocument("a")}}},
		"unknown-set": {{"other", nil}},
		"repeated":    {{denseBranch, nil}, {denseBranch, docs{goodDocument("a")}}},
		"payload":     {{lexicalBranch, docs{goodDocument("a")}}, {denseBranch, docs{weakDocument("a")}}},
		"nan-score":   {{lexicalBranch, docs{notFinite}}},
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			got, err := merger.fuse(t.Context(), sets...)
			// Assert.
			if !errors.Is(err, ragy.ErrInvalidArgument) || got != nil {
				t.Fatalf("%v %v", got, err)
			}
		})
	}
}

// Only rank and branch name decide. Native scores on any scale cannot shift order.
func TestNamedFusionIgnoresNativeScaleAndKeepsWeightWhenBranchIsAbsent(t *testing.T) {
	// Arrange.
	merger := newWeights(t, 4)
	loud := goodDocument("l")
	loud.Score = 1e9
	quiet := goodDocument("d")
	quiet.Score = 1e-9
	lexical, dense := namedSet{lexicalBranch, docs{loud}}, namedSet{denseBranch, docs{quiet}}
	// Act.
	both, errBoth := merger.fuse(t.Context(), lexical, dense)
	swapped, errSwapped := merger.fuse(t.Context(), dense, lexical)
	alone, errAlone := merger.fuse(t.Context(), dense)
	none, errNone := merger.fuse(t.Context())
	// Assert.
	if err := errors.Join(errBoth, errSwapped, errAlone, errNone); err != nil {
		t.Fatal(err)
	}
	want := []string{"d", "l"}
	if !slices.Equal(documentIDs(both), want) || !slices.Equal(documentIDs(swapped), want) ||
		!slices.Equal(documentIDs(alone), want[:1]) || !none.IsEmpty() {
		t.Fatalf("%v %v %v", documentIDs(both), documentIDs(swapped), documentIDs(alone))
	}
	second := both.Documents()[1]
	if math.Abs(second.Score-0.25) > 1e-12 || second.ScoreState != retrieval.ScoreNormalized ||
		len(second.ObservedScores()) != 2 {
		t.Fatalf("%+v", second)
	}
}

// Equal weights reproduce the library fusion, so the experiment isolates weights.
func TestEqualNamedWeightsMatchReciprocalRankFusion(t *testing.T) {
	// Arrange.
	left := docs{goodDocument("a"), goodDocument("b"), goodDocument("c")}
	right := docs{goodDocument("c"), goodDocument("d")}
	library, err := retrieval.NewReciprocalRankFusion[task19.Meta](
		task19.RRFK,
		retrieval.DocumentIDResolver[task19.Meta]{},
	)
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	want, errWant := library.Merge(t.Context(), resultSet(left...), resultSet(right...))
	got, errGot := newWeights(t, 1).fuse(t.Context(), namedSet{lexicalBranch, left}, namedSet{denseBranch, right})
	// Assert.
	if errWant != nil || errGot != nil || !slices.Equal(documentIDs(want), documentIDs(got)) {
		t.Fatalf("%v %v want=%v got=%v", errWant, errGot, documentIDs(want), documentIDs(got))
	}
}

func TestBranchCountsRepeatedDocumentOnce(t *testing.T) {
	// Arrange. Counting b twice would lift it above a.
	branch := docs{goodDocument("a"), goodDocument("b"), goodDocument("b")}
	// Act.
	got, err := newWeights(t, 1).fuse(t.Context(), namedSet{denseBranch, branch})
	// Assert.
	if err != nil || !slices.Equal(documentIDs(got), []string{"a", "b"}) {
		t.Fatalf("%v", err)
	}
}

// nativeStub is a branch with the no-intent request used inside fusion.
type nativeStub struct {
	docs docs
	err  error
}

func (s *nativeStub) Schema() filter.Schema                 { return stubSchema() }
func (s *nativeStub) ReadCapabilities() access.Capabilities { return access.Capabilities{} }
func (s *nativeStub) Retrieve(
	context.Context,
	retrieval.Query[struct{}],
) (retrieval.ResultSet[task19.Meta], error) {
	return resultSet(s.docs...), s.err
}

// positional is the tempting adapter that assigns weights by argument order.
type positional struct{ weights []float64 }

func (p positional) Merge(
	ctx context.Context,
	sets ...retrieval.ResultSet[task19.Meta],
) (retrieval.ResultSet[task19.Meta], error) {
	names := []namedSet{}
	weights := []branchWeight{}
	for i, set := range sets {
		name := string(rune('a' + i))
		names = append(names, namedSet{name, set.Documents()})
		weights = append(weights, branchWeight{name, p.weights[i]})
	}
	merger, err := newNamedMerger(task19.RRFK, weights...)
	if err != nil {
		return nil, err
	}
	return merger.fuse(ctx, names...)
}

type nativePipeline = retrieval.ExecutionPipeline[struct{}, task19.Meta, retrieval.NoExecutionMeta]

func aggregate(t *testing.T, merger retrieval.ResultMerger[task19.Meta], branches ...boundBranch) *nativePipeline {
	t.Helper()
	nodes := []retrieval.ExecutionNode[struct{}, task19.Meta, retrieval.NoExecutionMeta]{}
	for _, branch := range branches {
		nodes = append(nodes, retrieval.BackendNode[struct{}, task19.Meta, retrieval.NoExecutionMeta]{Backend: branch})
	}
	pipeline, err := retrieval.NewExecutionPipelineBuilder[struct{}, task19.Meta, retrieval.NoExecutionMeta]().
		WithRoot(retrieval.AggregateNode[struct{}, task19.Meta, retrieval.NoExecutionMeta]{Nodes: nodes, Merger: merger}).
		Build()
	if err != nil {
		t.Fatal(err)
	}
	return pipeline
}

func nativeRequest() retrieval.Query[struct{}] {
	return retrieval.Query[struct{}]{
		Read:    retrieval.UnrestrictedRead(),
		Text:    question,
		Options: retrieval.RetrieveOptions{TopK: task19.CandidateLimit},
	}
}

// With lexical=9, dense=1, archive=5 the archive must outrank dense. Dropping the
// empty lexical branch gives positional weights 9 and 1 to dense and archive.
func TestMissingBranchShiftsPositionalButNotNamedWeights(t *testing.T) {
	// Arrange.
	const archive = "archive"
	lexical, dense, third := &nativeStub{}, &nativeStub{
		docs: docs{goodDocument("d")},
	}, &nativeStub{
		docs: docs{goodDocument("r")},
	}
	branches := []boundBranch{{lexicalBranch, lexical}, {denseBranch, dense}, {archive, third}}
	named, err := newNamedMerger(
		task19.RRFK,
		branchWeight{lexicalBranch, 9},
		branchWeight{denseBranch, 1},
		branchWeight{archive, 5},
	)
	if err != nil {
		t.Fatal(err)
	}
	for _, state := range []struct {
		name string
		err  error
	}{{"empty", nil}, {"failed", ragy.ErrUnavailable}} {
		t.Run(state.name, func(t *testing.T) {
			lexical.err = state.err
			// Act.
			shifted, shiftedErr := aggregate(t, positional{[]float64{9, 1, 5}}, branches...).
				Execute(withBranches(t.Context()), nativeRequest())
			kept, keptErr := aggregate(t, named, branches...).Execute(withBranches(t.Context()), nativeRequest())
			// Assert.
			if !slices.Equal(documentIDs(shifted.ResultSet), []string{"d", "r"}) {
				t.Fatalf("control no longer shows the shift: %v %v", documentIDs(shifted.ResultSet), shiftedErr)
			}
			if !slices.Equal(documentIDs(kept.ResultSet), []string{"r", "d"}) || !errors.Is(keptErr, state.err) {
				t.Fatalf("%v %v", documentIDs(kept.ResultSet), keptErr)
			}
			if _, partial := retrieval.AsPartialFailure[task19.Meta](keptErr); partial != (state.err != nil) {
				t.Fatalf("partial=%v err=%v", partial, keptErr)
			}
		})
	}
	t.Run("recovered", func(t *testing.T) {
		lexical.err, lexical.docs = nil, docs{goodDocument("l")}
		// Act.
		got, err := aggregate(t, named, branches...).Execute(withBranches(t.Context()), nativeRequest())
		// Assert.
		if err != nil || !slices.Equal(documentIDs(got.ResultSet), []string{"l", "r", "d"}) {
			t.Fatalf("%v %v", documentIDs(got.ResultSet), err)
		}
	})
}

func TestAggregateBindingRejectsUnknownUnboundAndDeniedBranches(t *testing.T) {
	// Arrange.
	hit := &nativeStub{docs: docs{goodDocument("a")}}
	denied := &nativeStub{err: access.Protect(errors.New("revoked"))}
	named := newWeights(t, 1)
	for name, tc := range map[string]struct {
		ctx      func(context.Context) context.Context
		branches []boundBranch
		want     error
	}{
		"unknown":  {withBranches, []boundBranch{{lexicalBranch, hit}, {"other", hit}}, ragy.ErrInvalidArgument},
		"repeated": {withBranches, []boundBranch{{lexicalBranch, hit}, {lexicalBranch, hit}}, ragy.ErrInvalidArgument},
		"unbound":  {func(ctx context.Context) context.Context { return ctx }, []boundBranch{{lexicalBranch, hit}, {denseBranch, hit}}, ragy.ErrInvalidArgument},
		"denied":   {withBranches, []boundBranch{{lexicalBranch, hit}, {denseBranch, denied}}, denied.err},
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			got, err := aggregate(t, named, tc.branches...).Execute(tc.ctx(t.Context()), nativeRequest())
			// Assert.
			if !errors.Is(err, tc.want) {
				t.Fatalf("got %v, want %v", err, tc.want)
			}
			if name == "denied" && (!access.IsProtectionFailure(err) || !got.ResultSet.IsEmpty()) {
				t.Fatalf("%v %v", documentIDs(got.ResultSet), err)
			}
		})
	}
}

// Node order that differs from weight order cannot swap weights silently.
func TestAggregateRejectsMisplacedResult(t *testing.T) {
	// Arrange.
	branches := []boundBranch{
		{
			denseBranch,
			&nativeStub{docs: docs{goodDocument("d")}},
		},
		{lexicalBranch, &nativeStub{docs: docs{goodDocument("l")}}},
	}
	// Act.
	_, err := aggregate(t, newWeights(t, 1), branches...).Execute(withBranches(t.Context()), nativeRequest())
	// Assert.
	if !errors.Is(err, ragy.ErrProtocol) {
		t.Fatal(err)
	}
}
