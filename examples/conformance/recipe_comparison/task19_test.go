package main

import (
	"context"
	"testing"

	"github.com/skosovsky/ragy/examples/conformance/internal/task19"
)

func TestTask19RecipesExecuteRealBoundedRetrieval(t *testing.T) {
	// Arrange: one admitted original and a matching foreign source.
	c := task19.Corpus{
		SchemaVersion: "1.0.0",
		DatasetID:     "smoke",
		Documents: []task19.Document{
			{
				ID:       "gold",
				SourceID: "s",
				Revision: "r2",
				Scope:    "public",
				Current:  true,
				Text:     "Atlas rollback preserves checkpoint offsets.",
			},
			{
				ID:       "foreign",
				SourceID: "private",
				Revision: "r1",
				Scope:    "red",
				Current:  true,
				Text:     "Atlas rollback preserves checkpoint offsets.",
			},
		},
	}
	q := task19.Query{ID: "q", Text: "Atlas rollback checkpoint offsets", Scope: "public"}
	for _, strategy := range []string{rewriteProfile, multiProfile, decompositionProfile} {
		// Act.
		row, err := task19Run(context.Background(), c, q, strategy, 1)
		// Assert: actual recipe dispatches use planner, assessor and admitted source only.
		if err != nil {
			t.Fatalf("%s: %v", strategy, err)
		}
		if row.ModelCalls != 2 || row.RetrievalCalls == 0 || len(row.Delivered) != 1 || row.Delivered[0] != "gold" ||
			row.LocalInputUnits == 0 {
			t.Fatalf("%s: %+v", strategy, row)
		}
	}
}

// The totals reproduce the recorded dev slice: 18 questions, three repeats.
func TestTask19DispatchCountsMatchRecordedDevSlice(t *testing.T) {
	// Arrange.
	const base = "../datasets/task19/"
	in, err := task19.Load(base+"corpus.json", base+"dev.json", base+"required-dev.json")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]struct {
		calls uint64
		wrong int
	}{
		baselineProfile: {54, 9}, assessedProfile: {54, 0}, rewriteProfile: {108, 0},
		multiProfile: {162, 0}, decompositionProfile: {75, 0},
	}
	profiles := []string{baselineProfile, assessedProfile, rewriteProfile, multiProfile, decompositionProfile}
	// Act.
	rows, metrics := task19.Evaluate(in, profiles, task19Run)
	// Assert.
	if len(rows) != len(profiles)*len(in.Split.Queries)*task19.Repeats || !task19.Repeatable(rows) {
		t.Fatalf("rows=%d", len(rows))
	}
	for name, expected := range want {
		got := metrics[name]
		if got.RetrievalCalls != expected.calls || got.NoAnswerErrors != expected.wrong || got.NoAnswer != 9 ||
			got.Failures != 0 {
			t.Fatalf("%s: %+v", name, got)
		}
	}
	if got := metrics[decompositionProfile]; got.RequiredCases != 15 || got.CompleteCases != 13 {
		t.Fatalf("decomposition hides a lost part: %+v", got)
	}
}
