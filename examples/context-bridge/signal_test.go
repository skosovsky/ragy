package bridge

import (
	"errors"
	"testing"

	"github.com/skosovsky/memy"

	"github.com/skosovsky/ragy/retrieval"
)

func TestApplicationAndNativeScores(t *testing.T) {
	// Arrange. The third observation has a different scale and lies outside the cap.
	s := search[string]{scale: "native", items: []mapped[string]{
		{ordinal: 1, ref: Reference{RecordID: "b"}, doc: retrieval.Document[string]{ScoreState: retrieval.ScoreAbsent}},
		{
			ordinal: 2,
			ref:     Reference{RecordID: "a"},
			doc:     retrieval.Document[string]{ScoreState: retrieval.ScorePresent, ScoreSemantics: "native"},
		},
		{
			ordinal: 3,
			doc:     retrieval.Document[string]{ScoreState: retrieval.ScorePresent, ScoreSemantics: "other", Score: 9},
		},
	}}
	// Act.
	got, err := s.Search(t.Context(), s.scope, "", memy.SearchOptions{MaxCandidates: 2})
	rejected, bad := s.Search(t.Context(), s.scope, "", memy.SearchOptions{MaxCandidates: 3})
	// Assert.
	if err != nil || !got.CandidatesTruncated || len(got.Candidates) != 2 {
		t.Fatal(err, got)
	}
	for i, c := range got.Candidates {
		if c.RecordID != []string{"b", "a"}[i] || c.Score != memy.ScoreOf([]float64{1, 0.5}[i]) ||
			len(c.Signals) != 1 ||
			c.Signals[0].Rank != i+1 ||
			c.Signals[0].Score != (memy.Score{Present: i == 1}) {
			t.Fatal(c)
		}
	}
	if !errors.Is(bad, memy.ErrUnsupported) || len(rejected.Candidates) != 0 {
		t.Fatal(bad, rejected)
	}
}

func TestSparseRanks(t *testing.T) {
	// Arrange.
	s := search[string]{
		items: []mapped[string]{
			{ordinal: 2, doc: retrieval.Document[string]{Rank: 2}},
			{ordinal: 5, doc: retrieval.Document[string]{Rank: 5}},
		},
	}
	// Act.
	r, err := s.Search(t.Context(), s.scope, "", memy.SearchOptions{MaxCandidates: 2})
	// Assert.
	if err != nil || len(r.Candidates) != 2 || r.Candidates[0].Score != memy.ScoreOf(0.5) ||
		r.Candidates[1].Score != memy.ScoreOf(0.2) {
		t.Fatal(r, err)
	}
}
