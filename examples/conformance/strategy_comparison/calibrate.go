package main

import (
	"cmp"
	"math"
	"slices"

	"github.com/skosovsky/ragy/examples/conformance/internal/task19"
)

type trial struct {
	Parameters parameters     `json:"parameters"`
	Metrics    task19.Metrics `json:"metrics"`
}

// calibration keeps every tried value, not only the winner. Trials are ordered
// from best to worst by the rule written in the contract before execution.
type calibration struct {
	Predicate []trial    `json:"predicate"`
	Weights   []trial    `json:"weights"`
	Selected  parameters `json:"selected"`
}

func calibrate(in task19.Inputs, local task19.Corpus) calibration {
	out := calibration{}
	measure := func(p parameters, profile string) trial {
		_, metrics := task19.Evaluate(in, []string{profile}, runner{local: local, parameters: p}.run)
		return trial{Parameters: p, Metrics: metrics[profile]}
	}
	for _, shared := range []int{1, 2, 3, 4} {
		for _, prefix := range []int{0, 4, 5, 6} {
			p := parameters{Rule: predicate{Shared: shared, Prefix: prefix}, DenseWeight: 1}
			out.Predicate = append(out.Predicate, measure(p, assessedProfile))
		}
	}
	slices.SortStableFunc(out.Predicate, func(a, b trial) int {
		return cmp.Or(
			cmp.Compare(a.Metrics.NoAnswerErrors, b.Metrics.NoAnswerErrors),
			cmp.Compare(b.Metrics.CompleteCases, a.Metrics.CompleteCases),
			cmp.Compare(a.Parameters.Rule.Shared, b.Parameters.Rule.Shared),
			cmp.Compare(strictness(b.Parameters.Rule), strictness(a.Parameters.Rule)),
		)
	})
	out.Selected.Rule = out.Predicate[0].Parameters.Rule
	for _, weight := range []float64{0.25, 0.5, 1, 2, 4} {
		p := parameters{Rule: out.Selected.Rule, DenseWeight: weight}
		out.Weights = append(out.Weights, measure(p, namedProfile))
	}
	slices.SortStableFunc(out.Weights, func(a, b trial) int {
		return cmp.Or(
			cmp.Compare(b.Metrics.CompleteCases, a.Metrics.CompleteCases),
			cmp.Compare(b.Metrics.Recall, a.Metrics.Recall),
			cmp.Compare(b.Metrics.NDCG, a.Metrics.NDCG),
			cmp.Compare(distance(a.Parameters.DenseWeight), distance(b.Parameters.DenseWeight)),
		)
	})
	out.Selected.DenseWeight = out.Weights[0].Parameters.DenseWeight
	return out
}

// strictness treats exact equality as the longest prefix.
func strictness(p predicate) int {
	if p.Prefix == 0 {
		return math.MaxInt
	}
	return p.Prefix
}

func distance(weight float64) float64 { return math.Abs(math.Log2(weight)) }
