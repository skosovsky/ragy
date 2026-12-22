package task19

import (
	"math"
	"slices"
)

// MaxP95Millis is fixed before measurement and excludes index preparation.
const MaxP95Millis = 100.0

const minRecallGain = 0.05

const nanosPerMilli = 1e6

const p95Quantile = 0.95

// PromotionRule selects the quality condition; delivery and cost apply to both.
type PromotionRule string

const (
	// RankingRule replaces a ranking and requires Qualifies.
	RankingRule PromotionRule = "ranking"
	// RepeatSearchRule adds a search and requires more completely delivered cases.
	RepeatSearchRule PromotionRule = "repeat-search"
	// AbstentionRule adds a local assessment of the same result and requires fewer
	// false deliveries without losing a complete case.
	AbstentionRule PromotionRule = "abstention"
)

// Comparison declares one hypothesis before execution.
type Comparison struct {
	Candidate string        `json:"candidate"`
	Baseline  string        `json:"baseline"`
	Rule      PromotionRule `json:"rule"`
}

// PartLoss names one mandatory part that a final request did not confirm.
type PartLoss struct {
	Query  string `json:"query"`
	Repeat int    `json:"repeat"`
	Part   string `json:"part_id"`
	State  string `json:"state"`
}

// Promotion keeps the numeric diagnostic separate from the permission to promote.
type Promotion struct {
	Comparison

	Numeric   bool       `json:"numeric"`
	Quality   bool       `json:"quality"`
	Required  bool       `json:"required_delivery"`
	Cost      bool       `json:"cost_and_access"`
	Promote   bool       `json:"promote"`
	Reasons   []string   `json:"reasons,omitempty"`
	LostParts []PartLoss `json:"lost_parts,omitempty"`
}

// Decide applies three independent criteria. An average cannot offset one lost part.
func Decide(c Comparison, metrics map[string]Metrics) Promotion {
	p := Promotion{Comparison: c}
	candidate, haveCandidate := metrics[c.Candidate]
	baseline, haveBaseline := metrics[c.Baseline]
	if !haveCandidate || !haveBaseline {
		p.Reasons = append(p.Reasons, "candidate or baseline was not measured")
		return p
	}
	p.Numeric = Qualifies(candidate, baseline)
	switch c.Rule {
	case RankingRule:
		p.Quality = p.Numeric
	case RepeatSearchRule:
		p.Quality = candidate.CompleteCases > baseline.CompleteCases &&
			candidate.NoAnswerErrors <= baseline.NoAnswerErrors &&
			candidate.Failures <= baseline.Failures
	case AbstentionRule:
		p.Quality = candidate.NoAnswerErrors < baseline.NoAnswerErrors &&
			candidate.CompleteCases >= baseline.CompleteCases &&
			candidate.RetrievalCalls <= baseline.RetrievalCalls &&
			candidate.Failures <= baseline.Failures
	}
	p.LostParts = candidate.LostParts
	p.Required = candidate.RequiredCases > 0 && len(candidate.LostParts) == 0 &&
		candidate.CompleteCases == candidate.RequiredCases
	p.Cost = candidate.PolicyKnown && candidate.Violations == 0 && candidate.P95Millis <= MaxP95Millis
	for _, check := range []struct {
		ok     bool
		reason string
	}{
		{p.Quality, "quality rule not met: " + string(c.Rule)},
		{p.Required, "a mandatory part is not confirmed in the final request"},
		{p.Cost, "resource, access or p95 limit not met"},
	} {
		if !check.ok {
			p.Reasons = append(p.Reasons, check.reason)
		}
	}
	p.Promote = len(p.Reasons) == 0
	return p
}

// lostParts compares one execution with the annotation, never with its own claims.
func lostParts(required []RequiredPart, row Row, query string, repeat int) []PartLoss {
	var out []PartLoss
	for _, part := range required {
		state := PartMissing
		seen := 0
		for _, got := range row.Required {
			if got.PartID == part.PartID && got.DocumentID == part.DocumentID {
				state = got.State
				seen++
			}
		}
		if seen > 1 {
			state = PartUnknown
		}
		if state != PartConfirmed {
			out = append(out, PartLoss{Query: query, Repeat: repeat, Part: part.PartID, State: state})
		}
	}
	return out
}

func p95Millis(nanos []int64) float64 {
	if len(nanos) == 0 {
		return 0
	}
	slices.Sort(nanos)
	rank := int(math.Ceil(p95Quantile*float64(len(nanos)))) - 1
	return float64(nanos[rank]) / nanosPerMilli
}

// Search states keep an empty result apart from an insufficient one. A failure is
// reported by Row.Outcome and never as either state.
const (
	StateEmpty        = "empty"
	StateInsufficient = "insufficient"
	StateSufficient   = "sufficient"
)

// StateOf classifies one completed successful read.
func StateOf(documents int, sufficient bool) string {
	switch {
	case documents == 0:
		return StateEmpty
	case sufficient:
		return StateSufficient
	}
	return StateInsufficient
}

func caseCounts(required Requirements, incomplete map[string]bool) (int, int) {
	complete := 0
	for _, q := range required.Queries {
		if !incomplete[q.QueryID] {
			complete++
		}
	}
	return len(required.Queries), complete
}
