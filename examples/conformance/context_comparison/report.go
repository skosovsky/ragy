package main

import (
	"fmt"
	"slices"
	"time"
)

const (
	profileSingle    = "single"
	profilePath      = "heading-path"
	profileNeighbors = "neighbors"
	profileParent    = "parent"

	outcomeComplete = "complete"
	outcomeFailed   = "failed"
	partMissing     = "missing"
	percentile      = 95
	percent         = 100
)

func profiles() []string {
	return []string{profileSingle, profilePath, profileNeighbors, profileParent}
}

type partState struct {
	ID    string `json:"part_id"`
	Kind  string `json:"kind"`
	State string `json:"state"`
}

// row is one question under one profile. A failed row has no evidence.
type row struct {
	Query            string        `json:"query"`
	Profile          string        `json:"profile"`
	Outcome          string        `json:"outcome"`
	Error            string        `json:"error,omitempty"`
	Hits             []hit         `json:"hits,omitempty"`
	Windows          []window      `json:"windows,omitempty"`
	Missing          []string      `json:"missing_sources,omitempty"`
	Skipped          int           `json:"skipped_hits,omitempty"`
	Parts            []partState   `json:"parts,omitempty"`
	RequestBytes     int64         `json:"request_bytes,omitempty"`
	FalseQuotes      int           `json:"false_quotes,omitempty"`
	AccessViolations int           `json:"access_violations,omitempty"`
	Lookups          int           `json:"source_lookups,omitempty"`
	Checks           int           `json:"delivery_checks,omitempty"`
	Elapsed          time.Duration `json:"elapsed_nanos"`
}

func (r row) complete() bool {
	return r.Outcome == outcomeComplete && len(r.Parts) > 0 && r.lost() == 0
}

func (r row) lost() int {
	n := 0
	for _, p := range r.Parts {
		if p.State != "confirmed" {
			n++
		}
	}
	return n
}

type summary struct {
	Questions        int           `json:"questions"`
	Complete         int           `json:"complete_questions"`
	ConfirmedCaveats int           `json:"confirmed_caveats"`
	LostParts        int           `json:"lost_parts"`
	FalseQuotes      int           `json:"false_quotes"`
	AccessViolations int           `json:"access_violations"`
	Failures         int           `json:"failures"`
	MeanBytes        float64       `json:"mean_request_bytes"`
	MaxBytes         int64         `json:"max_request_bytes"`
	Lookups          int           `json:"source_lookups"`
	Checks           int           `json:"delivery_checks"`
	P95              time.Duration `json:"p95_nanos"`
}

type decision struct {
	Profile string   `json:"profile"`
	Promote bool     `json:"promote"`
	Reasons []string `json:"reasons,omitempty"`
	Gained  []string `json:"gained_questions"`
	Lost    []string `json:"lost_questions"`
}

type evaluation struct {
	Schema     string             `json:"schema_version"`
	Split      string             `json:"split"`
	Limits     map[string]int     `json:"limits"`
	Rows       []row              `json:"rows"`
	Summaries  map[string]summary `json:"summaries"`
	Decisions  []decision         `json:"decisions"`
	Limitation string             `json:"limitation"`
}

func evaluate(split string, rows []row) evaluation {
	out := evaluation{
		Schema: "context-comparison/v1", Split: split, Rows: rows, Summaries: map[string]summary{},
		Limits: map[string]int{
			"chunk_runes": chunkRunes, "top_k": searchTopK, "neighbors_each_side": neighborCount,
			"parents": parentLimit, "request_bytes": requestBytes,
		},
		Limitation: "Synthetic Russian rental texts, local BM25, one author of data and code. " +
			"No model answers were measured.",
	}
	for _, p := range profiles() {
		out.Summaries[p] = summarize(selectRows(rows, p))
	}
	for _, p := range profiles()[1:] {
		out.Decisions = append(out.Decisions, decide(selectRows(rows, profileSingle), selectRows(rows, p)))
	}
	return out
}

func selectRows(rows []row, profile string) []row {
	return slices.DeleteFunc(slices.Clone(rows), func(r row) bool { return r.Profile != profile })
}

func summarize(rows []row) summary {
	out := summary{Questions: len(rows)}
	times := make([]time.Duration, 0, len(rows))
	total := int64(0)
	for _, r := range rows {
		if r.complete() {
			out.Complete++
		}
		if r.Outcome != outcomeComplete {
			out.Failures++
		}
		for _, p := range r.Parts {
			if p.Kind == "caveat" && p.State == "confirmed" {
				out.ConfirmedCaveats++
			}
		}
		out.LostParts += r.lost()
		out.FalseQuotes += r.FalseQuotes
		out.AccessViolations += r.AccessViolations
		out.Lookups += r.Lookups
		out.Checks += r.Checks
		out.MaxBytes = max(out.MaxBytes, r.RequestBytes)
		total += r.RequestBytes
		times = append(times, r.Elapsed)
	}
	if len(rows) > 0 {
		out.MeanBytes = float64(total) / float64(len(rows))
		slices.Sort(times)
		out.P95 = times[(len(times)*percentile+percent-1)/percent-1]
	}
	return out
}

// decide applies the rule fixed before the first run. Rows follow question order.
func decide(base, candidate []row) decision {
	out := decision{Gained: []string{}, Lost: []string{}}
	if len(candidate) == 0 || len(base) != len(candidate) {
		out.Reasons = []string{"incomparable runs"}
		return out
	}
	out.Profile = candidate[0].Profile
	for i, r := range candidate {
		if r.Query != base[i].Query {
			out.Reasons = []string{"incomparable runs"}
			return out
		}
		switch {
		case r.complete() && !base[i].complete():
			out.Gained = append(out.Gained, r.Query)
		case !r.complete() && base[i].complete():
			out.Lost = append(out.Lost, r.Query)
		}
	}
	s, b := summarize(candidate), summarize(base)
	if s.Complete <= b.Complete {
		out.Reasons = append(out.Reasons, fmt.Sprintf("complete questions %d, baseline %d", s.Complete, b.Complete))
	}
	if s.LostParts > 0 {
		out.Reasons = append(out.Reasons, fmt.Sprintf("lost mandatory parts: %d", s.LostParts))
	}
	if s.FalseQuotes+s.AccessViolations+s.Failures > 0 {
		out.Reasons = append(out.Reasons, fmt.Sprintf("false quotes %d, access violations %d, failures %d",
			s.FalseQuotes, s.AccessViolations, s.Failures))
	}
	out.Promote = len(out.Reasons) == 0
	return out
}
