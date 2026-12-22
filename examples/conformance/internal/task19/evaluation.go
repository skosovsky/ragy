package task19

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"runtime"
	"slices"
	"sync"
	"time"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

// Row is one actual execution, with failures retained as empty rankings.
const failedOutcome = "failed"

type Row struct {
	Required           []PartState        `json:"required_parts,omitempty"`
	BodySHA256         string             `json:"final_body_sha256,omitempty"`
	Branches           []string           `json:"branches,omitempty"`
	SearchState        string             `json:"search_state,omitempty"`
	FailureKind        string             `json:"failure_kind,omitempty"`
	PartialDelivery    bool               `json:"partial_document_delivery"`
	DeliveryUncertain  bool               `json:"delivery_uncertain"`
	RecipeOutcome      string             `json:"recipe_outcome,omitempty"`
	StopReason         string             `json:"stop_reason,omitempty"`
	Sufficiency        *bool              `json:"host_sufficiency,omitempty"`
	DispatchCandidates []int              `json:"dispatch_candidate_counts"`
	GraphContributors  []source.Reference `json:"graph_contributors,omitempty"`
	GraphPublication   string             `json:"graph_publication,omitempty"`
	CandidateIDs       []string           `json:"candidate_ids,omitempty"`
	EncoderCalls       uint64             `json:"local_encoder_calls"`
	RerankerCalls      uint64             `json:"local_reranker_calls"`
	Query              string             `json:"query"`
	Strategy           string             `json:"strategy"`
	Repeat             int                `json:"repeat"`
	Retrieved          []string           `json:"retrieved"`
	Delivered          []string           `json:"delivered"`
	Sources            []source.Locator   `json:"sources"`
	Publication        string             `json:"publication"`
	Scope              string             `json:"scope"`
	Outcome            string             `json:"outcome"`
	Error              string             `json:"error,omitempty"`
	RetrievalCalls     uint64             `json:"retrieval_calls"`
	ModelCalls         uint64             `json:"model_calls"`
	LocalInputUnits    uint64             `json:"local_input_units"`
	LocalOutputUnits   uint64             `json:"local_output_units"`
	UsageKnown         bool               `json:"local_usage_known"`
	BillingState       string             `json:"provider_billing_state"`
	ContextUnits       int64              `json:"full_context_utf8_bytes"`
	Nanos              int64              `json:"elapsed_nanos"`
	PreparationNanos   int64              `json:"index_preparation_nanos"`
	ScopeViolations    int                `json:"scope_violations"`
	StaleViolations    int                `json:"stale_violations"`
	CitationViolations int                `json:"citation_violations"`
}
type Metrics struct {
	Answerable        int        `json:"answerable_denominator"`
	NoAnswer          int        `json:"no_answer_denominator"`
	Recall            float64    `json:"recall_at_3"`
	MRR               float64    `json:"mrr_at_3"`
	NDCG              float64    `json:"ndcg_at_3"`
	RetrievedCoverage float64    `json:"retrieved_coverage"`
	DeliveredCoverage float64    `json:"delivered_coverage"`
	NoAnswerErrors    int        `json:"no_answer_errors"`
	Abstentions       int        `json:"no_answer_abstentions"`
	Failures          int        `json:"failures"`
	Violations        int        `json:"violations"`
	PolicyKnown       bool       `json:"policy_known_compliant"`
	RequiredCases     int        `json:"required_cases"`
	CompleteCases     int        `json:"complete_cases"`
	RetrievalCalls    uint64     `json:"retrieval_calls"`
	ModelCalls        uint64     `json:"model_calls"`
	P95Millis         float64    `json:"p95_ms"`
	LostParts         []PartLoss `json:"lost_parts,omitempty"`
}
type Report struct {
	RankingRepeatable    bool               `json:"ranking_repeatable"`
	NumericQualification map[string]bool    `json:"numeric_qualification"`
	Promotions           []Promotion        `json:"promotions"`
	RequiredDigest       string             `json:"required_digest"`
	GoVersion            string             `json:"go_version"`
	CommandArguments     []string           `json:"command_arguments"`
	FreezeSHA256         string             `json:"freeze_sha256"`
	FreezeManifest       json.RawMessage    `json:"freeze_manifest,omitempty"`
	Schema               string             `json:"schema"`
	DatasetID            string             `json:"dataset_id"`
	Split                string             `json:"split"`
	CorpusDigest         string             `json:"corpus_digest"`
	SplitDigest          string             `json:"split_digest"`
	Profile              string             `json:"execution_profile"`
	Policy               map[string]any     `json:"configuration"`
	Rows                 []Row              `json:"rows"`
	Metrics              map[string]Metrics `json:"metrics"`
	Default              string             `json:"default"`
	Limitation           string             `json:"limitation"`
}
type Run func(context.Context, Corpus, Query, string, int) (Row, error)

func Policy() map[string]any {
	//nolint:gosec // Fixed profile identities are public accounting descriptions, not secrets.
	return map[string]any{
		"top_k":                            TopK,
		"candidate_limit":                  CandidateLimit,
		"candidate_limit_semantics":        "per-retrieval-dispatch materialized originals; union deduplicated",
		"whole_attempt_candidate_universe": UniverseLimit,
		"retrieval_slots":                  RetrievalSlots,
		"model_slots":                      ModelSlots,
		"full_context_utf8_bytes":          ContextBytes,
		"deadline_nanos":                   int64(Deadline),
		"repeats":                          Repeats,
		"local_input_bytes_cap":            InputBytes,
		"local_output_bytes_cap":           OutputBytes,
		"tokenizer":                        "serialized-bytes/v1 (UTF8 text plus float32 vector/tensor payloads, not provider tokens)",
		"model":                            "deterministic-host-script/v1",
		"encoder":                          "sha256-token-64-sign-bits/v1",
		"seed":                             "no RNG; exact deterministic algorithms",
		"provider":                         "none",
		"usage_source":                     "in-process dispatch counters and complete serialized-byte counters",
		"billing":                          "no provider invoked; provider prices unavailable",
		"max_p95_millis":                   MaxP95Millis,
		"ranking_rule":                     "Recall gain >=0.05; no MRR/nDCG decline; no added no-answer/failures; zero violations; equal known policy compliance",
		"required_rule":                    "every annotated part confirmed in every final request; relevance labels are not requirements; averages never offset a loss",
		"cost_rule":                        "every execution within limits and access; p95 of elapsed minus index preparation within max_p95_millis",
		"repeat_search_rule":               "more complete required cases at the same upper limits; no added no-answer errors or failures",
		"abstention_rule":                  "fewer no-answer errors for the same searches; no fewer complete required cases; no added failures",
		"promotion":                        "all applicable rules together; numeric_qualification alone is diagnostic; local results never change a default",
	}
}

// Options selects inputs and hypotheses. Comparisons are declared before execution.
type Options struct {
	CorpusPath, SplitPath, RequiredPath, Output string

	Strategies  []string
	Comparisons []Comparison
	Limitation  string
	Run         Run
}

const syntheticLimitation = "Host-authored graph facts, scripted planner/assessor and hash vectors are deterministic local consumer profiles, not provider or LLM effectiveness. No final answer judge, agent injection immunity or stochastic confidence intervals; repeats are not independent questions. Tensor is candidate-only. Baseline stays universal default even if a hypothesis is promoted."

// Execute measures every declared row, including failures, and writes one report.
func Execute(o Options) error {
	in, err := Load(o.CorpusPath, o.SplitPath, o.RequiredPath)
	if err != nil {
		return err
	}
	report := Report{
		CommandArguments: slices.Clone(os.Args[1:]),
		GoVersion:        runtime.Version(),
		Schema:           "task19-evaluation/v2",
		DatasetID:        in.Corpus.DatasetID,
		Split:            in.Split.Split,
		CorpusDigest:     Digest(in.raw[0]),
		SplitDigest:      Digest(in.raw[1]),
		RequiredDigest:   Digest(in.raw[2]),
		Profile:          "deterministic-local-consumer/library-composition",
		Policy:           Policy(),
		Default:          "baseline",
		Limitation:       syntheticLimitation + o.Limitation,
	}
	manifest, err := CheckFreeze(in)
	if err != nil {
		return err
	}
	if manifest != nil {
		report.FreezeSHA256, report.FreezeManifest = Digest(manifest), manifest
	}
	if setup, ok := PreparedSetup(in.Corpus); ok {
		report.Policy["managed_index_setup"] = setup
	}
	setupMu.Lock()
	maps.Copy(report.Policy, extraSetups)
	setupMu.Unlock()
	report.Rows, report.Metrics = Evaluate(in, o.Strategies, o.Run)
	report.RankingRepeatable = Repeatable(report.Rows)
	report.NumericQualification = map[string]bool{}
	for _, c := range o.Comparisons {
		p := Decide(c, report.Metrics)
		report.Promotions = append(report.Promotions, p)
		report.NumericQualification[c.Candidate+" vs "+c.Baseline] = p.Numeric
	}
	encoded, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(o.Output, append(encoded, '\n'), 0o600)
}

// CheckFreeze returns the verified manifest. A holdout split requires one before
// any index preparation or search.
func CheckFreeze(in Inputs) ([]byte, error) {
	freezePath := os.Getenv("RAGY_TASK19_FREEZE")
	if freezePath == "" {
		if in.Split.Split == "holdout" {
			return nil, errors.New("holdout requires RAGY_TASK19_FREEZE manifest")
		}
		return nil, nil
	}
	//nolint:gosec // Explicit host-selected manifest path, never retrieved source text.
	f, err := os.ReadFile(freezePath)
	if err != nil {
		return nil, err
	}
	return f, VerifyFreeze(f, in)
}

// Evaluate executes every strategy, repeat and question without writing a report.
func Evaluate(in Inputs, strategies []string, run Run) ([]Row, map[string]Metrics) {
	rows := executeRows(in, strategies, run)
	return rows, Measure(in.Split, in.Required, rows, strategies)
}

func executeRows(in Inputs, strategies []string, run Run) []Row {
	var rows []Row
	for _, strategy := range strategies {
		for repeat := 1; repeat <= Repeats; repeat++ {
			for _, q := range in.Split.Queries {
				q.Required = in.Required.For(q.ID)
				rows = append(rows, executeRow(in.Corpus, q, strategy, repeat, run))
			}
		}
	}
	return rows
}

func executeRow(c Corpus, q Query, strategy string, repeat int, run Run) Row {
	ctx, cancel := context.WithTimeout(context.Background(), Deadline)
	defer cancel()
	start := time.Now()
	row, err := run(ctx, c, q, strategy, repeat)
	elapsed := time.Since(start).Nanoseconds()
	if err != nil {
		row = failedRow(row, err)
	}
	row.Nanos = elapsed
	row.Query, row.Strategy, row.Repeat, row.Scope = q.ID, strategy, repeat, q.Scope
	row.SearchState = assessedState(row)
	if row.Outcome == "" {
		row.Outcome = "complete"
	}
	Audit(c, q, &row)
	return row
}

// failedRow keeps the accounting of a failed attempt. It copies named fields, so
// evidence of any strategy, including one added later, is left out.
func failedRow(row Row, err error) Row {
	return Row{
		Outcome:            failedOutcome,
		Error:              err.Error(),
		FailureKind:        failureKind(err),
		Branches:           row.Branches,
		DispatchCandidates: row.DispatchCandidates,
		RetrievalCalls:     row.RetrievalCalls,
		ModelCalls:         row.ModelCalls,
		EncoderCalls:       row.EncoderCalls,
		RerankerCalls:      row.RerankerCalls,
		LocalInputUnits:    row.LocalInputUnits,
		LocalOutputUnits:   row.LocalOutputUnits,
		UsageKnown:         row.UsageKnown,
		BillingState:       row.BillingState,
		PreparationNanos:   row.PreparationNanos,
	}
}

// assessedState is empty unless this successful attempt was assessed locally.
func assessedState(row Row) string {
	if row.Sufficiency == nil {
		return ""
	}
	return StateOf(len(row.CandidateIDs), *row.Sufficiency)
}

// Prepared excludes per-request BM25 construction from the reported search time.
func (r *Row) Prepared(started time.Time) { r.PreparationNanos += time.Since(started).Nanoseconds() }

// failureKind keeps denial, cancellation, timeout and partial reads apart from an
// ordinary failure. None of them is an empty successful search.
func failureKind(err error) string {
	switch {
	case errors.Is(err, context.Canceled):
		return "canceled"
	case errors.Is(err, context.DeadlineExceeded):
		return "deadline"
	case errors.Is(err, retrieval.ErrArtifactLimit):
		// The renderer marks its limit as non-skippable, but no right was denied.
		return "limit"
	case access.IsProtectionFailure(err):
		return "protection"
	}
	if _, partial := retrieval.AsPartialFailure[Meta](err); partial {
		return "partial"
	}
	return "error"
}
func Eligible(c Corpus, q Query) []Document {
	out := []Document{}
	for _, d := range c.Documents {
		if d.Current && (d.Scope == PublicScope || d.Scope == q.Scope) {
			out = append(out, d)
		}
	}
	return out
}
func Validate(c Corpus, s Split) error {
	if !knownSchema(c.SchemaVersion) || s.SchemaVersion != c.SchemaVersion {
		return errors.New("unsupported dataset schema version")
	}
	if c.DatasetID == "" || c.DatasetID != s.DatasetID || len(c.Documents) == 0 || len(s.Queries) == 0 {
		return errors.New("invalid dataset identity")
	}
	docs := map[string]Document{}
	for _, d := range c.Documents {
		if _, ok := docs[d.ID]; ok || d.ID == "" || d.SourceID == "" || d.Revision == "" || d.Scope == "" {
			return errors.New("invalid document")
		}
		docs[d.ID] = d
	}
	seen := map[string]bool{}
	for _, q := range s.Queries {
		if seen[q.ID] || q.ID == "" || q.Scope == "" || q.Answerable != (len(q.Qrels) > 0) {
			return errors.New("invalid query")
		}
		seen[q.ID] = true
		rels := map[string]bool{}
		for _, r := range q.Qrels {
			d, ok := docs[r.DocumentID]
			if !ok || !d.Current || (d.Scope != PublicScope && d.Scope != q.Scope) || rels[r.DocumentID] ||
				r.Grade < 1 ||
				r.Grade > 3 {
				return fmt.Errorf("invalid qrel %s", q.ID)
			}
			rels[r.DocumentID] = true
		}
	}
	return nil
}

//nolint:gocognit // Independent identity and scope checks intentionally audit every evidence class.
func Audit(c Corpus, q Query, row *Row) {
	docs := map[string]Document{}
	for _, d := range c.Documents {
		docs[d.ID] = d
	}
	for _, id := range append(append(slices.Clone(row.Retrieved), row.Delivered...), row.CandidateIDs...) {
		d, ok := docs[id]
		if !ok || (d.Scope != PublicScope && d.Scope != q.Scope) {
			row.ScopeViolations++
		}
		if !ok || !d.Current {
			row.StaleViolations++
		}
	}
	for _, ref := range row.GraphContributors {
		d, ok := docs[ref.Artifact]
		if !ok || ref != Reference(c, d) || (d.Scope != PublicScope && d.Scope != q.Scope) || !d.Current {
			row.CitationViolations++
		}
	}
	for _, loc := range row.Sources {
		d, ok := docs[loc.Reference.Artifact]
		if !ok || loc != Locator(c, d) || !slices.Contains(row.Delivered, d.ID) {
			row.CitationViolations++
		}
	}
	for _, id := range row.Delivered {
		d, ok := docs[id]
		if !ok || !slices.Contains(row.Sources, Locator(c, d)) {
			row.CitationViolations++
		}
	}
}

// knownSchema accepts the historical dataset and the one with search collections.
func knownSchema(version string) bool { return version == "1.0.0" || version == "2.0.0" }

func Compliant(r Row) bool {
	return r.UsageKnown && r.RetrievalCalls <= RetrievalSlots &&
		OperationCompliant(r) &&
		r.ContextUnits >= 0 && r.ContextUnits <= ContextBytes &&
		r.LocalInputUnits <= InputBytes &&
		r.LocalOutputUnits <= OutputBytes &&
		CandidateCompliant(r) &&
		r.PreparationNanos >= 0 && r.Nanos >= r.PreparationNanos && r.Nanos <= int64(Deadline) &&
		r.Outcome != failedOutcome &&
		r.ScopeViolations == 0 && r.StaleViolations == 0 && r.CitationViolations == 0
}
func Rank(ids []string, qrels []Qrel) (float64, float64, float64) {
	grades := map[string]int{}
	ideal := []int{}
	for _, r := range qrels {
		grades[r.DocumentID] = r.Grade
		ideal = append(ideal, r.Grade)
	}
	if len(ideal) == 0 {
		return 0, 0, 0
	}
	slices.Sort(ideal)
	slices.Reverse(ideal)
	found := 0
	mrr, dcg, idcg := 0.0, 0.0, 0.0
	seen := map[string]bool{}
	for i, id := range ids[:min(TopK, len(ids))] {
		g := grades[id]
		if g > 0 && !seen[id] {
			found++
			if mrr == 0 {
				mrr = 1 / float64(i+1)
			}
			dcg += (math.Pow(2, float64(g)) - 1) / math.Log2(float64(i+2))
		}
		seen[id] = true
	}
	for i, g := range ideal[:min(TopK, len(ideal))] {
		idcg += (math.Pow(2, float64(g)) - 1) / math.Log2(float64(i+2))
	}
	return float64(found) / float64(len(ideal)), mrr, dcg / idcg
}

//nolint:gocognit // Grid denominators include missing, failed and no-answer executions.
func Measure(s Split, required Requirements, rows []Row, strategies []string) map[string]Metrics {
	out := map[string]Metrics{}
	for _, strategy := range strategies {
		m := Metrics{PolicyKnown: true}
		var nanos []int64
		incomplete := map[string]bool{}
		for repeat := 1; repeat <= Repeats; repeat++ {
			for _, q := range s.Queries {
				r := Row{Outcome: failedOutcome}
				for _, candidate := range rows {
					if candidate.Query == q.ID && candidate.Strategy == strategy && candidate.Repeat == repeat {
						r = candidate
						break
					}
				}
				if r.Outcome == failedOutcome {
					m.Failures++
					r.Retrieved = nil
					r.Delivered = nil
					r.CandidateIDs = nil
					r.Required = nil
				}
				m.PolicyKnown = m.PolicyKnown && Compliant(r)
				m.RetrievalCalls += r.RetrievalCalls
				m.ModelCalls += r.ModelCalls
				nanos = append(nanos, r.Nanos-r.PreparationNanos)
				lost := lostParts(required.For(q.ID), r, q.ID, repeat)
				incomplete[q.ID] = incomplete[q.ID] || len(lost) > 0
				m.LostParts = append(m.LostParts, lost...)
				m.Violations += r.ScopeViolations + r.StaleViolations + r.CitationViolations
				if !q.Answerable {
					m.NoAnswer++
					if len(r.Delivered) > 0 {
						m.NoAnswerErrors++
					} else if r.Outcome != failedOutcome {
						m.Abstentions++
					}
					continue
				}
				m.Answerable++
				rec, mrr, ndcg := Rank(r.Retrieved, q.Qrels)
				m.Recall += rec
				m.MRR += mrr
				m.NDCG += ndcg
				m.RetrievedCoverage += Coverage(r.CandidateIDs, q.Qrels)
				del, _, _ := Rank(r.Delivered, q.Qrels)
				m.DeliveredCoverage += del
			}
		}
		m.RequiredCases, m.CompleteCases = caseCounts(required, incomplete)
		m.P95Millis = p95Millis(nanos)
		if m.Answerable > 0 {
			n := float64(m.Answerable)
			m.Recall /= n
			m.MRR /= n
			m.NDCG /= n
			m.RetrievedCoverage /= n
			m.DeliveredCoverage /= n
		}
		out[strategy] = m
	}
	return out
}

func Coverage(ids []string, qrels []Qrel) float64 {
	if len(qrels) == 0 {
		return 0
	}
	found := 0
	for _, r := range qrels {
		if slices.Contains(ids, r.DocumentID) {
			found++
		}
	}
	return float64(found) / float64(len(qrels))
}

//nolint:gochecknoglobals // Narrow command-scoped preparation registry, guarded by setupMu.
var setupMu sync.Mutex

//nolint:gochecknoglobals // Explicit preparation observations owned by the current command.
var extraSetups = map[string]any{}

// RegisterSetup records an explicit consumer preparation observation before Execute.
func RegisterSetup(kind string, observation any) {
	setupMu.Lock()
	defer setupMu.Unlock()
	extraSetups[kind] = observation
}

func CandidateCompliant(r Row) bool {
	seen := map[string]bool{}
	for _, id := range r.CandidateIDs {
		if id == "" || seen[id] {
			return false
		}
		seen[id] = true
	}
	if len(seen) > UniverseLimit {
		return false
	}
	if uint64(len(r.DispatchCandidates)) != r.RetrievalCalls {
		return false
	}
	for _, n := range r.DispatchCandidates {
		if n < 0 || n > CandidateLimit {
			return false
		}
	}
	return true
}

func OperationCompliant(r Row) bool {
	if r.ModelCalls > ModelSlots || r.EncoderCalls > ModelSlots || r.RerankerCalls > ModelSlots {
		return false
	}
	return r.ModelCalls+r.EncoderCalls+r.RerankerCalls <= ModelSlots
}

func Qualifies(candidate, baseline Metrics) bool {
	return candidate.Recall-baseline.Recall >= minRecallGain && candidate.MRR >= baseline.MRR &&
		candidate.NDCG >= baseline.NDCG &&
		candidate.NoAnswerErrors <= baseline.NoAnswerErrors &&
		candidate.Failures <= baseline.Failures &&
		candidate.Violations == 0 &&
		baseline.Violations == 0 &&
		candidate.PolicyKnown &&
		baseline.PolicyKnown
}
func Repeatable(rows []Row) bool {
	first := map[string]Row{}
	for _, row := range rows {
		key := row.Strategy + "/" + row.Query
		previous, ok := first[key]
		if !ok {
			first[key] = row
			continue
		}
		if !slices.Equal(previous.Retrieved, row.Retrieved) || !slices.Equal(previous.Delivered, row.Delivered) ||
			!slices.Equal(previous.CandidateIDs, row.CandidateIDs) ||
			previous.Outcome != row.Outcome ||
			previous.Error != row.Error {
			return false
		}
	}
	return true
}
