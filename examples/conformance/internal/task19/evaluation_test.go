package task19

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"reflect"
	"slices"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

func TestGradedMetricsIndependentExample(t *testing.T) {
	// Arrange: gold grades 3,2,1; a zero-gain item precedes the best source.
	qrels := []Qrel{{"best", 3}, {"mid", 2}, {"low", 1}}
	ids := []string{"irrelevant", "best", "low"}
	// Act.
	recall, mrr, ndcg := Rank(ids, qrels)
	// Assert: hand-calculated DCG 7/log2(3)+1/log2(4), ideal 7+3/log2(3)+1/log2(4).
	want := (7/math.Log2(3) + 0.5) / (7 + 3/math.Log2(3) + 0.5)
	if recall != 2.0/3 || mrr != 0.5 || math.Abs(ndcg-want) > 1e-12 {
		t.Fatalf("%g %g %g", recall, mrr, ndcg)
	}
}
func TestFailuresAndMissingRowsStayInDenominator(t *testing.T) {
	// Arrange.
	split := Split{
		Queries: []Query{
			{ID: "answer", Answerable: true, Qrels: []Qrel{{"gold", 3}}},
			{ID: "absent", Answerable: false},
		},
	}
	rows := []Row{
		{
			Query:      "answer",
			Strategy:   "baseline",
			Repeat:     1,
			Outcome:    "complete",
			Retrieved:  []string{"gold"},
			Delivered:  []string{"gold"},
			UsageKnown: true,
		},
	}
	// Act.
	m := Measure(split, Requirements{}, rows, []string{"baseline"})["baseline"]
	// Assert.
	if m.Answerable != 3 || m.NoAnswer != 3 || m.Failures != 5 || m.Recall != 1.0/3 || m.PolicyKnown {
		t.Fatalf("%+v", m)
	}
}
func TestWrongScopeStaleAndCorruptedCitationFailClosedMetrics(t *testing.T) {
	// Arrange.
	c := Corpus{
		DatasetID: "d",
		Documents: []Document{
			{ID: "private", SourceID: "s", Revision: "r", Scope: "red", Current: true},
			{ID: "stale", SourceID: "s", Revision: "old", Scope: "public", Current: false},
		},
	}
	q := Query{Scope: "public"}
	row := Row{
		Outcome:    "complete",
		UsageKnown: true,
		Retrieved:  []string{"private", "stale"},
		Delivered:  []string{"private"},
		Sources:    []source.Locator{{Reference: source.Reference{Artifact: "private", Source: "fabricated"}}},
	}
	// Act.
	Audit(c, q, &row)
	// Assert.
	if row.ScopeViolations == 0 || row.StaleViolations == 0 || row.CitationViolations == 0 || Compliant(row) {
		t.Fatalf("%+v", row)
	}
}
func TestUnknownAccountingAndOverBudgetCannotQualify(t *testing.T) {
	// Arrange.
	row := Row{Outcome: "complete", UsageKnown: false}
	knownOver := Row{Outcome: "complete", UsageKnown: true, ContextUnits: ContextBytes + 1}
	// Act and Assert.
	if Compliant(row) || Compliant(knownOver) {
		t.Fatal("unknown or overflow qualified")
	}
}

func TestFailedNoAnswerIsNotSuccessfulAbstention(t *testing.T) {
	// Arrange.
	split := Split{Queries: []Query{{ID: "unknown", Answerable: false}}}
	rows := []Row{
		{Query: "unknown", Strategy: "baseline", Repeat: 1, Outcome: "failed"},
		{Query: "unknown", Strategy: "baseline", Repeat: 2, Outcome: "complete", UsageKnown: true},
	}
	// Act.
	got := Measure(split, Requirements{}, rows, []string{"baseline"})["baseline"]
	// Assert: two failures remain in denominator, exactly one observed abstention.
	if got.NoAnswer != 3 || got.Failures != 2 || got.Abstentions != 1 {
		t.Fatalf("%+v", got)
	}
}
func TestUnsupportedDatasetVersionRejected(t *testing.T) {
	// Arrange.
	c := Corpus{SchemaVersion: "2.0.0", DatasetID: "example"}
	s := Split{SchemaVersion: "1.0.0", DatasetID: "example"}
	// Act.
	err := Validate(c, s)
	// Assert.
	if err == nil {
		t.Fatal("unsupported version accepted")
	}
}
func TestCandidateLimitsAndMissingDispatchAccounting(t *testing.T) {
	// Arrange.
	rows := []Row{
		{UsageKnown: true, Outcome: "complete", RetrievalCalls: 1},
		{UsageKnown: true, Outcome: "complete", RetrievalCalls: 1, DispatchCandidates: []int{CandidateLimit + 1}},
	}
	// Act and Assert.
	for _, row := range rows {
		if Compliant(row) {
			t.Fatal("unaccounted or oversized dispatch accepted")
		}
	}
}

func TestFreezeRejectsEmptyManifestAndOperationCounterOverflow(t *testing.T) {
	// Arrange.
	empty := []byte(`{}`)
	row := Row{UsageKnown: true, Outcome: "complete", ModelCalls: ^uint64(0), EncoderCalls: 1}
	// Act.
	err := VerifyFreeze(empty, Inputs{raw: [3][]byte{[]byte("corpus"), []byte("split"), []byte("required")}})
	// Assert.
	if err == nil || Compliant(row) {
		t.Fatal("empty freeze or wrapped counter accepted")
	}
}

func TestMalformedSignedAccountingAndDuplicateCandidatesRejected(t *testing.T) {
	// Arrange.
	rows := []Row{
		{UsageKnown: true, Outcome: "complete", ContextUnits: -1},
		{UsageKnown: true, Outcome: "complete", Nanos: -1},
		{UsageKnown: true, Outcome: "complete", PreparationNanos: -1},
		{UsageKnown: true, Outcome: "complete", Nanos: 1, PreparationNanos: 2},
		{UsageKnown: true, Outcome: "complete", ScopeViolations: -1, CitationViolations: 1},
		{UsageKnown: true, Outcome: "complete", CandidateIDs: []string{"same", "same"}},
		{UsageKnown: true, Outcome: "complete", CandidateIDs: []string{""}},
	}
	// Act and Assert.
	for _, row := range rows {
		if Compliant(row) {
			t.Fatal("malformed accounting accepted")
		}
	}
}

func countingRun(calls *int) Run {
	return func(context.Context, Corpus, Query, string, int) (Row, error) {
		*calls++
		return Row{}, nil
	}
}

// Failed and denied attempts stay in the report with their kind and no evidence.
func TestExecuteRetainsFailedAttempts(t *testing.T) {
	// Arrange.
	t.Setenv("RAGY_TASK19_FREEZE", "")
	base, output := datasets+"task19/", t.TempDir()+"/report.json"
	kinds := map[string]error{
		"canceled": context.Canceled, "deadline": context.DeadlineExceeded, "error": ragy.ErrUnavailable,
		"protection": &access.ProtectionError{Cause: errors.New("revoked")},
	}
	run := func(_ context.Context, _ Corpus, q Query, strategy string, _ int) (Row, error) {
		sufficient := true
		row := Row{
			UsageKnown:         true,
			Sufficiency:        &sufficient,
			CandidateIDs:       []string{"d06"},
			Retrieved:          []string{"d06"},
			Delivered:          []string{"d06"},
			RetrievalCalls:     1,
			DispatchCandidates: []int{1},
		}
		for _, p := range q.Required {
			row.Required = append(row.Required, PartState{p.PartID, p.DocumentID, PartConfirmed})
		}
		return row, kinds[strategy]
	}
	// Act.
	err := Execute(Options{
		CorpusPath:   base + "corpus.json",
		SplitPath:    base + "dev.json",
		RequiredPath: base + "required-dev.json",
		Output:       output,
		Strategies:   []string{"canceled", "deadline", "error", "protection"},
		Run:          run,
		Comparisons:  []Comparison{{Candidate: "error", Baseline: "canceled", Rule: RankingRule}},
	})
	// Assert.
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(output)
	if err != nil {
		t.Fatal(err)
	}
	var report Report
	if err = json.Unmarshal(data, &report); err != nil {
		t.Fatal(err)
	}
	if len(report.Rows) != 4*18*Repeats || report.Promotions[0].Promote || report.RequiredDigest == "" {
		t.Fatalf("rows=%d promotions=%+v", len(report.Rows), report.Promotions)
	}
	for _, row := range report.Rows {
		if row.Outcome != failedOutcome || row.FailureKind != row.Strategy ||
			len(row.Delivered)+len(row.Required)+len(row.CandidateIDs) != 0 ||
			row.SearchState != "" || row.Sufficiency != nil ||
			row.RetrievalCalls != 1 {
			t.Fatalf("%+v", row)
		}
	}
	if m := report.Metrics["error"]; m.CompleteCases != 0 || m.RequiredCases != 15 || m.Failures != 54 ||
		m.Abstentions != 0 {
		t.Fatalf("%+v", m)
	}
}

func TestSearchStateDescribesOnlyAssessedAttempts(t *testing.T) {
	// Arrange.
	yes, no := true, false
	for name, tc := range map[string]struct {
		row  Row
		want string
	}{
		"not-assessed": {Row{CandidateIDs: []string{"d06"}}, ""},
		"empty":        {Row{Sufficiency: &no}, StateEmpty},
		"insufficient": {Row{Sufficiency: &no, CandidateIDs: []string{"d06"}}, StateInsufficient},
		"sufficient":   {Row{Sufficiency: &yes, CandidateIDs: []string{"d06"}}, StateSufficient},
	} {
		t.Run(name, func(t *testing.T) {
			run := func(context.Context, Corpus, Query, string, int) (Row, error) { return tc.row, nil }
			// Act.
			got := executeRow(Corpus{}, Query{}, "s", 1, run)
			// Assert.
			if got.SearchState != tc.want {
				t.Fatalf("got %q", got.SearchState)
			}
		})
	}
}

func TestP95ExcludesIndexPreparation(t *testing.T) {
	// Arrange.
	const total, preparation, search = 90_000_000, 70_000_000, 20
	split := Split{Queries: []Query{{ID: "q"}}}
	rows := []Row{}
	for repeat := 1; repeat <= Repeats; repeat++ {
		rows = append(rows, Row{Strategy: "s", Query: "q", Repeat: repeat, Nanos: total, PreparationNanos: preparation})
	}
	// Act.
	got := Measure(split, Requirements{}, rows, []string{"s"})["s"]
	// Assert.
	if got.P95Millis != search {
		t.Fatalf("p95=%v", got.P95Millis)
	}
}

// Every field is filled, so a new evidence field fails this test until classified.
func TestFailedRowKeepsOnlyAccounting(t *testing.T) {
	// Arrange.
	kept := []string{
		"Outcome", "Error", "FailureKind", "Branches", "DispatchCandidates", "RetrievalCalls", "ModelCalls",
		"EncoderCalls", "RerankerCalls", "LocalInputUnits", "LocalOutputUnits", "UsageKnown", "BillingState",
		"PreparationNanos",
	}
	full := Row{}
	fields := reflect.ValueOf(&full).Elem()
	for _, field := range fields.Fields() {
		switch kind := field.Kind(); {
		case kind == reflect.String:
			field.SetString("x")
		case kind == reflect.Bool:
			field.SetBool(true)
		case field.CanInt():
			field.SetInt(1)
		case field.CanUint():
			field.SetUint(1)
		case kind == reflect.Slice:
			field.Set(reflect.MakeSlice(field.Type(), 1, 1))
		case kind == reflect.Pointer:
			field.Set(reflect.New(field.Type().Elem()))
		default:
			t.Fatalf("unsupported kind %s", kind)
		}
	}
	// Act.
	got := reflect.ValueOf(failedRow(full, ragy.ErrUnavailable))
	// Assert.
	for info, field := range got.Fields() {
		if slices.Contains(kept, info.Name) == field.IsZero() {
			t.Errorf("%s: %v", info.Name, field)
		}
	}
}

func TestFailureKindSeparatesPartialRead(t *testing.T) {
	// Arrange.
	partial := &retrieval.PartialFailureError[Meta]{Errors: []error{ragy.ErrUnavailable}}
	// Act and Assert.
	if got := failureKind(partial); got != "partial" {
		t.Fatalf("got %q", got)
	}
}

func TestPartLostInAnyRepeatMakesCaseIncomplete(t *testing.T) {
	for lost := 1; lost <= Repeats; lost++ {
		// Arrange.
		split := Split{Queries: []Query{{ID: "q"}}}
		required := Requirements{
			Queries: []RequiredQuery{{QueryID: "q", Parts: []RequiredPart{{PartID: "p", DocumentID: "d"}}}},
		}
		rows := []Row{}
		for repeat := 1; repeat <= Repeats; repeat++ {
			state := PartConfirmed
			if repeat == lost {
				state = PartMissing
			}
			rows = append(
				rows,
				Row{Strategy: "s", Query: "q", Repeat: repeat, Required: []PartState{{"p", "d", state}}},
			)
		}
		// Act.
		got := Measure(split, required, rows, []string{"s"})["s"]
		// Assert.
		if got.RequiredCases != 1 || got.CompleteCases != 0 || len(got.LostParts) != 1 {
			t.Fatalf("lost in repeat %d: %+v", lost, got)
		}
	}
}
