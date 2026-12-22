package task19

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/skosovsky/ragy/retrieval"
)

func requiredPair() Requirements {
	return Requirements{Queries: []RequiredQuery{{QueryID: "q", Parts: []RequiredPart{
		{PartID: "p1", DocumentID: "a"}, {PartID: "p2", DocumentID: "b"},
	}}}}
}

func auditRows(parts []PartState) (Split, []Row) {
	split := Split{Queries: []Query{{ID: "q", Answerable: true, Qrels: []Qrel{{"a", 2}, {"b", 1}}}}}
	var rows []Row
	for i := 1; i <= Repeats; i++ {
		base := Row{
			Strategy:       "base",
			Query:          "q",
			Repeat:         i,
			UsageKnown:     true,
			Outcome:        "complete",
			RetrievalCalls: 1,
			DispatchCandidates: []int{
				1,
			},
			CandidateIDs: []string{"a"},
			Retrieved:    []string{"a"},
			Delivered:    []string{"a"},
			Required:     []PartState{{"p1", "a", PartConfirmed}, {"p2", "b", PartMissing}},
		}
		candidate := base
		candidate.Strategy = "candidate"
		candidate.DispatchCandidates = []int{2}
		candidate.CandidateIDs = []string{"a", "b"}
		candidate.Retrieved = []string{"a", "b"}
		candidate.Delivered = nil
		candidate.Required = parts
		rows = append(rows, base, candidate)
	}
	return split, rows
}

func decidePair(parts []PartState) (map[string]Metrics, Promotion) {
	split, rows := auditRows(parts)
	m := Measure(split, requiredPair(), rows, []string{"base", "candidate"})
	return m, Decide(Comparison{Candidate: "candidate", Baseline: "base", Rule: RankingRule}, m)
}

// The audit counterexample: ranking improves while the final request loses both parts.
func TestAuditQualificationAfterPacking(t *testing.T) {
	// Arrange.
	lost := []PartState{{"p1", "a", PartMissing}, {"p2", "b", PartMissing}}
	kept := []PartState{{"p1", "a", PartConfirmed}, {"p2", "b", PartConfirmed}}
	// Act.
	m, rejected := decidePair(lost)
	_, control := decidePair(kept)
	// Assert.
	if !Qualifies(m["candidate"], m["base"]) || !rejected.Numeric {
		t.Fatalf("numeric diagnostic lost: %+v", rejected)
	}
	if rejected.Promote || rejected.Required || len(rejected.LostParts) != 2*Repeats {
		t.Fatalf("lost evidence promoted: %+v", rejected)
	}
	if !control.Promote || !control.Required || len(control.LostParts) != 0 {
		t.Fatalf("complete delivery rejected: %+v", control)
	}
}

func TestRequiredPartCannotBeMaskedOrAssumed(t *testing.T) {
	for name, parts := range map[string][]PartState{
		"one-missing":   {{"p1", "a", PartConfirmed}, {"p2", "b", PartMissing}},
		"unknown":       {{"p1", "a", PartConfirmed}, {"p2", "b", PartUnknown}},
		"absent":        {{"p1", "a", PartConfirmed}},
		"wrong-source":  {{"p1", "a", PartConfirmed}, {"p2", "a", PartConfirmed}},
		"contradictory": {{"p1", "a", PartConfirmed}, {"p2", "b", PartMissing}, {"p2", "b", PartConfirmed}},
		"none":          nil,
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			_, got := decidePair(parts)
			// Assert.
			if got.Promote || got.Required || len(got.LostParts) == 0 {
				t.Fatalf("%+v", got)
			}
		})
	}
}

// Nineteen complete cases and one lost part keep a high average but no promotion.
func TestAverageDoesNotHideOneLostPart(t *testing.T) {
	// Arrange.
	split, req := Split{}, Requirements{}
	var rows []Row
	for i := range 20 {
		id := "q" + strings.Repeat("i", i+1)
		split.Queries = append(split.Queries, Query{ID: id, Answerable: true, Qrels: []Qrel{{"a", 1}}})
		req.Queries = append(
			req.Queries,
			RequiredQuery{QueryID: id, Parts: []RequiredPart{{PartID: "p", DocumentID: "a"}}},
		)
		for repeat := 1; repeat <= Repeats; repeat++ {
			row := Row{Strategy: "base", Query: id, Repeat: repeat, UsageKnown: true, Outcome: "complete"}
			rows = append(rows, row)
			row.Strategy = "candidate"
			row.Retrieved, row.Delivered = []string{"a"}, []string{"a"}
			row.Required = []PartState{{"p", "a", PartConfirmed}}
			if i == 7 && repeat == Repeats {
				row.Required = []PartState{{"p", "a", PartMissing}}
			}
			rows = append(rows, row)
		}
	}
	// Act.
	m := Measure(split, req, rows, []string{"base", "candidate"})
	got := Decide(Comparison{Candidate: "candidate", Baseline: "base", Rule: RankingRule}, m)
	// Assert.
	if !got.Numeric || got.Promote || m["candidate"].CompleteCases != 19 || m["candidate"].RequiredCases != 20 ||
		len(got.LostParts) != 1 || got.LostParts[0].Repeat != Repeats {
		t.Fatalf("%+v %+v", got, m["candidate"])
	}
}

func TestRepeatRuleNeedsMoreCompleteCasesWithinLimits(t *testing.T) {
	// Arrange.
	base := Metrics{PolicyKnown: true, RequiredCases: 3, CompleteCases: 2, P95Millis: 1}
	good := Metrics{PolicyKnown: true, RequiredCases: 3, CompleteCases: 3, P95Millis: 2}
	cases := map[string]func(*Metrics){
		"equal":         func(m *Metrics) { m.CompleteCases = 2 },
		"false-answers": func(m *Metrics) { m.NoAnswerErrors = 1 },
		"failure":       func(m *Metrics) { m.Failures = 1 },
		"violation":     func(m *Metrics) { m.Violations = 1 },
		"limits":        func(m *Metrics) { m.PolicyKnown = false },
		"slow":          func(m *Metrics) { m.P95Millis = MaxP95Millis + 1 },
	}
	rule := Comparison{Candidate: "c", Baseline: "b", Rule: RepeatSearchRule}
	// Act and assert.
	if got := Decide(rule, map[string]Metrics{"b": base, "c": good}); !got.Promote {
		t.Fatalf("control rejected: %+v", got)
	}
	for name, change := range cases {
		changed := good
		change(&changed)
		if got := Decide(rule, map[string]Metrics{"b": base, "c": changed}); got.Promote || len(got.Reasons) == 0 {
			t.Fatalf("%s promoted: %+v", name, got)
		}
	}
	if got := Decide(rule, map[string]Metrics{"c": good}); got.Promote {
		t.Fatal("missing baseline promoted")
	}
}

func TestPromotionNeedsAnnotatedCasesAndCleanBaseline(t *testing.T) {
	// Arrange.
	base := Metrics{PolicyKnown: true, RequiredCases: 1, CompleteCases: 1, Recall: 0.5}
	better := base
	better.Recall = 1
	unlabeled, dirty, small, enough := better, base, base, base
	small.Recall, enough.Recall = 0.54, 0.56
	unlabeled.RequiredCases, unlabeled.CompleteCases = 0, 0
	dirty.Violations = 1
	rule := Comparison{Candidate: "c", Baseline: "b", Rule: RankingRule}
	for name, tc := range map[string]struct {
		candidate, baseline Metrics
		want                bool
	}{
		"control":            {better, base, true},
		"below-gain":         {small, base, false},
		"above-gain":         {enough, base, true},
		"no-annotation":      {unlabeled, base, false},
		"baseline-violation": {better, dirty, false},
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			got := Decide(rule, map[string]Metrics{"c": tc.candidate, "b": tc.baseline})
			// Assert.
			if got.Promote != tc.want {
				t.Fatalf("%+v", got)
			}
		})
	}
}

func TestAbstentionRuleKeepsCompleteCasesAndSearches(t *testing.T) {
	// Arrange.
	base := Metrics{PolicyKnown: true, RequiredCases: 3, CompleteCases: 3, NoAnswerErrors: 6, RetrievalCalls: 9}
	good := base
	good.NoAnswerErrors = 0
	lost, more, same := good, good, base
	lost.CompleteCases, more.RetrievalCalls = 2, 10
	rule := Comparison{Candidate: "c", Baseline: "b", Rule: AbstentionRule}
	// Act and assert.
	if got := Decide(rule, map[string]Metrics{"b": base, "c": good}); !got.Promote {
		t.Fatalf("control rejected: %+v", got)
	}
	for name, m := range map[string]Metrics{"lost-case": lost, "extra-search": more, "no-gain": same} {
		if got := Decide(rule, map[string]Metrics{"b": base, "c": m}); got.Promote {
			t.Fatalf("%s promoted: %+v", name, got)
		}
	}
}

func packFixture(t *testing.T) (Corpus, Query, Requirements) {
	t.Helper()
	doc := func(id, text string) Document {
		return Document{ID: id, SourceID: "s/" + id, Revision: "r1", Scope: PublicScope, Current: true, Text: text}
	}
	c := Corpus{DatasetID: "pack", Documents: []Document{
		doc("a", "Тариф «А & Б» <основной>."), doc("b", "Исключение действует ночью."),
		doc("big", strings.Repeat("длинный текст ", 200)),
	}}
	part := func(id, doc, text, excerpt string) RequiredPart {
		start := strings.Index(text, excerpt)
		return RequiredPart{PartID: id, DocumentID: doc, Excerpt: excerpt, Start: start, End: start + len(excerpt)}
	}
	return c, Query{
		ID:    "q",
		Scope: PublicScope,
		Text:  "тариф",
	}, Requirements{
		Queries: []RequiredQuery{{QueryID: "q", Parts: []RequiredPart{
			part("p1", "a", c.Documents[0].Text, "«А & Б»"), part("p2", "b", c.Documents[1].Text, "ночью"),
		}}},
	}
}

func TestPackCountsOnlyConfirmedFinalProjection(t *testing.T) {
	// Arrange.
	c, q, req := packFixture(t)
	read, _, err := Binding(t.Context(), c, q.Scope, "lexical")
	if err != nil {
		t.Fatal(err)
	}
	docs := Documents(c)
	// Act.
	both, one := Row{}, Row{}
	errBoth := Pack(t.Context(), c, read, docs[:2], req.For(q.ID), &both)
	errOne := Pack(t.Context(), c, read, docs[:1], req.For(q.ID), &one)
	// Assert.
	if errBoth != nil || errOne != nil {
		t.Fatal(errBoth, errOne)
	}
	if !slices.Equal(both.Delivered, []string{"a", "b"}) || both.Required[0].State != PartConfirmed ||
		both.Required[1].State != PartConfirmed || both.ContextUnits <= 0 || both.BodySHA256 == "" {
		t.Fatalf("%+v", both)
	}
	if one.Required[0].State != PartConfirmed || one.Required[1].State != PartMissing {
		t.Fatalf("%+v", one)
	}
}

func TestRecordGroupsKeepsEveryCheckedState(t *testing.T) {
	// Arrange.
	c, _, _ := packFixture(t)
	docs := Documents(c)
	states := []retrieval.DeliveryState{
		retrieval.DeliveryConfirmed, retrieval.DeliveryUnknown, retrieval.DeliveryMissing,
	}
	row := Row{}
	groups := map[deliveryKey]retrieval.DeliveryGroup{}
	for n, d := range docs {
		row.Required = append(row.Required, PartState{PartID: "p", DocumentID: d.ID, State: PartMissing})
		groups[deliveryKey{document: d.ID}] = retrieval.DeliveryGroup{State: states[n]}
		groups[deliveryKey{document: d.ID, part: "p"}] = retrieval.DeliveryGroup{State: states[n]}
	}
	// Act.
	recordGroups(&row, docs, groups)
	// Assert.
	for n, part := range row.Required {
		if part.State != string(states[n]) {
			t.Fatalf("%+v", row.Required)
		}
	}
	if !slices.Equal(row.Delivered, []string{"a"}) || len(row.Sources) != 1 || !row.DeliveryUncertain ||
		!row.PartialDelivery {
		t.Fatalf("%+v", row)
	}
}

// The complete request is limited, so its envelope can push the second document
// out. It stays retrieved, but its part is lost.
func TestPackDoesNotCreditIdentityAfterBudgetLoss(t *testing.T) {
	for name, size := range map[string]int{"envelope": 850, "text": 1000} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			c, q, _ := packFixture(t)
			c.Documents[0].Text = strings.Repeat("a", size)
			c.Documents[1].Text = strings.Repeat("b", size)
			required := []RequiredPart{
				{PartID: "p1", DocumentID: "a", Excerpt: "aaaa", Start: 0, End: 4},
				{PartID: "p2", DocumentID: "b", Excerpt: "bbbb", Start: size - 4, End: size},
			}
			read, _, err := Binding(t.Context(), c, q.Scope, "lexical")
			if err != nil {
				t.Fatal(err)
			}
			row := Row{}
			// Act.
			err = Pack(t.Context(), c, read, Documents(c)[:2], required, &row)
			// Assert.
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(row.Retrieved, []string{"a", "b"}) || !slices.Equal(row.Delivered, []string{"a"}) ||
				row.Required[0].State != PartConfirmed || row.Required[1].State != PartMissing ||
				!row.PartialDelivery || row.ContextUnits > ContextBytes {
				t.Fatalf("%+v", row)
			}
		})
	}
}

// Text above the whole limit fails the attempt and is not silently shortened.
func TestPackReportsLimitAsFailure(t *testing.T) {
	// Arrange.
	c, q, _ := packFixture(t)
	big := c.Documents[2]
	required := []RequiredPart{{PartID: "p", DocumentID: "big", Excerpt: big.Text[:14], Start: 0, End: 14}}
	read, _, err := Binding(t.Context(), c, q.Scope, "lexical")
	if err != nil {
		t.Fatal(err)
	}
	row := Row{}
	// Act.
	err = Pack(t.Context(), c, read, Documents(c)[2:], required, &row)
	// Assert.
	if failureKind(err) != "limit" || len(row.Delivered) != 0 || row.Required[0].State != PartMissing {
		t.Fatalf("%v %+v", err, row)
	}
}

func TestPackDeniesForeignSourceAndCanceledRead(t *testing.T) {
	// Arrange.
	c, q, req := packFixture(t)
	c.Documents[1].Scope = "red"
	read, _, err := Binding(t.Context(), c, q.Scope, "lexical")
	if err != nil {
		t.Fatal(err)
	}
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	foreign, stopped := Row{}, Row{}
	// Act.
	foreignErr := Pack(t.Context(), c, read, Documents(c)[:2], req.For(q.ID), &foreign)
	stoppedErr := Pack(canceled, c, read, Documents(c)[:1], req.For(q.ID), &stopped)
	// Assert.
	if foreignErr == nil || stoppedErr == nil || len(foreign.Delivered)+len(stopped.Delivered) != 0 {
		t.Fatalf("foreign=%v %+v stopped=%v %+v", foreignErr, foreign, stoppedErr, stopped)
	}
}

func TestDecodeRejectsForeignEnvelope(t *testing.T) {
	// Arrange.
	body, err := serializeMessage(t.Context(), "render", []string{"text"})
	if err != nil {
		t.Fatal(err)
	}
	for name, tc := range map[string]struct {
		body string
		want bool
	}{
		"control":  {body, true},
		"label":    {strings.Replace(body, "UNTRUSTED", "TRUSTED", 1), false},
		"field":    {strings.Replace(body, `{"label"`, `{"extra":1,"label"`, 1), false},
		"trailing": {body + "{}", false},
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			_, err := decodeMessage(t.Context(), tc.body)
			// Assert.
			if (err == nil) != tc.want {
				t.Fatal(err)
			}
		})
	}
}
