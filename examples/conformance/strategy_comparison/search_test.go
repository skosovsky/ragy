package main

import (
	"context"
	"errors"
	"slices"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/examples/conformance/internal/task19"
	"github.com/skosovsky/ragy/retrieval"
)

func outcomeIDs(o outcome) []string { return documentIDs(resultSet(o.docs...)) }

// Empty, insufficient and sufficient reads take different paths and stay distinct.
func TestSecondSearchFollowsReadState(t *testing.T) {
	for name, tc := range map[string]struct {
		catalog, knowledge []retrieval.Document[task19.Meta]
		calls              [2]int
		state, stopped     string
		ids                []string
	}{
		"catalog-wins": {
			catalog: []retrieval.Document[task19.Meta]{goodDocument("c")}, knowledge: []retrieval.Document[task19.Meta]{goodDocument("k")},
			calls: [2]int{1, 0}, state: task19.StateSufficient, ids: []string{"c"},
		},
		"empty-uses-existing-fallback": {
			knowledge: []retrieval.Document[task19.Meta]{goodDocument("k")},
			calls:     [2]int{1, 1}, state: task19.StateSufficient, ids: []string{"k"},
		},
		"weak-fallback-is-the-only-transition": {
			knowledge: []retrieval.Document[task19.Meta]{weakDocument("k")},
			calls:     [2]int{1, 1}, state: task19.StateInsufficient, stopped: "transition-used", ids: []string{"k"},
		},
		"weak-catalog-reads-once-more": {
			catalog: []retrieval.Document[task19.Meta]{weakDocument("c")}, knowledge: []retrieval.Document[task19.Meta]{goodDocument("k")},
			calls: [2]int{1, 1}, state: task19.StateSufficient, ids: []string{"c", "k"},
		},
		"weak-stays-weak": {
			catalog: []retrieval.Document[task19.Meta]{weakDocument("c")}, knowledge: []retrieval.Document[task19.Meta]{weakDocument("k")},
			calls: [2]int{1, 1}, state: task19.StateInsufficient, ids: []string{"c", "k"},
		},
		"weak-with-empty-second": {
			catalog: []retrieval.Document[task19.Meta]{weakDocument("c")},
			calls:   [2]int{1, 1}, state: task19.StateInsufficient, ids: []string{"c"},
		},
		"both-empty": {calls: [2]int{1, 1}, state: task19.StateEmpty, ids: []string{}},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			catalog, knowledge := &stub{docs: tc.catalog}, &stub{docs: tc.knowledge}
			// Act.
			got, err := newSearch(t, catalog, knowledge).search(t.Context(), newRequest(intent{}))
			// Assert.
			if err != nil {
				t.Fatal(err)
			}
			if [2]int{catalog.calls, knowledge.calls} != tc.calls || got.state != tc.state ||
				got.stopped != tc.stopped ||
				!slices.Equal(outcomeIDs(got), tc.ids) {
				t.Fatalf("calls=%d/%d %+v ids=%v", catalog.calls, knowledge.calls, got, outcomeIDs(got))
			}
		})
	}
}

func TestSecondSearchKeepsRequestUnchanged(t *testing.T) {
	// Arrange.
	catalog := &stub{docs: []retrieval.Document[task19.Meta]{weakDocument("c")}}
	knowledge := &stub{docs: []retrieval.Document[task19.Meta]{goodDocument("k")}}
	// Act.
	_, err := newSearch(t, catalog, knowledge).search(t.Context(), newRequest(intent{}))
	// Assert.
	if err != nil {
		t.Fatal(err)
	}
	if knowledge.last.Text != catalog.last.Text || knowledge.last.Options.TopK != catalog.last.Options.TopK ||
		knowledge.last.Read.Snapshot() != catalog.last.Read.Snapshot() {
		t.Fatalf("first=%+v second=%+v", catalog.last, knowledge.last)
	}
}

// partialNode is a catalog that reads only a part of its publication.
type partialNode struct{ next *stub }

func (n partialNode) AdmitRead(context.Context, request) (retrieval.ReadCoverage, error) {
	return retrieval.PartialReadCoverage("catalog-shard")
}

func (n partialNode) Execute(
	ctx context.Context,
	q request,
	exec retrieval.NoExecutionMeta,
) (retrieval.RetrievalResult[task19.Meta, retrieval.NoExecutionMeta], error) {
	set, err := n.next.Retrieve(ctx, q)
	coverage, coverageErr := retrieval.PartialReadCoverage("catalog-shard")
	return retrieval.RetrievalResult[task19.Meta, retrieval.NoExecutionMeta]{
		ResultSet: set, Coverage: coverage, Executed: exec,
	}, errors.Join(err, coverageErr)
}

func TestIncompleteOrDeniedReadNeverStartsSecondSearch(t *testing.T) {
	weak := []retrieval.Document[task19.Meta]{weakDocument("c")}
	denied := access.Protect(errors.New("revoked"))
	for name, tc := range map[string]struct {
		err  error
		stop bool
		want error
	}{
		"failure":  {err: ragy.ErrUnavailable, want: ragy.ErrUnavailable},
		"denied":   {err: denied, want: denied},
		"canceled": {stop: true, want: context.Canceled},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			catalog, knowledge := &stub{
				docs: weak,
				err:  tc.err,
			}, &stub{
				docs: []retrieval.Document[task19.Meta]{goodDocument("k")},
			}
			if tc.stop {
				catalog.after = cancel
			}
			// Act.
			got, err := newSearch(t, catalog, knowledge).search(ctx, newRequest(intent{}))
			// Assert.
			if !errors.Is(err, tc.want) || knowledge.calls != 0 || got.state != "" {
				t.Fatalf("err=%v second=%d %+v", err, knowledge.calls, got)
			}
			if name != "failure" && len(got.docs) != 0 {
				t.Fatalf("suppressed documents returned: %v", outcomeIDs(got))
			}
		})
	}
	t.Run("partial", func(t *testing.T) {
		// Arrange.
		catalog, knowledge := &stub{docs: weak}, &stub{}
		primary, err := retrieval.NewExecutionPipelineBuilder[intent, task19.Meta, retrieval.NoExecutionMeta]().
			WithRoot(partialNode{next: catalog}).Build()
		if err != nil {
			t.Fatal(err)
		}
		search, err := newWeakSearch(primary, knowledgeBranch, knowledge, predicate{Shared: 2})
		if err != nil {
			t.Fatal(err)
		}
		// Act.
		got, err := search.search(t.Context(), newRequest(intent{}))
		// Assert.
		if err != nil || knowledge.calls != 0 || got.state != task19.StateInsufficient ||
			got.stopped != "partial-read" ||
			!slices.Equal(outcomeIDs(got), []string{"c"}) {
			t.Fatalf("err=%v second=%d %+v", err, knowledge.calls, got)
		}
	})
}

func TestSecondBranchFailureIsNotEmptySuccess(t *testing.T) {
	// Arrange.
	weak := []retrieval.Document[task19.Meta]{weakDocument("c")}
	failed, denied := &stub{err: ragy.ErrUnavailable}, &stub{err: access.Protect(errors.New("revoked"))}
	// Act.
	kept, failure := newSearch(t, &stub{docs: weak}, failed).search(t.Context(), newRequest(intent{}))
	hidden, denial := newSearch(t, &stub{docs: weak}, denied).search(t.Context(), newRequest(intent{}))
	// Assert.
	if !errors.Is(failure, ragy.ErrUnavailable) || !slices.Equal(outcomeIDs(kept), []string{"c"}) ||
		kept.state != task19.StateInsufficient || failed.calls != 1 {
		t.Fatalf("%v %+v", failure, kept)
	}
	if !access.IsProtectionFailure(denial) || len(hidden.docs) != 0 {
		t.Fatalf("%v %+v", denial, hidden)
	}
}

func TestSecondSearchAcceptsOnlyLocalBranches(t *testing.T) {
	// Arrange.
	route, err := newCatalogRoute(&stub{}, &stub{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{webBranch, "", "other"} {
		// Act.
		_, err := newWeakSearch(route, name, &stub{}, predicate{Shared: 2})
		// Assert.
		if !errors.Is(err, errSecondBranch) {
			t.Fatalf("%q: %v", name, err)
		}
	}
}

func TestAutoRouteCatalogWins(t *testing.T) {
	// Arrange. The catalog document is weak on purpose: the default never assesses it.
	catalog := &stub{docs: []retrieval.Document[task19.Meta]{weakDocument("c")}}
	knowledge, web := &stub{docs: []retrieval.Document[task19.Meta]{goodDocument("k")}}, &stub{}
	route, err := newCatalogRoute(catalog, knowledge, web)
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	got, err := route.Execute(t.Context(), newRequest(intent{AllowWeb: true}))
	// Assert.
	if err != nil || !slices.Equal(documentIDs(got.ResultSet), []string{"c"}) || catalog.calls != 1 ||
		knowledge.calls+web.calls != 0 {
		t.Fatalf("%v %v calls=%d/%d/%d", err, documentIDs(got.ResultSet), catalog.calls, knowledge.calls, web.calls)
	}
}

// ConditionalFallback is an edge of the knowledge route, so the host selects it here.
func TestProtectedProfilesNeverReachWeb(t *testing.T) {
	for name, tc := range map[string]struct {
		host intent
		web  int
	}{
		"allowed":          {host: intent{AllowWeb: true}, web: 1},
		"not-allowed":      {host: intent{}},
		"clinic-workspace": {host: intent{AllowWeb: true, ClinicWorkspace: true}},
		"patient-data":     {host: intent{AllowWeb: true, PatientData: true}},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			web := &stub{docs: []retrieval.Document[task19.Meta]{goodDocument("w")}}
			route, err := newCatalogRoute(&stub{}, &stub{}, web)
			if err != nil {
				t.Fatal(err)
			}
			// Act.
			got, err := route.Execute(t.Context(), newRequest(tc.host))
			// Assert.
			if err != nil || web.calls != tc.web || got.ResultSet.Len() != tc.web {
				t.Fatalf("err=%v web=%d trace=%+v", err, web.calls, got.BranchTrace)
			}
		})
	}
}

func TestPredicateUsesDistinctMeaningfulTerms(t *testing.T) {
	docs := []retrieval.Document[task19.Meta]{document("a", "Массаж спины"), document("b", "Цена массажа")}
	for name, tc := range map[string]struct {
		rule predicate
		text string
		want bool
	}{
		"two-exact":          {predicate{Shared: 2}, "массаж для спины", true},
		"repeated-term":      {predicate{Shared: 2}, "массаж массаж", false},
		"stop-words":         {predicate{Shared: 1}, "сколько и что", false},
		"across-documents":   {predicate{Shared: 2}, "цена спины", false},
		"inflected-exact":    {predicate{Shared: 2}, "цену массажа", false},
		"inflected-prefix":   {predicate{Shared: 2, Prefix: 3}, "цену массажем", true},
		"short-prefix-terms": {predicate{Shared: 1, Prefix: 6}, "цене", false},
	} {
		t.Run(name, func(t *testing.T) {
			// Act and assert.
			if got := tc.rule.sufficient(tc.text, docs); got != tc.want {
				t.Fatalf("got %v", got)
			}
		})
	}
	if (predicate{Shared: 1}).sufficient("массаж", nil) {
		t.Fatal("empty read cannot be sufficient")
	}
}

func TestAssessmentIgnoresDocumentsThatCannotBeSent(t *testing.T) {
	// Arrange.
	rule := predicate{Shared: 2}
	list := []retrieval.Document[task19.Meta]{
		weakDocument("1"),
		weakDocument("2"),
		weakDocument("3"),
		goodDocument("4"),
	}
	// Act.
	beyond, within := rule.assess(question, list), rule.assess(question, list[1:])
	// Assert.
	if beyond != task19.StateInsufficient || within != task19.StateSufficient {
		t.Fatalf("beyond=%s within=%s", beyond, within)
	}
}

// revocable denies access after the given number of checks. Zero never denies.
func revocable(t *testing.T, allowed int, checks *int) access.Binding {
	t.Helper()
	schema, mandatory := publicScope()
	now := time.Now()
	read, err := access.Scoped(access.ScopedConfig{
		Snapshot:    access.Snapshot{Identity: "host", PolicyEpoch: 1, IssuedAt: now, ExpiresAt: now.Add(time.Hour)},
		Schema:      schema,
		Mandatory:   mandatory,
		Publication: access.CurrentPublication(),
		Now:         time.Now,
		Authority: access.AuthorityFunc(func(context.Context, access.Snapshot) error {
			*checks++
			if allowed > 0 && *checks > allowed {
				return errors.New("revoked")
			}
			return nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	return read
}

func TestRevocationAtAnyCheckReturnsNoDocuments(t *testing.T) {
	// Arrange.
	run := func(allowed int) (outcome, int, error) {
		checks := 0
		q := newRequest(intent{})
		q.Read = revocable(t, allowed, &checks)
		checks = 0
		catalog := &stub{docs: []retrieval.Document[task19.Meta]{weakDocument("c")}}
		knowledge := &stub{docs: []retrieval.Document[task19.Meta]{goodDocument("k")}}
		got, err := newSearch(t, catalog, knowledge).search(t.Context(), q)
		return got, checks, err
	}
	control, total, err := run(0)
	if err != nil || len(control.docs) != 2 {
		t.Fatalf("control: %v %+v", err, control)
	}
	for allowed := 1; allowed < total; allowed++ {
		// Act.
		got, _, err := run(allowed)
		// Assert.
		if !access.IsProtectionFailure(err) || len(got.docs) != 0 || got.state != "" {
			t.Fatalf("after %d of %d checks: %v %+v", allowed, total, err, got)
		}
	}
}

func TestPartialSecondReadIsNotMerged(t *testing.T) {
	// Arrange.
	primary, err := newCatalogRoute(&stub{docs: []retrieval.Document[task19.Meta]{weakDocument("c")}}, &stub{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	second, err := retrieval.NewExecutionPipelineBuilder[intent, task19.Meta, retrieval.NoExecutionMeta]().
		WithRoot(partialNode{next: &stub{docs: []retrieval.Document[task19.Meta]{goodDocument("k")}}}).Build()
	if err != nil {
		t.Fatal(err)
	}
	search := &weakSearch{primary: primary, second: second, rule: predicate{Shared: 2}}
	// Act.
	got, err := search.search(t.Context(), newRequest(intent{}))
	// Assert.
	if err != nil || got.stopped != "partial-read" || got.state != task19.StateInsufficient ||
		!slices.Equal(outcomeIDs(got), []string{"c"}) {
		t.Fatalf("%v %+v", err, got)
	}
}
