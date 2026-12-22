package main

import (
	"context"
	"errors"
	"slices"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/examples/conformance/internal/task19"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
)

const (
	catalogBranch   = "catalog"
	knowledgeBranch = "knowledge"
	webBranch       = "web"
)

// intent carries host policy facts. The library does not infer them.
type intent struct {
	AllowWeb        bool
	ClinicWorkspace bool
	PatientData     bool
}

func (i intent) webAllowed() bool { return i.AllowWeb && !i.ClinicWorkspace && !i.PatientData }

type (
	request  = retrieval.Query[intent]
	pipeline = retrieval.ExecutionPipeline[intent, task19.Meta, retrieval.NoExecutionMeta]
	backend  = retrieval.Backend[intent, task19.Meta]
)

// observed counts physical dispatches of one named branch.
type observed struct {
	name     string
	next     localIndex
	calls    *[]string
	dispatch *[]int
}

func (b observed) Schema() filter.Schema { return b.next.Schema() }

func (b observed) ReadCapabilities() access.Capabilities { return b.next.ReadCapabilities() }

func (b observed) Retrieve(ctx context.Context, q request) (retrieval.ResultSet[task19.Meta], error) {
	*b.calls = append(*b.calls, b.name)
	result, err := b.next.Retrieve(
		ctx,
		retrieval.Query[struct{}]{Read: q.Read, Text: q.EffectiveText(), Options: q.Options},
	)
	*b.dispatch = append(*b.dispatch, len(documentIDs(result)))
	return result, err
}

func leaf(b backend) retrieval.BackendNode[intent, task19.Meta, retrieval.NoExecutionMeta] {
	return retrieval.BackendNode[intent, task19.Meta, retrieval.NoExecutionMeta]{Backend: b}
}

// newCatalogRoute keeps the shipped rule: a non-empty catalog wins, an empty one
// opens the knowledge branch, and web needs explicit host permission.
func newCatalogRoute(catalog, knowledge, web backend) (*pipeline, error) {
	planner := retrieval.RoutePlannerFunc[intent, string, struct{}](
		func(context.Context, request) (retrieval.RouteDecision[string, struct{}], error) {
			return retrieval.RouteDecision[string, struct{}]{Route: catalogBranch}, nil
		},
	)
	type routeContext = retrieval.RequestRouteExecutionContext[intent, retrieval.NoRequestMeta, string, struct{}, task19.Meta, retrieval.NoExecutionMeta]
	builder := retrieval.NewRouteSwitchBuilder[intent, string, struct{}, task19.Meta, retrieval.NoExecutionMeta](
		planner,
	).
		Case(catalogBranch, leaf(catalog)).
		Case(knowledgeBranch, leaf(knowledge)).
		FallbackOnEmpty(catalogBranch, knowledgeBranch)
	if web != nil {
		builder = builder.Case(webBranch, leaf(web)).
			ConditionalFallback(knowledgeBranch, webBranch, func(c routeContext) bool { return c.Request.Intent.webAllowed() })
	}
	route, err := builder.Build()
	if err != nil {
		return nil, err
	}
	return retrieval.NewExecutionPipelineBuilder[intent, task19.Meta, retrieval.NoExecutionMeta]().WithRoot(route).
		Build()
}

// outcome separates the read state from the documents. An insufficient result
// keeps its documents: replacing it with an empty set would hide the reason.
type outcome struct {
	docs    []retrieval.Document[task19.Meta]
	state   string
	stopped string
}

var errSecondBranch = errors.New("second branch is not an allowed local branch")

// weakSearch adds at most one local search after a complete insufficient read.
// It is an experiment of this example, not a retrieval strategy of the library.
type weakSearch struct {
	primary *pipeline
	second  *pipeline
	rule    predicate
}

func newWeakSearch(primary *pipeline, name string, second backend, rule predicate) (*weakSearch, error) {
	if primary == nil || !slices.Contains([]string{catalogBranch, knowledgeBranch}, name) {
		return nil, errSecondBranch
	}
	next, err := retrieval.NewExecutionPipelineBuilder[intent, task19.Meta, retrieval.NoExecutionMeta]().
		WithRoot(leaf(second)).
		Build()
	if err != nil {
		return nil, err
	}
	return &weakSearch{primary: primary, second: next, rule: rule}, nil
}

func (s *weakSearch) search(ctx context.Context, q request) (outcome, error) {
	first, err := s.primary.Execute(ctx, q)
	if access.IsProtectionFailure(err) || ctx.Err() != nil {
		return outcome{}, errors.Join(err, ctx.Err())
	}
	if err != nil {
		return outcome{docs: first.Documents()}, err
	}
	docs := first.Documents()
	out := outcome{docs: docs, state: s.rule.assess(q.Text, docs)}
	switch {
	case out.state != task19.StateInsufficient:
		return out, nil
	case first.Coverage.IsPartial():
		out.stopped = "partial-read"
		return out, nil
	case usedFallback(first.BranchTrace):
		out.stopped = "transition-used"
		return out, nil
	}
	// The request is unchanged: same binding, filter, text and candidate limit.
	next, err := s.second.Execute(ctx, q)
	if access.IsProtectionFailure(err) || ctx.Err() != nil {
		return outcome{}, errors.Join(err, ctx.Err())
	}
	if err != nil {
		return out, err
	}
	if next.Coverage.IsPartial() {
		out.stopped = "partial-read"
		return out, nil
	}
	merger, err := retrieval.NewReciprocalRankFusion[task19.Meta](
		task19.RRFK,
		retrieval.DocumentIDResolver[task19.Meta]{},
	)
	if err != nil {
		return out, err
	}
	merged, err := merger.Merge(ctx, first.ResultSet, next.ResultSet)
	if err != nil {
		return out, err
	}
	out.docs = merged.Documents()
	out.state = s.rule.assess(q.Text, out.docs)
	if err = q.Read.Check(ctx); err != nil {
		return outcome{}, err
	}
	return out, nil
}

func usedFallback(trace []retrieval.BranchStep) bool {
	return slices.ContainsFunc(trace, func(step retrieval.BranchStep) bool {
		return step.Kind == retrieval.BranchKindFallback && step.State == retrieval.BranchStateSelected
	})
}
