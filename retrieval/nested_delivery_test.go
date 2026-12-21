package retrieval_test

import (
	"context"
	"errors"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	r "github.com/skosovsky/ragy/retrieval"
)

type partialObservationMerger struct{ cause error }

func (m partialObservationMerger) Merge(
	_ context.Context,
	sets ...r.ResultSet[accessMeta],
) (r.ResultSet[accessMeta], error) {
	return sets[0], m.cause
}
func TestExpiredDeliveryClearsNestedFusionObservations(t *testing.T) {
	// Arrange
	schema := newScopeFixture(t, allowAuthority()).schema
	clock := &cacheClock{instant: time.Unix(100, 0)}
	revoke := false
	read := finalGateBinding(t, schema, clock, access.AuthorityFunc(func(context.Context, access.Snapshot) error {
		if revoke {
			clock.advance(10 * time.Second)
		}
		return nil
	}))
	cause := errors.New("ordinary merger")
	node := r.RequestAggregateNode[struct{}, struct{}, accessMeta, string]{
		Nodes: []r.RequestExecutionNode[struct{}, struct{}, accessMeta, string]{
			callbackNode(
				"backend",
				schema,
				func() (r.ResultSet[accessMeta], error) { return callbackDocuments(), nil },
			),
		},
		Merger: partialObservationMerger{cause},
	}
	result, err := node.Execute(t.Context(), callbackRequest(read), "")
	if !errors.Is(err, cause) || result.Len() != 1 {
		t.Fatal("calibration", err)
	}
	original, ok := errors.AsType[*r.FusionFailureError[accessMeta]](err)
	if !ok || len(original.Observations()) != 1 {
		t.Fatal("missing ordinary observations")
	}

	// Act
	revoke = true
	out, err := r.DeliverExecutionRead(t.Context(), read, result, err, nil)
	// Assert
	if !out.IsEmpty() || !access.IsProtectionFailure(err) || !errors.Is(err, ragy.ErrUnavailable) ||
		!errors.Is(err, cause) {
		t.Fatal("delivery", err)
	}
	partial, ok := r.AsPartialFailure[accessMeta](err)
	if !ok || !partial.Result.IsEmpty() {
		t.Fatal("partial view")
	}
	direct, ok := errors.AsType[*r.FusionFailureError[accessMeta]](err)
	if !ok || len(direct.Observations()) != 0 {
		t.Fatal("direct view")
	}
	if len(partial.Errors) != 1 || len(original.Observations()) != 1 {
		t.Fatal("branch count or caller's original observations changed")
	}
	child, ok := errors.AsType[*r.FusionFailureError[accessMeta]](partial.Errors[0])
	if !ok || len(child.Observations()) != 0 || !errors.Is(child, cause) {
		t.Fatal("nested fusion view must retain only the cause")
	}

	type observed interface {
		error
		Observations() []r.ResultSet[accessMeta]
	}
	for _, failure := range []error{err, partial.Errors[0], access.Protect(err), access.NonSkippable(err)} {
		diagnostic, found := errors.AsType[observed](failure)
		if !found || len(diagnostic.Observations()) != 0 {
			t.Errorf("inconsistent observation interface on %T", failure)
		}
	}
}
