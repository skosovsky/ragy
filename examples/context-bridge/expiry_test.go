package bridge_test

import (
	"context"
	"encoding/json"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/skosovsky/memy"

	"github.com/skosovsky/ragy/access"
	bridge "github.com/skosovsky/ragy/examples/context-bridge"
)

// duringDecode runs inside the host decoder of slowUncertainty.
//
//nolint:gochecknoglobals // A JSON decoder of a host type receives no context.
var duringDecode atomic.Pointer[func()]

type slowUncertainty struct {
	State string
}

func (u *slowUncertainty) UnmarshalJSON(data []byte) error {
	if f := duringDecode.Load(); f != nil {
		(*f)()
	}
	var value struct {
		State string `json:"State"`
	}
	err := json.Unmarshal(data, &value)
	u.State = value.State
	return err
}

// afterView runs a callback after every fenced view of the store.
type afterView struct {
	memy.Store

	after func()
}

func (s afterView) FencedView(ctx context.Context, scope memy.Scope, fn func(memy.Bucket) error) error {
	err := s.Store.FencedView(ctx, scope, fn)
	s.after()
	return err
}

// expireAt returns a permission that ends at the numbered step. Zero never ends it.
func expireAt(t *testing.T, stop int) (access.Binding, *int, func()) {
	t.Helper()
	now, steps := time.Unix(9000, 0), 0
	read := fixtureRead(t, &now, func(context.Context, access.Snapshot) error { return nil })
	return read, &steps, func() {
		steps++
		if steps == stop {
			now = now.Add(time.Second)
		}
	}
}

// The permission ends while a stored snapshot is decoded, the last time inside the publication.
func TestExpiryInsideDecodePublishesNothing(t *testing.T) {
	run := func(stop int) (int, int, bridge.Published[slowUncertainty], error) {
		f := newFixture(t)
		read, steps, step := expireAt(t, stop)
		writes := 0
		b := bridge.Bridge[knowledge, string, string, metadata, slowUncertainty]{
			Engine: f.b.Engine, Authority: f.b.Authority, Scope: f.b.Scope, Purpose: f.b.Purpose, Read: read,
			Retrieve: f.b.Retrieve, Map: f.b.Map, Project: f.b.Project, MaxCandidates: f.b.MaxCandidates,
			Options: f.b.Options,
			Uncertainty: func(context.Context, memy.Record[knowledge, string]) (*slowUncertainty, error) {
				return &slowUncertainty{State: "open"}, nil
			},
			Publish: func(context.Context, bridge.Published[slowUncertainty]) error { writes++; return nil },
		}
		duringDecode.Store(&step)
		defer duringDecode.Store(nil)
		out, err := b.Run(t.Context())
		return *steps, writes, out, err
	}
	// Arrange. Count the decodes of the same successful operation.
	total, writes, _, err := run(0)
	check(t, err)
	if total == 0 || writes != 1 {
		t.Fatal(total, writes)
	}
	for stop := 1; stop <= total; stop++ {
		// Act.
		_, writes, out, err := run(stop)
		// Assert.
		if err == nil || writes != 0 || out.Public != nil || out.Durable != nil {
			t.Fatalf("decode %d of %d: %v, writes %d", stop, total, err, writes)
		}
	}
}

// An empty batch publishes nothing, and its answer still needs a live permission.
func TestExpiryAfterFenceOfAnEmptyBatch(t *testing.T) {
	run := func(stop int) (int, bridge.Published[uncertainty], error) {
		f := newFixture(t)
		f.batch.Documents = nil
		read, steps, step := expireAt(t, stop)
		f.b.Read = read
		f.store.Store = afterView{Store: f.store.Store, after: step}
		f.b.Publish = func(context.Context, bridge.Published[uncertainty]) error {
			t.Error("an empty batch was published")
			return nil
		}
		out, err := f.b.Run(t.Context())
		return *steps, out, err
	}
	// Arrange. Count the fenced views of the same successful operation.
	total, _, err := run(0)
	check(t, err)
	if total == 0 {
		t.Fatal("no fenced view")
	}
	for stop := 1; stop <= total; stop++ {
		// Act.
		_, out, err := run(stop)
		// Assert.
		if err == nil || out.Public != nil || out.Durable != nil {
			t.Fatalf("view %d of %d: %v", stop, total, err)
		}
	}
}

func TestForgetDuringAnEmptySearch(t *testing.T) {
	// Arrange.
	f := newFixture(t)
	f.b.Retrieve = func(ctx context.Context) (bridge.Batch[metadata], error) {
		_, err := f.forget(ctx)
		return bridge.Batch[metadata]{Documents: nil, Coverage: f.batch.Coverage}, err
	}
	// Act.
	out, err := f.b.Run(t.Context())
	// Assert.
	if !errors.Is(err, memy.ErrStaleInput) || out.Public != nil {
		t.Fatal(err)
	}
}
