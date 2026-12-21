package pgvector

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/skosovsky/ragy/retrieval"
)

type failingPort struct {
	t             *testing.T
	cancel        context.CancelFunc
	failure       error
	reads, writes int
}

func (p *failingPort) fail(ctx context.Context, sql string, args []any) error {
	p.t.Helper()
	if !strings.Contains(sql, "WHERE") || !strings.Contains(sql, "tenant") || len(args) < 4 {
		p.t.Fatal("missing predicate", sql, args)
	}
	for i, v := range integerWireValues() {
		if args[i] != v {
			p.t.Fatal("wrong predicate", args)
		}
	}
	if p.cancel != nil {
		p.cancel()
		return ctx.Err()
	}
	return p.failure
}
func (p *failingPort) Query(ctx context.Context, sql string, args ...any) (Rows, error) {
	p.reads++
	return nil, p.fail(ctx, sql, args[1:])
}
func (p *failingPort) Exec(ctx context.Context, sql string, args ...any) (Result, error) {
	p.writes++
	return nil, p.fail(ctx, sql, args)
}

func TestFilteredPortFailure(t *testing.T) {
	for _, cause := range []error{errors.New("transport"), context.Canceled} {
		t.Run(cause.Error(), func(t *testing.T) {
			// Arrange.
			db := &failingPort{t: t, failure: cause}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			if errors.Is(cause, context.Canceled) {
				db.cancel = cancel
			}
			schema := integerWireSchema(t)
			store, err := New(
				db,
				Config[integerWireMeta]{Space: fixtureSpace(), Table: "docs", Schema: schema},
				&canonicalCodec{},
			)
			if err != nil {
				t.Fatal(err)
			}
			cond := integerMembership(t, schema)
			opts := retrieval.RetrieveOptions{TopK: 1, Filters: cond, Space: fixtureSpace(), Vector: []float32{1}}
			// Act.
			result, readErr := retrieveStore(ctx, store, "policy", opts)
			writeCtx, stop := context.WithCancel(t.Context())
			defer stop()
			if errors.Is(cause, context.Canceled) {
				db.cancel = stop
			}
			deleted, deleteErr := store.DeleteByFilter(writeCtx, cond)
			// Assert.
			if !errors.Is(readErr, cause) || !errors.Is(deleteErr, cause) || result.Len() != 0 ||
				deleted.Deleted != 0 ||
				db.reads != 1 ||
				db.writes != 1 {
				t.Fatal(result, deleted, readErr, deleteErr, db.reads, db.writes)
			}
		})
	}
}
