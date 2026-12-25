package bridge_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/skosovsky/memy"

	"github.com/skosovsky/ragy/access"
	bridge "github.com/skosovsky/ragy/examples/context-bridge"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
)

func TestIncompatibleSignalScale(t *testing.T) {
	// Arrange.
	f := newFixture(t)
	configureScores(f, "incompatible")
	// Act.
	out, err := f.b.Run(t.Context())
	// Assert.
	if !errors.Is(err, memy.ErrUnsupported) || out.Public != nil || len(f.sink.data) != 0 {
		t.Fatal(err, len(f.sink.data))
	}
}

func TestPublicationExpiry(t *testing.T) {
	// Arrange. Advance the decision clock inside the synchronous effect.
	f := newFixture(t)
	now := time.Unix(2000, 0)
	f.b.Read = fixtureRead(t, &now, func(context.Context, access.Snapshot) error { return nil })
	calls := 0
	f.b.Publish = func(ctx context.Context, p bridge.Published[uncertainty]) error {
		calls++
		if err := f.sink.publish(ctx, p); err != nil {
			return err
		}
		now = now.Add(time.Second)
		return nil
	}
	// Act.
	got, err := f.b.Run(t.Context())
	// Assert. The host reconciles the existing effect without retrying.
	if err == nil || got.Public != nil || got.Durable != nil || got.Evidence.Text != "" || calls != 1 ||
		len(f.sink.data) != 1 {
		t.Fatal(err, calls, len(f.sink.data))
	}
}

func fixtureRead(t *testing.T, now *time.Time, fn access.AuthorityFunc) access.Binding {
	t.Helper()
	fields := filter.NewSchema()
	tenant, err := fields.String("tenant")
	check(t, err)
	schema, err := fields.Build()
	check(t, err)
	builder, err := filter.NewBuilder(schema)
	check(t, err)
	cond, err := filter.Eq(builder, tenant, "local").Build()
	check(t, err)
	read, err := access.Scoped(
		access.ScopedConfig{
			Schema:      schema,
			Mandatory:   cond,
			Publication: access.CurrentPublication(),
			Authority:   fn,
			Now:         func() time.Time { return *now },
			Snapshot: access.Snapshot{
				Identity:    "local",
				PolicyEpoch: 1,
				IssuedAt:    *now,
				ExpiresAt:   now.Add(time.Second),
			},
		},
	)
	check(t, err)
	return read
}

func TestCanonicalFailureClasses(t *testing.T) {
	for _, tc := range []struct {
		name string
		want error
	}{
		{"source", memy.ErrSourceUnavailable}, {"missing", memy.ErrStaleInput}, {"budget", memy.ErrBudget},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange.
			f := newFixture(t)
			switch tc.name {
			case "source":
				check(
					t,
					f.sources.Put(
						f.b.Scope,
						memy.Source[string]{ID: "source-0", Revision: "revision-2", Reference: "host-retained-text"},
					),
				)
			case "missing":
				f.batch.Documents[0].Meta.Canonical.RecordID = "unknown"
			case "budget":
				f.b.MaxCandidates = 1
			}
			projections := 0
			project := f.b.Project
			f.b.Project = func(ctx context.Context, r memy.Record[knowledge, string]) (retrieval.Document[metadata], error) {
				projections++
				return project(ctx, r)
			}
			// Act.
			out, err := f.b.Run(t.Context())
			// Assert.
			if !errors.Is(err, tc.want) || out.Public != nil || len(f.sink.data) != 0 || projections != 0 {
				t.Fatal(err, projections)
			}
		})
	}
}

func publicationProbe(t *testing.T, empty bool, stop int, expire bool) (int, int, int, error) {
	var checks, before, writes int
	t.Helper()
	f := newFixture(t)
	if empty {
		f.batch.Documents = nil
	}
	now := time.Unix(5000, 0)
	f.b.Read = fixtureRead(t, &now, func(context.Context, access.Snapshot) error {
		checks++
		if checks == stop {
			if !expire {
				return memy.ErrUnavailable
			}
			now = now.Add(time.Second)
		}
		return nil
	})
	f.b.Publish = func(context.Context, bridge.Published[uncertainty]) error { before = checks; writes++; return nil }
	out, err := f.b.Run(t.Context())
	if err != nil && (out.Public != nil || out.Durable != nil || out.Evidence.Text != "") {
		t.Fatal("partial publication")
	}
	return checks, before, writes, err
}

func TestFinalReadBoundaries(t *testing.T) {
	for _, empty := range []bool{false, true} {
		// Arrange. Calibrate actual callbacks for the same successful operation.
		total, before, writes, err := publicationProbe(t, empty, 0, false)
		check(t, err)
		if total == 0 || (empty && writes != 0) || (!empty && (writes != 1 || before == 0 || total <= before)) {
			t.Fatal(total, before, writes)
		}
		checkFinalBoundary(t, empty, total, before)
	}
}

func checkFinalBoundary(t *testing.T, empty bool, total, before int) {
	t.Helper()
	for _, expire := range []bool{false, true} {
		for _, stop := range []int{before, total} {
			if stop == 0 {
				continue
			}
			// Act.
			calls, _, n, err := publicationProbe(t, empty, stop, expire)
			// Assert.
			want := 0
			if !empty && stop == total {
				want = 1
			}
			if err == nil || calls != stop || n != want {
				t.Fatal(empty, expire, stop, err, calls, n)
			}
		}
	}
}

// Deduplication would drop an input without a durable record of the choice.
func TestRunRejectsRendererDedup(t *testing.T) {
	// Arrange
	f := newFixture(t)
	f.b.Options.Render.DedupKey = func(d retrieval.Document[metadata]) string { return d.ID }
	// Act
	out, err := f.b.Run(t.Context())
	// Assert
	if !errors.Is(err, memy.ErrInvalid) || out.Public != nil || len(f.sink.data) != 0 {
		t.Fatalf("got %v, want an invalid configuration without publication", err)
	}
}
