package main

import (
	"context"
	"errors"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

func TestDeliveryRetainsPrivateCause(t *testing.T) {
	// Arrange
	_, read, c := binding(t)
	c.expire, c.at = 1, c.deadline
	ordinary := errors.New("private-fixture-error")
	input := retrieval.NewResultSet([]retrieval.Document[ticket]{{ID: "a", Content: "needle"}}, nil)
	// Act
	out, err := retrieval.DeliverRead(t.Context(), read, input, ordinary, nil)
	// Assert
	if !out.IsEmpty() || !errors.Is(err, ordinary) || !access.IsProtectionFailure(err) ||
		!errors.Is(err, ragy.ErrUnavailable) ||
		strings.Contains(err.Error(), ordinary.Error()) {
		t.Fatalf(
			"out=%d ordinary=%t expired=%t protected=%t err=%q",
			out.Len(),
			errors.Is(err, ordinary),
			errors.Is(err, ragy.ErrUnavailable),
			access.IsProtectionFailure(err),
			err,
		)
	}
}

type failingLoader struct{ onLoad func() error }

func (l failingLoader) Load(_ context.Context, _ source.LookupRequest) ([]source.Materialized[page], error) {
	return nil, l.onLoad()
}
func TestLoaderFailureWithFreshnessLoss(t *testing.T) {
	for _, mode := range []string{"ordinary", "both", "expiry"} {
		t.Run(mode, func(t *testing.T) {
			// Arrange
			schema, read, c := binding(t)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			ordinary := errors.New("private-fixture-error")
			loader := failingLoader{func() error {
				if mode != "ordinary" {
					c.expire, c.at = c.checks+1, c.deadline
					if mode == "both" {
						c.onCheck = func() error { cancel(); return nil }
					}
				}
				return ordinary
			}}
			reader, e := source.NewReader(source.ReadConfig[accessList, page]{
				Schema: schema, Target: "manual", Catalog: new(library), Loader: loader,
				Attributes: func(a accessList) (filter.RawAttributes, error) {
					return filter.RawAttributes{"tenant": string(a.owner)}, nil
				},
				ClonePayload:    func(p page) (page, error) { return p, nil },
				ValidatePayload: func(source.Reference, page) error { return nil }})
			ok(t, e)
			// Act
			out, err := reader.Lookup(ctx, source.LookupRequest{Read: read, References: []source.Reference{ref("a")}})
			// Assert
			if len(out) != 0 || !access.IsProtectionFailure(err) || !errors.Is(err, ordinary) ||
				(mode != "ordinary" && !errors.Is(err, ragy.ErrUnavailable)) ||
				(mode == "both" && !errors.Is(err, context.Canceled)) ||
				strings.Contains(err.Error(), ordinary.Error()) {
				t.Fatalf(
					"out=%d ordinary=%t expired=%t canceled=%t protected=%t err=%q",
					len(out),
					errors.Is(err, ordinary),
					errors.Is(err, ragy.ErrUnavailable),
					errors.Is(err, context.Canceled),
					access.IsProtectionFailure(err),
					err,
				)
			}
		})
	}
}
func TestSimultaneousDeliveryCauses(t *testing.T) {
	// Arrange
	_, read, c := binding(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	c.expire, c.at = 1, c.deadline
	c.onCheck = func() error { cancel(); return nil }
	partial := retrieval.NewResultSet([]retrieval.Document[ticket]{{ID: "a", Content: "needle"}}, nil)
	cause := errors.New("source diagnostic marker")
	// Act
	out, err := retrieval.DeliverRead(ctx, read, partial, cause, nil)
	// Assert
	if !out.IsEmpty() || !access.IsProtectionFailure(err) || !errors.Is(err, cause) ||
		!errors.Is(err, ragy.ErrUnavailable) ||
		!errors.Is(err, context.Canceled) {
		t.Fatalf("classification lost %v", err)
	}
	if strings.Contains(err.Error(), cause.Error()) {
		t.Fatalf("public error %q", err)
	}
}

type loaderWithError struct {
	*library

	cause error
}

func (l loaderWithError) Load(context.Context, source.LookupRequest) ([]source.Materialized[page], error) {
	return nil, l.cause
}
func TestFinalReaderGatePreservesLoaderCause(t *testing.T) {
	// Arrange
	schema, read, c := binding(t)
	cause := errors.New("loader fault")
	h := loaderWithError{new(library), cause}
	reader, e := source.NewReader(source.ReadConfig[accessList, page]{
		Schema:  schema,
		Target:  "manual",
		Catalog: h,
		Loader:  h,
		Attributes: func(a accessList) (filter.RawAttributes, error) {
			return filter.RawAttributes{"tenant": string(a.owner)}, nil
		},
		ClonePayload:    func(p page) (page, error) { return p, nil },
		ValidatePayload: func(source.Reference, page) error { return nil },
	})
	ok(t, e)
	run := func() ([]source.Materialized[page], error) {
		return reader.Lookup(t.Context(), source.LookupRequest{Read: read, References: []source.Reference{ref("a")}})
	}
	_, err := run()
	if !errors.Is(err, cause) {
		t.Fatal("calibration")
	}
	c.expire, c.checks, c.at = c.checks, 0, c.deadline
	// Act
	out, err := run()
	// Assert
	if len(out) != 0 || !access.IsProtectionFailure(err) || !errors.Is(err, ragy.ErrUnavailable) ||
		c.checks != c.expire {
		t.Fatal("wrong gate", err)
	}
	if !errors.Is(err, cause) {
		t.Fatalf("lost loader cause on final gate %d", c.checks)
	}
}
