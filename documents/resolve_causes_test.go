package documents_test

import (
	"context"
	"errors"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/documents"
	"github.com/skosovsky/ragy/source"
)

func TestResolveRetainsNestedExpiryAndCancellation(t *testing.T) {
	// Arrange
	f := newHydrationFixture(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	loc := source.Locator{Reference: f.r1, Kind: source.TextLocation, Span: source.ByteSpan{Start: 0, End: 1}}
	q := documents.TextResolveRequest{Read: f.read, Locations: []source.Locator{loc}}
	calls := 0
	*f.onValidate = func(*time.Time) { calls++ }
	x, err := f.reader.ResolveText(ctx, q)
	if err != nil || len(x) != 1 {
		t.Fatal("calibration", err)
	}
	last := calls
	calls = 0
	*f.onValidate = func(now *time.Time) {
		calls++
		if calls == last-1 {
			*now = time.Unix(110, 0)
			cancel()
		}
	}
	// Act
	got, err := f.reader.ResolveText(ctx, q)
	// Assert
	if len(got) != 0 || !errors.Is(err, ragy.ErrUnavailable) || !errors.Is(err, context.Canceled) ||
		!access.IsProtectionFailure(err) {
		t.Fatalf(
			"out=%d ordinary=n/a expired=%t canceled=%t protected=%t calls=%d/%d err=%q",
			len(got),
			errors.Is(err, ragy.ErrUnavailable),
			errors.Is(err, context.Canceled),
			access.IsProtectionFailure(err),
			calls,
			last,
			err,
		)
	}
}
