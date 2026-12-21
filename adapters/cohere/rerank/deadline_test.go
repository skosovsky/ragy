package rerank

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/cohere-ai/cohere-go/v2/core"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/retrieval"
)

type delayedCloseProbe struct {
	io.Reader

	calls, closes   atomic.Int32
	code            int
	started, closed time.Time
}

func (d *delayedCloseProbe) Close() error { d.closes.Add(1); d.closed = time.Now(); return nil }
func (d *delayedCloseProbe) Do(r *http.Request) (*http.Response, error) {
	defer r.Body.Close()
	d.calls.Add(1)
	d.started = time.Now()
	return &http.Response{StatusCode: d.code, Header: http.Header{"Retry-After": {"1"}}, Body: d}, nil
}
func TestRetriableResponseDeadline(t *testing.T) {
	for _, code := range []int{400, 408, 429, 503} {
		// Arrange.
		d := &delayedCloseProbe{code: code, Reader: strings.NewReader(`{"message":"fixture"}`)}
		c, err := New[struct{}](
			Config{
				SDK:    newSDK("fixture", "https://fixture.invalid", d),
				Model:  "fixture",
				Limits: embedding.Limits{Timeout: 100 * time.Millisecond},
			},
		)
		if err != nil {
			t.Fatal(err)
		}
		// Act.
		out, err := c.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "query", fixtureDocs())
		elapsed := time.Since(d.started)
		// Assert.
		t.Logf(
			"code=%d err=%v deadline=%t calls=%d closes=%d delayedClose=%s return=%s known=%t",
			code,
			err,
			errors.Is(err, context.DeadlineExceeded),
			d.calls.Load(),
			d.closes.Load(),
			d.closed.Sub(d.started),
			elapsed,
			out.Usage.BilledUnitsKnown,
		)
		apiErr, ok := errors.AsType[*core.APIError](err)
		if !ok || apiErr.StatusCode != code || errors.Is(err, context.DeadlineExceeded) ||
			elapsed > 500*time.Millisecond ||
			d.calls.Load() != 1 ||
			d.closes.Load() != 1 ||
			out.Usage.BilledUnitsKnown {
			t.Errorf("status %d: deadline 100ms not honored or resource invariant failed", code)
		}
	}
}

func TestSDKRequiresHostTransport(t *testing.T) {
	// Arrange.
	var missing *http.Client
	// Act.
	_, err := NewSDK(missing)
	_, emptyErr := New[struct{}](Config{SDK: &SDK{}, Model: "fixture"})
	// Assert.
	if !errors.Is(err, ragy.ErrInvalidArgument) || !errors.Is(emptyErr, ragy.ErrInvalidArgument) {
		t.Fatal(err, emptyErr)
	}
}
