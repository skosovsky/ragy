package rerank

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/cohere-ai/cohere-go/v2/option"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/retrieval"
)

type hostDoer func(*http.Request) (*http.Response, error)

func (do hostDoer) Do(req *http.Request) (*http.Response, error) { return do(req) }

type lateBody struct {
	io.Reader

	ctx    context.Context
	closes int
}

func (b *lateBody) Close() error { b.closes++; <-b.ctx.Done(); return nil }

func TestDeadlineDuringClose(t *testing.T) {
	// Arrange.
	body := &lateBody{
		Reader: strings.NewReader(
			`{"results":[{"index":0,"relevance_score":1},{"index":1,"relevance_score":0}],"meta":{"billed_units":{"search_units":7}}}`,
		),
	}
	calls := 0
	transport := hostDoer(func(req *http.Request) (*http.Response, error) {
		defer req.Body.Close()
		calls++
		body.ctx = req.Context()
		return &http.Response{StatusCode: http.StatusOK, Body: body}, nil
	})
	c, err := New[struct{}](
		Config{
			SDK:    newSDK("fixture", "https://fixture.invalid", transport),
			Model:  "fixture",
			Limits: embedding.Limits{Timeout: 100 * time.Millisecond},
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	out, err := c.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "query", fixtureDocs())
	// Assert.
	if !errors.Is(err, context.DeadlineExceeded) || calls != 1 || body.closes != 1 || !out.Usage.BilledUnitsKnown ||
		out.Usage.BilledUnits != 7 ||
		!out.Documents.IsEmpty() {
		t.Fatalf("calls=%d closes=%d usage=%+v docs=%d err=%v", calls, body.closes, out.Usage, out.Documents.Len(), err)
	}
}

func TestHostTransportFailure(t *testing.T) {
	// Arrange.
	cause := errors.New("private failure")
	calls := 0
	transport := hostDoer(func(req *http.Request) (*http.Response, error) {
		defer req.Body.Close()
		calls++
		return nil, cause
	})
	c, err := New[struct{}](Config{SDK: newSDK("fixture", "https://fixture.invalid", transport), Model: "fixture"})
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	out, err := c.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "query", fixtureDocs())
	// Assert.
	if !errors.Is(err, cause) || !errors.Is(err, ragy.ErrUnavailable) || errors.Is(err, ragy.ErrProtocol) ||
		strings.Contains(err.Error(), "private") ||
		calls != 1 ||
		out.Usage.BilledUnitsKnown {
		t.Fatalf("err=%v calls=%d", err, calls)
	}
}

func TestNilHeaderOption(t *testing.T) {
	// Arrange.
	var h http.Header
	// Act.
	_, err := NewSDK(http.DefaultClient, option.WithToken("fixture"), option.WithHTTPHeader(h))
	// Assert.
	if !errors.Is(err, ragy.ErrInvalidArgument) {
		t.Fatalf("nil header: %v", err)
	}
}
