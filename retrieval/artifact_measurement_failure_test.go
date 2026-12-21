package retrieval_test

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/retrieval"
)

type measurementError struct{}

func (*measurementError) Error() string        { return "private source failure" }
func (*measurementError) Is(target error) bool { return target == ragy.ErrProtocol }
func (*measurementError) Unwrap() []error      { return []error{context.DeadlineExceeded} }

type measurementContext struct{ context.Context }

func TestMeasurementFailureWrappingDeadline(t *testing.T) {
	// Arrange. Source reports a protocol failure with a deadline as its underlying cause.
	ctx := &measurementContext{t.Context()}
	expired, cancel := context.WithDeadline(t.Context(), time.Unix(1, 0))
	defer cancel()
	private := new(measurementError)
	resource := retrieval.RuneResource(1024)
	resource.Measure = func(context.Context, string) (int64, error) { ctx.Context = expired; return 0, private }
	input := retrieval.NewResultSet([]retrieval.Document[struct{}]{{ID: "a", Content: "needle"}}, nil)
	// Act.
	out, err := (retrieval.DefaultArtifactRenderer[struct{}]{}).Render(
		ctx,
		access.Unrestricted(),
		input,
		retrieval.ArtifactRenderOptions[struct{}]{
			Resource:  resource,
			CloneMeta: func(m struct{}) (struct{}, error) { return m, nil },
		},
	)
	// Assert.
	var leaked *measurementError
	if !access.IsProtectionFailure(err) || !errors.Is(err, context.DeadlineExceeded) || out.RenderedText != "" ||
		len(out.Snippets) != 0 ||
		strings.Contains(err.Error(), private.Error()) ||
		errors.As(err, &leaked) {
		t.Fatal("setup or privacy", err)
	}
	if !errors.Is(err, ragy.ErrProtocol) || !errors.Is(err, private) {
		t.Fatalf(
			"protocol=%v private-cause=%v deadline=%v protected=%v",
			errors.Is(err, ragy.ErrProtocol),
			errors.Is(err, private),
			errors.Is(err, context.DeadlineExceeded),
			access.IsProtectionFailure(err),
		)
	}
}
