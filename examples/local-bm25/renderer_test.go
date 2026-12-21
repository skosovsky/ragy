package main

import (
	"errors"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	r "github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

func TestRendererPreservesLoaderFailureAtExpiry(t *testing.T) {
	// Arrange
	schema, read, c := binding(t)
	ordinary := errors.New("private-loader-marker")
	loader := failingLoader{func() error {
		c.expire, c.at = c.checks+1, c.deadline
		return ordinary
	}}
	reader, e := source.NewReader(source.ReadConfig[accessList, page]{
		Schema: schema, Target: "manual", Catalog: new(library), Loader: loader,
		Attributes: func(a accessList) (filter.RawAttributes, error) {
			return filter.RawAttributes{"tenant": string(a.owner)}, nil
		},
		ClonePayload:    func(p page) (page, error) { return p, nil },
		ValidatePayload: func(source.Reference, page) error { return nil },
	})
	ok(t, e)
	input := r.NewResultSet([]r.Document[ticket]{{ID: "a", Content: "needle"}}, nil)
	var inner error

	opts := r.ArtifactRenderOptions[ticket]{Resource: r.RuneResource(1024),
		CloneMeta: func(m ticket) (ticket, error) { return m, nil },
		Mapping: func(r.Document[ticket]) (source.MappedText, error) {
			_, inner = reader.Lookup(
				t.Context(),
				source.LookupRequest{Read: read, References: []source.Reference{ref("a")}},
			)
			return source.MappedText{}, inner
		},
	}

	// Act
	out, err := (r.DefaultArtifactRenderer[ticket]{}).Render(t.Context(), read, input, opts)

	// Assert
	if !errors.Is(inner, ordinary) || !access.IsProtectionFailure(inner) || !errors.Is(inner, ragy.ErrUnavailable) {
		t.Fatal("bad setup", inner)
	}
	if !errors.Is(err, ordinary) || !access.IsProtectionFailure(err) || !errors.Is(err, ragy.ErrUnavailable) ||
		strings.Contains(err.Error(), ordinary.Error()) ||
		out.RenderedText != "" ||
		len(out.Snippets) != 0 {
		t.Fatalf(
			"readerSource=%v rendererSource=%v expiry=%v protection=%v payload=%d",
			errors.Is(inner, ordinary),
			errors.Is(err, ordinary),
			errors.Is(err, ragy.ErrUnavailable),
			access.IsProtectionFailure(err),
			len(out.RenderedText),
		)
	}
}

func TestProtectedPartialViewsRemainEmpty(t *testing.T) {
	for _, path := range []string{"result", "execution"} {
		t.Run(path, func(t *testing.T) {
			// Arrange.
			_, read, c := binding(t)
			c.expire, c.at = 1, c.deadline
			rs := r.NewResultSet([]r.Document[ticket]{{ID: "a", Content: "needle"}}, nil)
			cause := errors.New("source")
			partial := &r.PartialFailureError[ticket]{Result: rs, Errors: []error{cause}}

			// Act.
			var out r.ResultSet[ticket]
			var err error
			if path == "execution" {
				input := r.RetrievalResult[ticket, struct{}]{ResultSet: rs}
				result, failure := r.DeliverExecutionRead(t.Context(), read, input, partial, nil)
				out, err = result.ResultSet, failure
			} else {
				out, err = r.DeliverRead(t.Context(), read, rs, partial, nil)
			}

			// Assert.
			if !out.IsEmpty() || partial.Result.Len() != 1 {
				t.Fatal("unexpected output or modified input")
			}
			for _, failure := range []error{err, access.Protect(err), access.NonSkippable(err)} {
				view, ok := r.AsPartialFailure[ticket](failure)
				if !ok || !view.Result.IsEmpty() || !access.IsProtectionFailure(failure) ||
					!errors.Is(failure, cause) || !errors.Is(failure, ragy.ErrUnavailable) {
					t.Errorf("inconsistent partial view for %T", failure)
				}
			}
		})
	}
}
