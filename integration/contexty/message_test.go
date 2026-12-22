package ragycontext

import (
	"context"
	"errors"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/skosovsky/contexty"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

func setup(t *testing.T) (retrieval.RetrievalContextArtifact[string], Options) {
	t.Helper()
	docs := []retrieval.Document[string]{{ID: "private-id", Content: "Москва & цена", Meta: "private-meta"}}
	artifact, err := (retrieval.DefaultArtifactRenderer[string]{}).Render(
		t.Context(),
		retrieval.UnrestrictedRead(),
		retrieval.NewResultSet(docs, nil),
		retrieval.ArtifactRenderOptions[string]{
			Resource:  retrieval.RuneResource(1000),
			CloneMeta: func(m string) (string, error) { return m, nil },
			FormatSnippet: func(s retrieval.ContextSnippet[string]) (retrieval.FormattedSnippet, error) {
				return retrieval.FormattedSnippet{
					Text:        s.Content,
					ContentSpan: source.ByteSpan{End: len(s.Content)},
				}, nil
			},
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	return artifact, Options{
		MessageID: "context",
		Role:      contexty.RoleUser,
		Prefix:    "До ",
		Suffix:    " конец",
		Limits: Limits{
			Bytes:         1000,
			Runes:         1000,
			JSONBytes:     2000,
			Tokens:        1000,
			Tokenizer:     "test-runes",
			MeasureTokens: func(ctx context.Context, s string) (int64, error) { return int64(utf8.RuneCountInString(s)), ctx.Err() },
		},
	}
}

func TestBuild(t *testing.T) {
	// Arrange.
	a, o := setup(t)
	// Act.
	got, err := Build(t.Context(), retrieval.UnrestrictedRead(), a, o)
	// Assert.
	if err != nil || len(got.Spans) != 1 || !got.Spans[0].Matches(got.Text, a.Snippets[0].Content) ||
		strings.Contains(got.Public, "private") ||
		got.Message.Role != o.Role ||
		len(got.Message.Extensions) != 0 {
		t.Fatal(err)
	}
}

func TestInvalidArtifact(t *testing.T) {
	// Arrange.
	a, o := setup(t)
	a.Snippets[0].RenderedSpan.Start++
	// Act.
	got, err := Build(t.Context(), retrieval.UnrestrictedRead(), a, o)
	// Assert.
	if !errors.Is(err, ragy.ErrProtocol) || got.Public != "" {
		t.Fatal(err)
	}
}

func TestIndependentLimits(t *testing.T) {
	for _, key := range []string{"bytes", "runes", "json", "tokens"} {
		t.Run(key, func(t *testing.T) {
			// Arrange.
			a, o := setup(t)
			switch key {
			case "bytes":
				o.Limits.Bytes = 1
			case "runes":
				o.Limits.Runes = 1
			case "json":
				o.Limits.JSONBytes = 1
			case "tokens":
				o.Limits.Tokens = 1
			}
			// Act.
			got, err := Build(t.Context(), retrieval.UnrestrictedRead(), a, o)
			// Assert.
			if !errors.Is(err, retrieval.ErrArtifactLimit) || got.Public != "" {
				t.Fatal(err)
			}
		})
	}
}

func TestUncertainTransformation(t *testing.T) {
	for _, clip := range []bool{true, false} {
		// Arrange.
		a, o := setup(t)
		if clip {
			o.TruncateRunes = 2
		} else {
			o.Rewrite = func(ctx context.Context, s string) (string, error) { return s, ctx.Err() }
		}
		// Act.
		got, err := Build(t.Context(), retrieval.UnrestrictedRead(), a, o)
		// Assert.
		if err != nil || len(got.Spans) != 0 || !got.Uncertain || got.Truncated != clip || !utf8.ValidString(got.Text) {
			t.Fatal(err, got)
		}
	}
}

func TestMeasureCancellation(t *testing.T) {
	// Arrange.
	a, o := setup(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	o.Limits.MeasureTokens = func(context.Context, string) (int64, error) { cancel(); return 1, nil }
	// Act.
	got, err := Build(ctx, retrieval.UnrestrictedRead(), a, o)
	// Assert.
	if !errors.Is(err, context.Canceled) || got.Public != "" {
		t.Fatal(err)
	}
}

func TestInvalidEnvelope(t *testing.T) {
	for _, key := range []string{"rewrite", "role", "prefix", "id"} {
		// Arrange.
		a, o := setup(t)
		switch key {
		case "rewrite":
			o.Rewrite = func(context.Context, string) (string, error) { return "\xff", nil }
		case "role":
			o.Role = contexty.RoleSystem
		case "prefix":
			o.Prefix = "\xff"
		case "id":
			o.MessageID = " "
		}
		// Act.
		got, err := Build(t.Context(), retrieval.UnrestrictedRead(), a, o)
		// Assert.
		if !errors.Is(err, ragy.ErrInvalidArgument) || got.Public != "" {
			t.Fatal(key, err)
		}
	}
}
