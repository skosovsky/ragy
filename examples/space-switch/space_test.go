//go:build darwin || linux

package spaceswitch

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/retrieval"
)

func contents(found []retrieval.Document[groupMeta]) []string {
	var out []string
	for _, d := range found {
		out = append(out, d.Content)
	}
	return out
}

func vacation() document { return handbook()[0] }

func jina(model string) dense.Space {
	return dense.Space{
		Model: model, ModelRevision: "unobserved", Configuration: "paragraphs/v1", VectorSpace: model,
		Dimension: 1024, Metric: embedding.Cosine,
	}
}

func queryVector(t *testing.T, encoder dense.Embedder) dense.Embedding {
	t.Helper()
	result, err := encoder.Embed(t.Context(), dense.Request{Inputs: []string{"отпуск"}, Purpose: embedding.Query})
	if err != nil {
		t.Fatal(err)
	}
	return result.Embeddings[0]
}

func TestSpacesOfOneLengthNeverMix(t *testing.T) {
	for name, spaces := range map[string][2]dense.Space{
		"fixtures":          {oldSpace(), newSpace()},
		"jina v3 and v5":    {jina("jina-embeddings-v3"), jina("jina-embeddings-v5-text-small")},
		"unknown and known": {oldSpace(), func() dense.Space { s := oldSpace(); s.ModelRevision = "1"; return s }()},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			b := &bench{
				t: t, root: filepath.Join(t.TempDir(), "host"), limits: generous(),
				old: &fixtureEncoder{space: spaces[0], features: words},
				new: &fixtureEncoder{space: spaces[1], features: words},
			}
			b.open()
			b.write(vacation())
			foreign := queryVector(t, b.new)
			reading, err := b.host.Open(t.Context(), "staff")
			if err != nil {
				t.Fatal(err)
			}
			oldCalls, newCalls := b.old.called(), b.new.called()

			// Act
			found, mixed := b.host.pairs[oldPair].retrieve(t.Context(), reading.read, foreign, 3)
			reading.Close()
			if err = b.host.Close(); err != nil {
				t.Fatal(err)
			}
			_, swapped := openHost(b.root, oldPair, map[string]dense.Embedder{oldPair: b.new, newPair: b.old}, b.limits)

			// Assert
			if !errors.Is(mixed, ragy.ErrInvalidArgument) || len(found.Documents()) != 0 {
				t.Fatalf("mixed query: %v, %d documents", mixed, len(found.Documents()))
			}
			if !errors.Is(swapped, ragy.ErrInvalidArgument) {
				t.Fatalf("swapped encoders: %v", swapped)
			}
			if b.old.called() != oldCalls || b.new.called() != newCalls {
				t.Fatal("a refused space was encoded")
			}
		})
	}
}

func TestChangedProfileNeverOpensTheOldIndex(t *testing.T) {
	for name, change := range map[string]func(*dense.Space){
		"dimension":     func(s *dense.Space) { s.Dimension = 512 },
		"metric":        func(s *dense.Space) { s.Metric = embedding.Dot },
		"configuration": func(s *dense.Space) { s.Configuration = "paragraphs/v2" },
		"revision":      func(s *dense.Space) { s.ModelRevision = "1" },
		"model":         func(s *dense.Space) { s.Model = "fixture-other" },
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			b := newBench(t, vacation())
			if err := b.host.Close(); err != nil {
				t.Fatal(err)
			}
			calls := b.old.called()

			// Act
			change(&b.old.space)
			_, err := openHost(b.root, oldPair, b.encoders(), b.limits)
			b.old.space = oldSpace()
			afterwards := b.old.called()
			b.open()

			// Assert
			if !errors.Is(err, ragy.ErrInvalidArgument) || afterwards != calls {
				t.Fatalf("error %v, calls %d", err, afterwards-calls)
			}
			b.sees("staff", "отпуск", "согласуют", true)
		})
	}
}

func damages() map[string]func(dense.Request, *dense.Result) {
	return map[string]func(dense.Request, *dense.Result){
		"short":   func(_ dense.Request, r *dense.Result) { r.Embeddings[0].Vector = r.Embeddings[0].Vector[:767] },
		"empty":   func(_ dense.Request, r *dense.Result) { r.Embeddings[0].Vector = nil },
		"nan":     func(_ dense.Request, r *dense.Result) { r.Embeddings[0].Vector[0] = float32(math.NaN()) },
		"zero":    func(_ dense.Request, r *dense.Result) { clear(r.Embeddings[0].Vector) },
		"space":   func(_ dense.Request, r *dense.Result) { r.Embeddings[0].Space = newSpace() },
		"missing": func(_ dense.Request, r *dense.Result) { r.Embeddings = r.Embeddings[1:] },
		"extra":   func(_ dense.Request, r *dense.Result) { r.Embeddings = append(r.Embeddings, r.Embeddings[0]) },
	}
}

func TestDamagedVectorGivesNoResult(t *testing.T) {
	for name, damage := range damages() {
		t.Run(name, func(t *testing.T) {
			// Arrange
			b := newBench(t, vacation())
			before := b.host.pairs[oldPair].at()
			next := vacation()
			next.Text = "Отпуск теперь согласует директор."
			b.old.set(nil, damage)
			reading, err := b.host.Open(t.Context(), "staff")
			if err != nil {
				t.Fatal(err)
			}
			defer reading.Close()

			// Act
			found, searchErr := reading.Search(t.Context(), "отпуск", 3)
			writeErr := b.host.Write(t.Context(), next)
			b.old.set(nil, nil)

			// Assert
			if !errors.Is(searchErr, ragy.ErrProtocol) || len(found.Documents()) != 0 {
				t.Fatalf("query: %v", searchErr)
			}
			if !errors.Is(writeErr, errBehind) || b.host.pairs[oldPair].at() != before {
				t.Fatalf("document: %v, position %d", writeErr, b.host.pairs[oldPair].at())
			}
			b.sees("staff", "отпуск", "директор", false)
			b.catchUp(oldPair)
			b.sees("staff", "отпуск", "директор", true)
		})
	}
}

func TestLostPinnedRecordIsNotReplaced(t *testing.T) {
	// Arrange
	b := newBench(t, vacation())
	reading, err := b.host.Open(t.Context(), "staff")
	if err != nil {
		t.Fatal(err)
	}
	defer reading.Close()
	pinned := b.copies(oldPair)
	next := vacation()
	next.Text = "Отпуск теперь согласует директор."
	b.write(next)

	// Act
	before := b.search(reading, "отпуск")
	for _, directory := range pinned {
		if err = os.RemoveAll(directory); err != nil {
			t.Fatal(err)
		}
	}
	found, err := reading.Search(t.Context(), "отпуск", 3)

	// Assert
	if !slices.ContainsFunc(before, func(c string) bool { return strings.Contains(c, "руководителем") }) {
		t.Fatalf("pinned read %q", before)
	}
	if !errors.Is(err, ragy.ErrUnavailable) || len(found.Documents()) != 0 {
		t.Fatalf("lost record: %v, %q", err, contents(found.Documents()))
	}
	b.sees("staff", "отпуск", "директор", true)
}

func TestFailedEncoderHasNoFallback(t *testing.T) {
	// Arrange
	b := newBench(t, vacation())
	b.switchToNew()
	failure := errors.New("offline")
	b.new.set(func(context.Context, dense.Request) error { return failure }, nil)
	reading, err := b.host.Open(t.Context(), "staff")
	if err != nil {
		t.Fatal(err)
	}
	defer reading.Close()
	calls := b.old.called()

	// Act
	found, err := reading.Search(t.Context(), "отпуск", 3)

	// Assert
	if !errors.Is(err, failure) || len(found.Documents()) != 0 || b.old.called() != calls {
		t.Fatalf("error %v, %d documents, old calls %d", err, len(found.Documents()), b.old.called()-calls)
	}
}

func TestReaderGetsOnlyItsGroup(t *testing.T) {
	// Arrange
	private := document{Key: "bonus", Text: "Премия за отпуск составляет оклад.", Group: "finance"}
	b := newBench(t, vacation(), private)

	// Act and assert
	b.sees("staff", "премия отпуск", "Премия", false)
	b.sees("finance", "премия отпуск", "Премия", true)
	if _, err := b.host.Open(t.Context(), ""); !errors.Is(err, ragy.ErrInvalidArgument) {
		t.Fatalf("empty group: %v", err)
	}
	if _, err := b.host.pairs[oldPair].retrieve(
		t.Context(), access.Binding{}, dense.Embedding{Space: oldSpace(), Vector: make([]float32, 768)}, 3,
	); err == nil {
		t.Fatal("a read without a binding was served")
	}
}
