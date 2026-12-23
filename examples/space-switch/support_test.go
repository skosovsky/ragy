//go:build darwin || linux

package spaceswitch

import (
	"context"
	"hash/fnv"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode"

	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
)

const (
	oldPair = "words"
	newPair = "trigrams"
)

func oldSpace() dense.Space {
	return dense.Space{
		Model: "fixture-words", ModelRevision: "unobserved", Configuration: "paragraphs/v1",
		VectorSpace: "fixture-words", Dimension: 768, Metric: embedding.Cosine,
	}
}

func newSpace() dense.Space {
	return dense.Space{
		Model: "fixture-trigrams", ModelRevision: "2", Configuration: "paragraphs/v1",
		VectorSpace: "fixture-trigrams", Dimension: 768, Metric: embedding.Cosine,
	}
}

// fixtureEncoder counts features of a text. It is deterministic and has no network.
type fixtureEncoder struct {
	space    dense.Space
	features func(string) []string
	billed   bool

	mu    sync.Mutex
	calls int
	// before may fail or delay a call, change may damage its result.
	before func(context.Context, dense.Request) error
	change func(dense.Request, *dense.Result)
}

func (f *fixtureEncoder) Space() dense.Space { return f.space }

func (f *fixtureEncoder) Embed(ctx context.Context, request dense.Request) (dense.Result, error) {
	f.mu.Lock()
	f.calls++
	before, change := f.before, f.change
	f.mu.Unlock()
	if before != nil {
		if err := before(ctx, request); err != nil {
			return dense.Result{}, err
		}
	}
	var out dense.Result
	for _, text := range request.Inputs {
		vector := make([]float32, f.space.Dimension)
		for _, feature := range f.features(text) {
			hash := fnv.New32a()
			_, _ = hash.Write([]byte(feature))
			vector[int(hash.Sum32())%len(vector)]++
		}
		out.Embeddings = append(out.Embeddings, dense.Embedding{Space: f.space, Vector: vector})
		out.Usage.InputTokens += int64(len(words(text)))
	}
	// The old fixture hides its counter like a provider without usage. Neither knows the bill.
	if out.Usage.InputTokensKnown = f.billed; !f.billed {
		out.Usage.InputTokens = 0
	}
	if change != nil {
		change(request, &out)
	}
	return out, ctx.Err()
}

func (f *fixtureEncoder) set(
	before func(context.Context, dense.Request) error, change func(dense.Request, *dense.Result),
) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.before, f.change = before, change
}

func (f *fixtureEncoder) called() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls
}

func words(text string) []string {
	return strings.FieldsFunc(strings.ToLower(text), func(r rune) bool { return !unicode.IsLetter(r) })
}

func trigrams(text string) []string {
	var out []string
	for _, word := range words(text) {
		runes := []rune("^" + word + "$")
		for i := range len(runes) - 2 {
			out = append(out, string(runes[i:i+3]))
		}
	}
	return out
}

func generous() limits {
	return limits{
		MinRecall:       0.8,
		MaxIndexEntries: 1000,
		MaxP95:          500 * time.Millisecond,
		MaxCatchUp:      time.Minute,
		MaxSwitch:       5 * time.Second,
		MaxIndexGrowth:  3,
		MaxInputTokens:  20_000,
	}
}

type bench struct {
	t        *testing.T
	root     string
	old, new *fixtureEncoder
	limits   limits
	host     *host
}

func newBench(t *testing.T, documents ...document) *bench {
	t.Helper()
	return small(t, generous().MaxIndexEntries, documents...)
}

func (b *bench) encoders() map[string]dense.Embedder {
	return map[string]dense.Embedder{oldPair: b.old, newPair: b.new}
}

func (b *bench) open() {
	b.t.Helper()
	opened, err := openHost(b.root, oldPair, b.encoders(), b.limits)
	if err != nil {
		b.t.Fatal(err)
	}
	b.host = opened
}

func (b *bench) reopen() {
	b.t.Helper()
	if err := b.host.Close(); err != nil {
		b.t.Fatal(err)
	}
	b.open()
}

func (b *bench) write(d document) {
	b.t.Helper()
	if err := b.host.Write(b.t.Context(), d); err != nil {
		b.t.Fatal(err)
	}
}

func (b *bench) catchUp(name string) {
	b.t.Helper()
	if err := b.host.CatchUp(b.t.Context(), name); err != nil {
		b.t.Fatal(err)
	}
}

// restored copies the host, restores the copy elsewhere and returns its receipt.
func (b *bench) restored() receipt {
	b.t.Helper()
	proof, err := b.restore(b.copied())
	if err != nil {
		b.t.Fatal(err)
	}
	return proof
}

func (b *bench) copied() string {
	b.t.Helper()
	directory := filepath.Join(b.t.TempDir(), "copy")
	if err := b.host.Copy(b.t.Context(), directory); err != nil {
		b.t.Fatal(err)
	}
	return directory
}

func (b *bench) restore(directory string) (receipt, error) {
	b.t.Helper()
	return restoreCopy(b.t.Context(), directory, filepath.Join(b.t.TempDir(), "trial"), b.encoders(), b.limits,
		func(ctx context.Context, h *host) error { return h.Verify(ctx, h.Selected().Active) })
}

// asked are questions about documents that exist in every bench of this file.
func asked() []question {
	return []question{{"кто согласует отпуск", "staff", "vacation", "Отпуск согласуют с руководителем"}}
}

func (b *bench) approve(about []question) approval {
	b.t.Helper()
	allowed, err := b.host.Approve(b.t.Context(), newPair, b.restored(), about)
	if err != nil {
		b.t.Fatal(err)
	}
	return allowed
}

// switchToNew does every step of the move.
func (b *bench) switchToNew(about ...question) {
	b.t.Helper()
	b.catchUp(newPair)
	if len(about) == 0 {
		about = asked()
	}
	if err := b.host.Switch(b.t.Context(), b.approve(about)); err != nil {
		b.t.Fatal(err)
	}
	b.active(newPair)
}

func (b *bench) active(name string) {
	b.t.Helper()
	if got := b.host.Selected().Active; got != name {
		b.t.Fatalf("active pair %q, want %q", got, name)
	}
}

// find opens a new read and returns the paragraphs that the group gets.
func (b *bench) find(group, text string) []string {
	b.t.Helper()
	reading, err := b.host.Open(b.t.Context(), group)
	if err != nil {
		b.t.Fatal(err)
	}
	defer reading.Close()
	return b.search(reading, text)
}

func (b *bench) search(reading *session, text string) []string {
	b.t.Helper()
	found, err := reading.Search(b.t.Context(), text, min(10, b.limits.MaxIndexEntries))
	if err != nil {
		b.t.Fatal(err)
	}
	return contents(found.Documents())
}

func (b *bench) sees(group, text, part string, want bool) {
	b.t.Helper()
	found := b.find(group, text)
	if got := slices.ContainsFunc(found, func(c string) bool { return strings.Contains(c, part) }); got != want {
		b.t.Fatalf("%s sees %q: %v, want %v in %q", group, part, got, want, found)
	}
}

// copies lists the physical copies in the index of a pair.
func (b *bench) copies(name string) []string {
	b.t.Helper()
	root := b.host.pairs[name].indexRoot
	entries, err := os.ReadDir(root)
	if err != nil {
		b.t.Fatal(err)
	}
	var out []string
	for _, e := range entries {
		if e.IsDir() {
			out = append(out, filepath.Join(root, e.Name()))
		}
	}
	return out
}

// small limits the index.
func small(t *testing.T, entries int, documents ...document) *bench {
	t.Helper()
	b := &bench{
		t: t, root: filepath.Join(t.TempDir(), "host"), limits: generous(),
		old: &fixtureEncoder{space: oldSpace(), features: words},
		new: &fixtureEncoder{space: newSpace(), features: trigrams, billed: true},
	}
	b.limits.MaxIndexEntries = entries
	// The deadline of a switch is not the subject of most tests, and the machine may be busy.
	b.limits.MaxSwitch = time.Minute
	b.open()
	t.Cleanup(func() { _ = b.host.Close() })
	for _, d := range documents {
		b.write(d)
	}
	return b
}
