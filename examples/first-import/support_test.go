//go:build darwin || linux

package firstimport

import (
	"context"
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/dense/persistent"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lifecycle"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

var errLost = errors.New("lost response")

// memoryFeed is a source whose texts a test can change. It counts the reads.
type memoryFeed struct {
	texts  map[string]string
	fail   map[string]error
	reads  map[string]int
	onRead func()
}

func newMemoryFeed(texts map[string]string) *memoryFeed {
	return &memoryFeed{texts: texts, fail: map[string]error{}, reads: map[string]int{}}
}

func (*memoryFeed) Name() string { return "docs" }

func (f *memoryFeed) List(ctx context.Context) ([]string, error) {
	var keys []string
	for key := range f.texts {
		keys = append(keys, key)
	}
	return keys, ctx.Err()
}

func (f *memoryFeed) Read(ctx context.Context, key string) ([]byte, error) {
	f.reads[key]++
	if f.onRead != nil {
		f.onRead()
	}
	if err := errors.Join(ctx.Err(), f.fail[key]); err != nil {
		return nil, err
	}
	return []byte(f.texts[key]), nil
}

// The wrappers fail one step after or before the real one.
type faultyTarget struct {
	stagePort

	before, after func() error
	inspect       error
	stages        int
	inspections   int
}

func (p *faultyTarget) Stage(
	ctx context.Context, request lifecycle.StageRequest, records []record,
) (lifecycle.StageResult, error) {
	p.stages++
	if p.before != nil {
		if err := p.before(); err != nil {
			return lifecycle.StageResult{}, err
		}
	}
	result, err := p.stagePort.Stage(ctx, request, records)
	if err == nil && p.after != nil {
		if err = p.after(); err != nil {
			return lifecycle.StageResult{}, err
		}
	}
	return result, err
}

func (p *faultyTarget) Inspect(ctx context.Context, request lifecycle.StageRequest) (lifecycle.StageResult, error) {
	p.inspections++
	if p.inspect != nil {
		return lifecycle.StageResult{}, p.inspect
	}
	return p.stagePort.Inspect(ctx, request)
}

type faultyLedger struct {
	lifecycle.Store

	onLoad func()
	before error
	after  func(lifecycle.Snapshot) error
}

func (l *faultyLedger) Load(ctx context.Context, namespace string) (lifecycle.Snapshot, error) {
	if l.onLoad != nil {
		l.onLoad()
	}
	return l.Store.Load(ctx, namespace)
}

func (l *faultyLedger) CompareSwap(
	ctx context.Context, generation uint64, next lifecycle.Snapshot,
) (lifecycle.Snapshot, error) {
	if l.before != nil {
		return lifecycle.Snapshot{}, l.before
	}
	saved, err := l.Store.CompareSwap(ctx, generation, next)
	if err == nil && l.after != nil {
		if err = l.after(saved); err != nil {
			return lifecycle.Snapshot{}, err
		}
	}
	return saved, err
}

type faultyProgress struct {
	progressStore

	before func(traversal) error
}

func (p *faultyProgress) Save(ctx context.Context, state traversal) error {
	if p.before != nil {
		if err := p.before(state); err != nil {
			return err
		}
	}
	return p.progressStore.Save(ctx, state)
}

// bench is one host over a temporary directory. reopen drops every open object.
type bench struct {
	t        *testing.T
	root     string
	feed     feed
	rights   map[string]documentAccess
	storage  *storage
	importer *importer
	target   *faultyTarget
	ledger   *faultyLedger
	progress *faultyProgress
	page     int
}

func newBench(t *testing.T, from feed) *bench {
	t.Helper()
	b := &bench{t: t, root: t.TempDir(), feed: from, page: 2, rights: map[string]documentAccess{}}
	b.open()
	t.Cleanup(func() { _ = b.storage.Close() })
	return b
}

func (b *bench) open() {
	b.t.Helper()
	opened, err := openStorage(b.root, b.feed.Name())
	if err != nil {
		b.t.Fatal(err)
	}
	b.storage = opened
	b.target = &faultyTarget{stagePort: opened.Target}
	b.ledger = &faultyLedger{Store: opened.Ledger}
	b.progress = &faultyProgress{progressStore: opened.Progress}
	opened.Target, opened.Ledger, opened.Progress = b.target, b.ledger, b.progress
	b.importer, err = newImporter(b.feed, b.policy, opened, b.page)
	if err != nil {
		b.t.Fatal(err)
	}
}

func (b *bench) reopen() {
	b.t.Helper()
	if err := b.storage.Close(); err != nil {
		b.t.Fatal(err)
	}
	b.open()
}

func staff() documentAccess { return documentAccess{Organization: "org-a", Group: "staff"} }

// policy admits every document to staff until a test names another right.
func (b *bench) policy(_ context.Context, key string) (documentAccess, error) {
	rights, named := b.rights[key]
	if !named {
		return staff(), nil
	}
	if rights == (documentAccess{}) {
		return documentAccess{}, errForbidden
	}
	return rights, nil
}

// pass runs pages until the pass ends or the page stays open.
func (b *bench) pass() traversal {
	b.t.Helper()
	for range 20 {
		state, err := b.importer.Step(b.t.Context())
		if err != nil {
			b.t.Fatal(err)
		}
		if state.Done || len(state.Page) > 0 {
			return state
		}
	}
	b.t.Fatal("the pass does not end")
	return traversal{}
}

func (b *bench) snapshot() lifecycle.Snapshot {
	b.t.Helper()
	snapshot, err := b.ledger.Store.Load(b.t.Context(), b.feed.Name())
	if err != nil {
		b.t.Fatal(err)
	}
	return snapshot
}

// active maps a source to its published manifest.
func (b *bench) active() map[string]lifecycle.Manifest {
	b.t.Helper()
	snapshot, out := b.snapshot(), map[string]lifecycle.Manifest{}
	for _, publication := range snapshot.Publications {
		for _, manifest := range snapshot.Manifests {
			if manifest.ID == publication.Manifest {
				out[publication.Source] = manifest
			}
		}
	}
	return out
}

func (b *bench) sources() []string {
	b.t.Helper()
	var out []string
	for key := range b.active() {
		out = append(out, key)
	}
	slices.Sort(out)
	return out
}

func (b *bench) capture() access.Publication {
	b.t.Helper()
	publication, err := lifecycle.CapturePublication(
		b.t.Context(), b.ledger.Store, b.feed.Name(), []string{indexTarget})
	if err != nil {
		b.t.Fatal(err)
	}
	return publication
}

// search returns the texts that the organization finds in the given publication.
func (b *bench) search(publication access.Publication, organization string) []string {
	b.t.Helper()
	found, err := b.storage.index.Retrieve(b.t.Context(), retrieval.Query[persistent.Intent]{
		Read: readBinding(b.t, b.storage.index.Schema(), publication, organization),
		Intent: persistent.Intent{
			Embedding: dense.Embedding{Space: b.storage.index.QueryCapabilities().Space, Vector: []float32{1, 0}},
		},
		Options: retrieval.RetrieveOptions{TopK: 10},
	})
	if err != nil {
		b.t.Fatal(err)
	}
	var out []string
	for _, document := range found.Documents() {
		out = append(out, document.Content)
	}
	slices.Sort(out)
	return out
}

func readBinding(
	t *testing.T, schema filter.Schema, publication access.Publication, organization string,
) access.Binding {
	t.Helper()
	owner, err := schema.StringField("organization")
	if err != nil {
		t.Fatal(err)
	}
	builder, err := filter.NewBuilder(schema)
	if err != nil {
		t.Fatal(err)
	}
	mandatory, err := filter.Eq(builder, owner, organization).Build()
	if err != nil {
		t.Fatal(err)
	}
	now := time.Unix(100, 0)
	read, err := access.Scoped(access.ScopedConfig{
		Snapshot: access.Snapshot{
			Identity: "reader/" + organization, PolicyEpoch: 1, IssuedAt: now, ExpiresAt: now.Add(time.Hour),
		},
		Schema: schema, Mandatory: mandatory, Publication: publication,
		Authority: access.AuthorityFunc(func(context.Context, access.Snapshot) error { return nil }),
		Now:       func() time.Time { return now },
	})
	if err != nil {
		t.Fatal(err)
	}
	return read
}

// original reads the retained bytes behind one published manifest.
func (b *bench) original(manifest lifecycle.Manifest, organization string) ([]byte, []source.Reference, error) {
	b.t.Helper()
	ref := manifest.Targets[0].Artifacts[0].Supports[0]
	publication, err := access.PinPublication("originals", []access.TargetRevision{{
		Target: "originals", Namespace: ref.Namespace, Source: ref.Source, Revision: ref.Revision,
		Transformation: ref.Transformation, AccessFingerprint: ref.AccessFingerprint,
	}})
	if err != nil {
		b.t.Fatal(err)
	}
	var loaded []source.Reference
	b.storage.Originals.onLoad = func(ref source.Reference) { loaded = append(loaded, ref) }
	data, err := b.storage.Originals.read(
		b.t.Context(), readBinding(b.t, b.storage.index.Schema(), publication, organization), ref)
	return data, loaded, err
}

func onlyEntry(t *testing.T, state traversal, key string) entry {
	t.Helper()
	for _, e := range state.Page {
		if e.Key == key {
			return e
		}
	}
	t.Fatalf("no entry %s in %+v", key, state)
	return entry{}
}
