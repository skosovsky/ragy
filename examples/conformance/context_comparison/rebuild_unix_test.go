//go:build darwin || linux

package main

import (
	"context"
	"errors"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/chunking"
	"github.com/skosovsky/ragy/lexical"
	lexicalmanaged "github.com/skosovsky/ragy/lexical/managed"
	"github.com/skosovsky/ragy/lifecycle"
	"github.com/skosovsky/ragy/lifecycle/filestore"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

type record = lexicalmanaged.Record[chunkMeta]

var errMismatch = errors.New("rebuilt copy differs from the plan or the retained source")

// manual has a code line that the previous grammar took for a heading.
func manual() rentalDocument {
	return rentalDocument{
		ID:       "manual",
		Revision: "r1",
		Scope:    publicScope,
		Format:   formatMarkdown,
		Text:     "# Смена\n\n```sh\n# Открыть смену\nopen\n```\n\nПосле закрытия смену открыть нельзя.\n\n# Отчёт\n\nОтчёт уходит утром.\n",
	}
}

// previousChunks cuts the manual the way the previous grammar did.
func previousChunks(t *testing.T, h *host) []chunking.Chunk[struct{}] {
	t.Helper()
	text := h.store["manual"].text
	starts := []int{0, strings.Index(text, "# Открыть"), strings.Index(text, "# Отчёт"), len(text)}
	whole, err := source.OriginalText(h.store["manual"].location(source.ByteSpan{Start: 0, End: len(text)}), text)
	if err != nil {
		t.Fatal(err)
	}
	out := []chunking.Chunk[struct{}]{}
	for i, start := range starts[:3] {
		span := source.ByteSpan{Start: start, End: start + len(strings.TrimSpace(text[start:starts[i+1]]))}
		mapping, sliceErr := whole.Slice(span)
		if sliceErr != nil {
			t.Fatal(sliceErr)
		}
		out = append(out, chunking.Chunk[struct{}]{
			ID: "manual_" + strconv.Itoa(i), SourceID: "manual", Index: i, Total: len(starts) - 1,
			Content: mapping.Text(), InputSpan: span, SourceMapping: mapping,
		})
	}
	return out
}

// build plans one copy of the manual. Chunk offsets are valid only together with
// the transformation in their references.
func build(t *testing.T, h *host, previous, transformation string) (lifecycle.Manifest, []record) {
	t.Helper()
	docs, err := h.project("manual", chunking.OriginalIndexText[struct{}])
	if err != nil {
		t.Fatal(err)
	}
	stored := h.store["manual"]
	stored.reference.Transformation = transformation
	base := stored.reference
	manifest := lifecycle.Manifest{
		ID: "manual/" + transformation, Key: "manual/" + transformation, Payload: transformation + "-payload",
		ExpectedPublication: previous, State: lifecycle.Planned,
		Identity: lifecycle.Identity{
			Namespace: base.Namespace, Source: base.Source, Revision: base.Revision, Content: "sha-of-text",
			Transformation: transformation, Access: base.AccessFingerprint,
		},
	}
	target := lifecycle.Target{Name: sourceTarget, Required: true, State: lifecycle.TargetPending}
	var records []record
	for _, d := range docs {
		location := stored.location(d.SourceMapping.Fragments()[0].Location.Span)
		if d.SourceMapping, err = source.OriginalText(location, stored.text); err != nil {
			t.Fatal(err)
		}
		d.SourceSupports, d.Rank = nil, 0
		ref := base
		ref.Artifact = d.ID
		target.Artifacts = append(
			target.Artifacts,
			lifecycle.Artifact{Reference: ref, Supports: []source.Reference{ref}},
		)
		records = append(records, record{Reference: ref, Document: d})
	}
	manifest.Targets = []lifecycle.Target{target}
	return manifest, records
}

// reconcile compares a staged copy with the plan and the retained text: count,
// every range, its original bytes and every reference.
func reconcile(plan lifecycle.Manifest, stored retained, want []source.ByteSpan, staged []record) error {
	artifacts := plan.Targets[0].Artifacts
	if len(staged) != len(want) || len(artifacts) != len(want) {
		return errMismatch
	}
	original := stored.reference
	original.Transformation = plan.Identity.Transformation
	for i, r := range staged {
		fragments := r.Document.SourceMapping.Fragments()
		if len(fragments) != 1 || fragments[0].Location.Span != want[i] ||
			r.Document.Content != stored.text[want[i].Start:want[i].End] || r.Reference != artifacts[i].Reference {
			return errMismatch
		}
		for _, location := range r.Document.SourceLocations() {
			if location.Reference != original {
				return errMismatch
			}
		}
	}
	return nil
}

// stagingPort keeps what the target received, so the host reconciles the staged
// copy and not its own input.
type stagingPort struct {
	*lexicalmanaged.Adapter[chunkMeta]

	staged map[string][]record
}

func (p stagingPort) Stage(
	ctx context.Context,
	request lifecycle.StageRequest,
	records []record,
) (lifecycle.StageResult, error) {
	p.staged[request.Manifest.ID] = slices.Clone(records)
	return p.Adapter.Stage(ctx, request, records)
}

type rebuildFixture struct {
	host     *host
	store    lifecycle.Store
	port     stagingPort
	executor *lifecycle.Executor[[]record]
}

func newRebuildFixture(t *testing.T) rebuildFixture {
	t.Helper()
	h := testHost(t, manual())
	store, err := filestore.New(t.TempDir(), 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	adapter, err := lexicalmanaged.New(lexicalmanaged.Config[chunkMeta]{
		Namespace: "rental",
		Target:    sourceTarget,
		Store:     store,
		Schema:    h.schema,
		BM25: lexical.Config[chunkMeta]{
			SearchFields: []string{indexField},
		},
		CloneMeta:          cloneMeta,
		MaxCachedSnapshots: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	port := stagingPort{Adapter: adapter, staged: map[string][]record{}}
	executor, err := lifecycle.NewExecutor(lifecycle.ExecutorConfig[[]record]{
		Store:           store,
		Targets:         []lifecycle.Registration[[]record]{{Name: sourceTarget, Port: port}},
		ClonePayload:    func(r []record) ([]record, error) { return slices.Clone(r), nil },
		ValidatePayload: func(lifecycle.Manifest, []record) error { return nil },
	})
	if err != nil {
		t.Fatal(err)
	}
	return rebuildFixture{host: h, store: store, port: port, executor: executor}
}

// stageCopy writes a separate copy that readers cannot see yet.
func (f rebuildFixture) stageCopy(t *testing.T, plan lifecycle.Manifest, records []record) {
	t.Helper()
	if _, err := f.executor.Prepare(t.Context(), plan); err != nil {
		t.Fatal(err)
	}
	if _, err := f.executor.Stage(t.Context(), "rental", plan.ID, sourceTarget, records); err != nil {
		t.Fatal(err)
	}
}

func (f rebuildFixture) publish(t *testing.T, id string) {
	t.Helper()
	if _, err := f.executor.Publish(t.Context(), "rental", id); err != nil {
		t.Fatal(err)
	}
}

// search reads through the active publication and returns transformations found.
func (f rebuildFixture) search(t *testing.T, publication access.Publication) []string {
	t.Helper()
	read, err := f.host.bindTo(publication, member, allow)
	if err != nil {
		t.Fatal(err)
	}
	found, err := f.port.Retrieve(t.Context(), retrieval.Query[struct{}]{
		Read: read, Text: "закрытия открыть нельзя", Options: retrieval.RetrieveOptions{TopK: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	out := []string{}
	for _, d := range found.Documents() {
		out = append(out, d.SourceMapping.Fragments()[0].Location.Reference.Transformation)
	}
	return out
}

func (f rebuildFixture) capture(t *testing.T) access.Publication {
	t.Helper()
	publication, err := lifecycle.CapturePublication(t.Context(), f.store, "rental", []string{sourceTarget})
	if err != nil {
		t.Fatal(err)
	}
	return publication
}

func moveReference(change func(*source.Reference)) func(*testing.T, []record, string) []record {
	return func(t *testing.T, staged []record, text string) []record {
		t.Helper()
		location := staged[0].Document.SourceMapping.Fragments()[0].Location
		change(&location.Reference)
		mapping, err := source.OriginalText(location, text)
		if err != nil {
			t.Fatal(err)
		}
		staged[0].Document.SourceMapping = mapping
		return staged
	}
}

// damages breaks one property of a staged copy at a time.
func damages() map[string]func(*testing.T, []record, string) []record {
	return map[string]func(*testing.T, []record, string) []record{
		"count": func(_ *testing.T, staged []record, _ string) []record { return staged[:len(staged)-1] },
		"boundary": func(t *testing.T, staged []record, text string) []record {
			location := staged[0].Document.SourceMapping.Fragments()[0].Location
			location.Span.Start++
			mapping, err := source.OriginalText(location, text)
			if err != nil {
				t.Fatal(err)
			}
			staged[0].Document.SourceMapping = mapping
			return staged
		},
		"bytes": func(_ *testing.T, staged []record, _ string) []record {
			staged[0].Document.Content = strings.ToUpper(staged[0].Document.Content)
			return staged
		},
		"planned reference": func(_ *testing.T, staged []record, _ string) []record {
			staged[0].Reference.Artifact = "other"
			return staged
		},
		"foreign support": func(_ *testing.T, staged []record, _ string) []record {
			support := staged[0].Document.SourceMapping.Fragments()[0].Location
			support.Reference.Revision = "r0"
			staged[0].Document.SourceSupports = []source.Locator{support}
			return staged
		},
		"artifact":       moveReference(func(r *source.Reference) { r.Artifact = "other" }),
		"revision":       moveReference(func(r *source.Reference) { r.Revision = "r0" }),
		"access":         moveReference(func(r *source.Reference) { r.AccessFingerprint = "team-b" }),
		"transformation": moveReference(func(r *source.Reference) { r.Transformation = "sections-v1" }),
	}
}

func spansOf(chunks []chunking.Chunk[struct{}]) []source.ByteSpan {
	out := make([]source.ByteSpan, len(chunks))
	for i, c := range chunks {
		out[i] = c.InputSpan
	}
	return out
}

// New boundaries get a new Transformation, a separate copy, a reconciliation of
// count, boundaries and references, and only then a switch.
func TestBoundaryChangeSwitchesOnlyAfterReconciliation(t *testing.T) {
	// Arrange. The published copy has the boundaries of the previous grammar.
	f := newRebuildFixture(t)
	stored, current := f.host.store["manual"], f.host.chunks["manual"]
	f.host.chunks["manual"] = previousChunks(t, f.host)
	oldPlan, oldRecords := build(t, f.host, "", "sections-v1")
	oldSpans := spansOf(f.host.chunks["manual"])
	f.stageCopy(t, oldPlan, oldRecords)
	f.publish(t, oldPlan.ID)
	before := f.capture(t)
	f.host.chunks["manual"] = current
	plan, records := build(t, f.host, oldPlan.ID, "sections-v2")
	want := spansOf(current)
	if len(oldSpans) != 3 || len(want) != 2 {
		t.Fatalf("fixture boundaries: %v %v", oldSpans, want)
	}
	f.stageCopy(t, plan, records)
	// Act. The host does not publish a copy that differs.
	mismatches := map[string]error{
		"old offsets": reconcile(plan, stored, oldSpans, f.port.staged[plan.ID]),
		"old copy":    reconcile(plan, stored, want, f.port.staged[oldPlan.ID]),
	}
	for name, damage := range damages() {
		mismatches[name] = reconcile(plan, stored, want, damage(t, slices.Clone(f.port.staged[plan.ID]), stored.text))
	}
	// Assert. Readers stay on the old pair of index and offsets.
	for name, err := range mismatches {
		if !errors.Is(err, errMismatch) {
			t.Fatalf("%s: %v", name, err)
		}
	}
	if got := f.search(t, f.capture(t)); !slices.Equal(got, []string{"sections-v1"}) {
		t.Fatalf("readers moved to %v", got)
	}
	// Act.
	if err := reconcile(plan, stored, want, f.port.staged[plan.ID]); err != nil {
		t.Fatal(err)
	}
	f.publish(t, plan.ID)
	// Assert. A captured old pair keeps its own offsets.
	if got := f.search(t, f.capture(t)); !slices.Equal(got, []string{"sections-v2"}) {
		t.Fatalf("after switch: %v", got)
	}
	if got := f.search(t, before); !slices.Equal(got, []string{"sections-v1"}) {
		t.Fatalf("captured reader: %v", got)
	}
}
