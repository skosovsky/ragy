//go:build darwin || linux

package firstimport

import (
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/lifecycle"
	"github.com/skosovsky/ragy/source"
)

func TestImportSavesTheOriginalBeforeReuseCheck(t *testing.T) {
	// Arrange. The first ledger read after the source read is a part of the reuse check.
	from := newMemoryFeed(map[string]string{"a.md": "alpha"})
	b := newBench(t, from)
	var saved []string
	b.ledger.onLoad = func() {
		if saved != nil || from.reads["a.md"] == 0 {
			return
		}
		saved = []string{}
		_ = filepath.WalkDir(b.root, func(path string, _ os.DirEntry, _ error) error {
			data, _ := os.ReadFile(path)
			for _, part := range []string{"alpha", revisionOf([]byte("alpha")), pipeline, "org-a", "staff"} {
				if strings.Contains(path, "originals") && strings.Contains(string(data), part) &&
					!slices.Contains(saved, part) {
					saved = append(saved, part)
				}
			}
			return nil
		})
	}
	// Act.
	state := b.pass()
	// Assert: bytes, revision, transformation and rights were there first.
	if len(saved) != 5 {
		t.Fatal(saved)
	}
	manifest := b.active()["a.md"]
	if !state.Done || manifest.State != lifecycle.Published ||
		manifest.Identity.Revision != revisionOf([]byte("alpha")) {
		t.Fatalf("%+v %+v", state, manifest)
	}
	if got := b.search(b.capture(), "org-a"); !slices.Equal(got, []string{"alpha"}) {
		t.Fatal(got)
	}
	if got := b.search(b.capture(), "org-b"); len(got) != 0 {
		t.Fatal("foreign organization reads", got)
	}
}

func TestProblemsAreHeldAndNothingIsPublished(t *testing.T) {
	for name, test := range map[string]struct {
		prepare func(*memoryFeed, *bench)
		reason  string
		reads   int
	}{
		"no right":  {func(_ *memoryFeed, b *bench) { b.rights["b.md"] = documentAccess{} }, "forbidden", 0},
		"bad path":  {func(f *memoryFeed, _ *bench) { f.fail["b.md"] = errForbidden }, "forbidden", 1},
		"too large": {func(f *memoryFeed, _ *bench) { f.fail["b.md"] = errLimit }, "too_large", 1},
		"timeout":   {func(f *memoryFeed, _ *bench) { f.fail["b.md"] = errTimeout }, "timeout", 1},
		"missing":   {func(f *memoryFeed, _ *bench) { f.fail["b.md"] = errMissing }, "missing", 1},
		"unknown":   {func(f *memoryFeed, _ *bench) { f.fail["b.md"] = errors.New("https://host/private") }, "failed", 1},
		"not text":  {func(f *memoryFeed, _ *bench) { f.texts["b.md"] = "\xff" }, "unreadable", 1},
		"empty":     {func(f *memoryFeed, _ *bench) { f.texts["b.md"] = "" }, "unreadable", 1},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange. Three documents, the second one has the problem.
			from := newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta", "c.md": "gamma"})
			b := newBench(t, from)
			test.prepare(from, b)
			// Act.
			state := b.pass()
			// Assert: its neighbor is published, the next page is not opened.
			held := onlyEntry(t, state, "b.md")
			if held.State != entryHeld || held.Reason != test.reason || state.Cursor != "" || state.Done {
				t.Fatalf("%+v", state)
			}
			if got := b.sources(); !slices.Equal(got, []string{"a.md"}) || from.reads["b.md"] != test.reads {
				t.Fatal(got, from.reads)
			}
			// A repeat after a restart holds it again without a new publication.
			b.reopen()
			state = b.pass()
			if onlyEntry(t, state, "b.md").State != entryHeld || len(b.snapshot().Manifests) != 1 ||
				from.reads["c.md"] != 0 {
				t.Fatalf("%+v", state)
			}
		})
	}
}

func TestIndexLimitIsCheckedBeforeTheLedger(t *testing.T) {
	// Arrange. Control characters take the most space in the index record.
	b := newBench(t, newMemoryFeed(map[string]string{
		"a.md": strings.Repeat("\x01", maxDocumentBytes), "b.md": strings.Repeat("a", maxDocumentBytes+1),
	}))
	// Act.
	state := b.pass()
	// Assert.
	if e := onlyEntry(t, state, "b.md"); e.Reason != "too_large" || e.Operation != nil {
		t.Fatalf("%+v", e)
	}
	if got := b.sources(); !slices.Equal(got, []string{"a.md"}) || len(b.snapshot().Manifests) != 1 {
		t.Fatal(got)
	}
}

func TestIndexLimitCoversTheKeyAndRights(t *testing.T) {
	// Arrange. JSON writes every byte of these keys and texts as six.
	largest := maxNameBytes - len("docs") - len(staff().Organization) - len(staff().Group)
	fits, long := strings.Repeat("&", largest), strings.Repeat("&", largest)+"a"
	b := newBench(t, newMemoryFeed(map[string]string{
		fits: strings.Repeat("\x01", maxDocumentBytes), long: "alpha",
	}))
	// Act.
	state := b.pass()
	b.reopen()
	err := b.importer.Exclude(t.Context(), long)
	// Assert.
	if e := onlyEntry(t, state, long); e.Reason != "too_large" || e.Operation != nil || err != nil {
		t.Fatal(e.Reason, err)
	}
	if done := b.pass(); !done.Done || !slices.Equal(b.sources(), []string{fits}) || len(b.snapshot().Manifests) != 1 {
		t.Fatal(done.Done, len(b.sources()))
	}
}

func TestDroppedOperationLeavesThePage(t *testing.T) {
	// Arrange. An operation is held as unknown, then the rights change and reading fails too.
	from := newMemoryFeed(map[string]string{"a.md": "alpha"})
	b := newBench(t, from)
	b.target.before = func() error { return errLost }
	b.pass()
	b.rights["a.md"] = documentAccess{"org-b", "staff"}
	from.fail["a.md"] = lifecycle.ErrOutcomeUnknown
	// Act.
	b.pass()
	b.reopen()
	state, err := b.progress.Load(t.Context())
	// Assert.
	if e := onlyEntry(t, state, "a.md"); err != nil || e.Operation != nil || e.State != entryHeld {
		t.Fatalf("%+v %v", e, err)
	}
}

func TestCursorMovesAfterTheCauseIsGone(t *testing.T) {
	// Arrange.
	from := newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta", "c.md": "gamma"})
	from.fail["b.md"] = errTimeout
	b := newBench(t, from)
	b.pass()
	delete(from.fail, "b.md")
	// Act.
	state := b.pass()
	// Assert: the published neighbor is not read again.
	if !state.Done || !slices.Equal(b.sources(), []string{"a.md", "b.md", "c.md"}) || from.reads["a.md"] != 1 {
		t.Fatalf("%+v %v", state, from.reads)
	}
}

func TestOnlyAConfirmedDecisionPassesAHeldEntry(t *testing.T) {
	// Arrange.
	from := newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta", "c.md": "gamma"})
	from.fail["b.md"] = errLimit
	b := newBench(t, from)
	b.pass()
	// Act: only the held entry of the open page can be excluded.
	publishedErr := b.importer.Exclude(t.Context(), "a.md")
	otherErr := b.importer.Exclude(t.Context(), "c.md")
	if err := b.importer.Exclude(t.Context(), "b.md"); err != nil {
		t.Fatal(err)
	}
	b.reopen()
	state := b.pass()
	// Assert.
	if !errors.Is(publishedErr, errDecision) || !errors.Is(otherErr, errDecision) {
		t.Fatal(publishedErr, otherErr)
	}
	if !state.Done || !slices.Equal(b.sources(), []string{"a.md", "c.md"}) || from.reads["b.md"] != 1 {
		t.Fatalf("%+v %v", state, b.sources())
	}
}

func TestReusedAndUnstagedEntriesCannotBeExcluded(t *testing.T) {
	// Arrange. The second pass skips one document and loses the outcome of the other.
	from := newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta"})
	b := newBench(t, from)
	b.pass()
	from.texts["b.md"] = "beta 2"
	b.target.before = func() error { return errLost }
	state := b.pass()
	if a, held := onlyEntry(t, state, "a.md"), onlyEntry(t, state, "b.md"); a.State != entryReused ||
		held.Reason != reasonUnknown {
		t.Fatalf("%+v", state)
	}
	// Act.
	reusedErr := b.importer.Exclude(t.Context(), "a.md")
	unknownErr := b.importer.Exclude(t.Context(), "b.md")
	// Assert.
	if !errors.Is(reusedErr, errDecision) || !errors.Is(unknownErr, errDecision) {
		t.Fatal(reusedErr, unknownErr)
	}
}

func TestUnknownOutcomeOutlivesLaterRefusals(t *testing.T) {
	for name, change := range map[string]func(*testing.T, *bench){
		"rights revoked":   func(_ *testing.T, b *bench) { b.rights["a.md"] = documentAccess{} },
		"damaged original": damageOriginal,
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange. The response of Stage is lost and the index does not answer.
			b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
			b.target.after = func() error { return errLost }
			b.pass()
			b.target.inspect = errLost
			change(t, b)
			// Act.
			state := b.pass()
			unknownErr := b.importer.Exclude(t.Context(), "a.md")
			// Assert: the ledger decides, whatever refuses the document now.
			if e := onlyEntry(t, state, "a.md"); e.Reason != reasonUnknown || !errors.Is(unknownErr, errDecision) {
				t.Fatalf("%+v %v", e, unknownErr)
			}
			// Once the index answers, the refusal has its own reason and can be passed.
			b.target.inspect = nil
			state = b.pass()
			if e := onlyEntry(t, state, "a.md"); e.State != entryHeld || e.Reason == reasonUnknown {
				t.Fatalf("%+v", e)
			}
			if err := b.importer.Exclude(t.Context(), "a.md"); err != nil || len(b.sources()) != 0 {
				t.Fatal(err)
			}
			if done := b.pass(); !done.Done {
				t.Fatalf("%+v", done)
			}
		})
	}
}

func TestExcludeDecidesAboutOneHeldEntry(t *testing.T) {
	// Arrange. One document has an unknown outcome, its neighbor cannot be read.
	from := newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta"})
	from.fail["b.md"] = errTimeout
	b := newBench(t, from)
	b.target.before, b.target.inspect = func() error { return errLost }, errLost
	b.pass()
	// Act.
	neighborErr := b.importer.Exclude(t.Context(), "b.md")
	if err := b.progress.Save(t.Context(), traversal{Pass: 1, Cursor: "", Done: false, Page: []entry{
		{Key: "c.md", State: entryPending, Reason: "", Operation: nil},
	}}); err != nil {
		t.Fatal(err)
	}
	pendingErr := b.importer.Exclude(t.Context(), "c.md")
	// Assert.
	if neighborErr != nil || !errors.Is(pendingErr, errDecision) {
		t.Fatal(neighborErr, pendingErr)
	}
}

func TestExcludePassesADocumentThatTheLedgerRefused(t *testing.T) {
	// Arrange. The ledger is full, so no operation begins, whatever the reason code says.
	from := newMemoryFeed(map[string]string{"a.md": "alpha"})
	b := newBench(t, from)
	b.ledger.before = lifecycle.ErrCapacity
	state := b.pass()
	if e := onlyEntry(t, state, "a.md"); e.State != entryHeld || len(b.snapshot().Manifests) != 0 {
		t.Fatalf("%+v", e)
	}
	// Act.
	err := b.importer.Exclude(t.Context(), "a.md")
	// Assert.
	if done := b.pass(); err != nil || !done.Done || len(b.sources()) != 0 {
		t.Fatal(err, done)
	}
}

func TestExcludeAsksTheLedger(t *testing.T) {
	// Arrange. The saved reason is wrong on purpose.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.target.before = func() error { return errLost }
	state := b.pass()
	state.Page[0].Reason, state.Page[0].Operation = "forbidden", nil
	if err := b.progress.Save(t.Context(), state); err != nil {
		t.Fatal(err)
	}
	// Act.
	err := b.importer.Exclude(t.Context(), "a.md")
	// Assert.
	if !errors.Is(err, errDecision) {
		t.Fatal(err)
	}
}

func TestDamagedTraversalStopsTheRun(t *testing.T) {
	saved := func(key string) operation {
		access := staff().fingerprint()
		return operation{
			ID: digest("docs", key, "1", pipeline, access, ""), Expected: "", Rights: staff(),
			Original: source.Reference{
				Namespace: "docs", Source: key, Revision: "1", Transformation: pipeline,
				AccessFingerprint: access, Artifact: "document", Representation: "text",
			},
		}
	}
	foreign, renamed, moved := saved("b.md"), saved("a.md"), saved("a.md")
	namespaced := saved("a.md")
	namespaced.Original.Namespace = "other"
	namespaced.ID = digest("other", "a.md", "1", pipeline, staff().fingerprint(), "")
	renamed.ID, moved.Rights.Organization = "other", "org-b"
	for name, strange := range map[string]entry{
		"unknown state":     {Key: "a.md", State: "ready", Reason: "", Operation: nil},
		"foreign operation": {Key: "a.md", State: entryHeld, Reason: "failed", Operation: &foreign},
		"other source":      {Key: "a.md", State: entryHeld, Reason: "failed", Operation: &namespaced},
		"no operation":      {Key: "a.md", State: entryDone, Reason: "", Operation: nil},
		"other ID":          {Key: "a.md", State: entryHeld, Reason: "failed", Operation: &renamed},
		"other rights":      {Key: "a.md", State: entryHeld, Reason: "failed", Operation: &moved},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta"}))
			state := traversal{Pass: 1, Cursor: "", Done: false, Page: []entry{strange}}
			if err := b.progress.Save(t.Context(), state); err != nil {
				t.Fatal(err)
			}
			// Act.
			_, err := b.importer.Step(t.Context())
			// Assert.
			if !errors.Is(err, ragy.ErrProtocol) || len(b.sources()) != 0 {
				t.Fatal(err)
			}
		})
	}
}

func TestOtherSourceNameLeavesTheRootUsable(t *testing.T) {
	// Arrange.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.pass()
	if err := b.storage.Close(); err != nil {
		t.Fatal(err)
	}
	// Act.
	other, err := openStorage(b.root, "other")
	if err != nil {
		t.Fatal(err)
	}
	_, loadErr := other.Progress.Load(t.Context())
	// Assert.
	if err = other.Close(); err != nil || !errors.Is(loadErr, ragy.ErrProtocol) {
		t.Fatal(err, loadErr)
	}
	b.open()
	if got := b.search(b.capture(), "org-a"); !slices.Equal(got, []string{"alpha"}) {
		t.Fatal(got)
	}
}

func TestOriginalFollowsItsOwnRights(t *testing.T) {
	// Arrange.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.rights["a.md"] = documentAccess{"org-b", "staff"}
	b.pass()
	manifest := b.active()["a.md"]
	// Act.
	own, _, err := b.original(manifest, "org-b")
	foreign, loaded, foreignErr := b.original(manifest, "org-a")
	// Assert.
	if err != nil || string(own) != "alpha" {
		t.Fatal(string(own), err)
	}
	if !errors.Is(foreignErr, ragy.ErrUnavailable) || foreign != nil || len(loaded) != 0 {
		t.Fatal(string(foreign), foreignErr)
	}
}

func TestOriginalWithChangedRightsIsNotDelivered(t *testing.T) {
	// Arrange. Only the readable rights of the description change, not the reference.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.pass()
	manifest := b.active()["a.md"]
	changed := savedOriginal{
		Reference: manifest.Targets[0].Artifacts[0].Supports[0], Access: documentAccess{"org-b", "staff"},
	}
	if err := b.storage.Originals.save(changed, []byte("alpha")); err != nil {
		t.Fatal(err)
	}
	// Act.
	got, loaded, err := b.original(manifest, "org-b")
	// Assert.
	if err == nil || got != nil || len(loaded) != 0 {
		t.Fatal(string(got), err)
	}
}

func TestUnknownOrPublishedOutcomeCannotBeExcluded(t *testing.T) {
	// Arrange. The publication is saved, its response is lost, then the right ends.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.ledger.after = func(s lifecycle.Snapshot) error {
		if len(s.Publications) > 0 {
			return errLost
		}
		return nil
	}
	state := b.pass()
	if e := onlyEntry(t, state, "a.md"); e.State != entryHeld || e.Reason != reasonUnknown {
		t.Fatalf("%+v", e)
	}
	// Act.
	unknownErr := b.importer.Exclude(t.Context(), "a.md")
	b.ledger.after = nil
	b.rights["a.md"] = documentAccess{}
	b.pass()
	publishedErr := b.importer.Exclude(t.Context(), "a.md")
	// Assert.
	if !errors.Is(unknownErr, errDecision) || !errors.Is(publishedErr, errDecision) {
		t.Fatal(unknownErr, publishedErr)
	}
}

func TestCancelStopsTheRunWithoutPublication(t *testing.T) {
	// Arrange.
	from := newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta"})
	b := newBench(t, from)
	ctx, cancel := context.WithCancel(t.Context())
	from.onRead = cancel
	// Act.
	_, err := b.importer.Step(ctx)
	// Assert: the entry is pending, not held, and the next document was not read.
	if !errors.Is(err, context.Canceled) || len(b.sources()) != 0 || from.reads["b.md"] != 0 {
		t.Fatal(err, b.sources(), from.reads)
	}
	b.reopen()
	state, err := b.progress.Load(t.Context())
	if err != nil || onlyEntry(t, state, "a.md").State != entryPending || state.Cursor != "" {
		t.Fatalf("%+v %v", state, err)
	}
}

func TestOversizedListOpensNoPage(t *testing.T) {
	// Arrange.
	s := newSite(t, map[string]http.HandlerFunc{"/": text("page")})
	b := newBench(t, s.feed("/1", "/2", "/3", "/4", "/5", "/6"))
	// Act.
	state, err := b.importer.Step(t.Context())
	// Assert.
	if !errors.Is(err, errLimit) || len(state.Page) != 0 || state.Done || len(b.sources()) != 0 {
		t.Fatalf("%+v %v", state, err)
	}
}

func TestRepeatedKeyIsRefused(t *testing.T) {
	// Arrange.
	s := newSite(t, map[string]http.HandlerFunc{"/": text("page")})
	b := newBench(t, s.feed("/1", "/1"))
	// Act.
	_, err := b.importer.Step(t.Context())
	// Assert.
	if !errors.Is(err, ragy.ErrInvalidArgument) || len(b.sources()) != 0 {
		t.Fatal(err)
	}
}

func TestKeyThatCannotBeSavedStopsThePass(t *testing.T) {
	for name, key := range map[string]string{"empty": "", "invalid UTF-8": "a\xff.md"} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			from := newMemoryFeed(map[string]string{key: "nameless", "b.md": "beta"})
			b := newBench(t, from)
			// Act.
			_, err := b.importer.Step(t.Context())
			b.reopen()
			state, loadErr := b.progress.Load(t.Context())
			// Assert.
			if !errors.Is(err, ragy.ErrInvalidArgument) || len(from.reads) != 0 || len(b.sources()) != 0 {
				t.Fatal(err, from.reads)
			}
			if loadErr != nil || state.Pass != 0 || len(state.Page) != 0 {
				t.Fatalf("%+v %v", state, loadErr)
			}
		})
	}
}

func TestNamesThatJSONWouldMergeAreRefused(t *testing.T) {
	// Arrange. JSON writes both organizations as the same replacement character.
	from := newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta"})
	b := newBench(t, from)
	b.rights["a.md"], b.rights["b.md"] = documentAccess{"org-\xfe", "staff"}, documentAccess{"org-a", ""}
	// Act.
	state := b.pass()
	unnamed, err := newImporter(newFolderFeed("docs\xff", nil, textLimits()), b.policy, b.storage, 2)
	// Assert.
	for _, key := range []string{"a.md", "b.md"} {
		if e := onlyEntry(t, state, key); e.State != entryHeld || e.Operation != nil || from.reads[key] != 0 {
			t.Fatalf("%+v", e)
		}
	}
	if !errors.Is(err, ragy.ErrInvalidArgument) || unnamed != nil {
		t.Fatal(err)
	}
}

func TestSecondImporterIsRefused(t *testing.T) {
	// Arrange.
	b := newBench(t, newMemoryFeed(nil))
	// Act.
	second, err := openStorage(b.root, "docs")
	// Assert.
	if !errors.Is(err, errBusy) || second != nil {
		t.Fatal(err)
	}
}

func TestRightsAreCheckedAgainBeforePublication(t *testing.T) {
	// Arrange. The right ends while the record is being staged.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.target.after = func() error { b.rights["a.md"] = documentAccess{}; return nil }
	// Act.
	state := b.pass()
	// Assert.
	held := onlyEntry(t, state, "a.md")
	if held.State != entryHeld || held.Reason != "forbidden" || len(b.sources()) != 0 {
		t.Fatalf("%+v %v", held, b.sources())
	}
	// A returned right finishes the same operation from the staged record.
	b.reopen()
	delete(b.rights, "a.md")
	b.pass()
	if got := b.active()["a.md"]; got.ID != held.Operation.ID || b.target.stages != 0 {
		t.Fatal(got.ID, held.Operation, b.target.stages)
	}
}

func TestRightsChangedDuringStageAreNotPublished(t *testing.T) {
	// Arrange. The document moves to another organization while its record is staged.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.target.after = func() error { b.rights["a.md"] = documentAccess{"org-b", "staff"}; return nil }
	// Act.
	state := b.pass()
	// Assert: nothing is published for the old rights, the repeat uses the new ones.
	if e := onlyEntry(t, state, "a.md"); e.State != entryHeld || e.Reason != "conflict" || len(b.sources()) != 0 {
		t.Fatalf("%+v", e)
	}
	b.pass()
	if a, other := b.search(b.capture(), "org-a"), b.search(b.capture(), "org-b"); len(a) != 0 || len(other) != 1 {
		t.Fatal(a, other)
	}
}

func TestChangedRightsReplaceAnUnpublishedOperation(t *testing.T) {
	// Arrange. The record is staged for staff, then the document moves to managers.
	b, first := stagedOperation(t)
	b.rights["a.md"] = documentAccess{Organization: "org-b", Group: "managers"}
	// Act.
	state := b.pass()
	// Assert: the old operation never becomes visible.
	if got := b.active()["a.md"]; !state.Done || got.ID == first.ID || len(b.snapshot().Manifests) != 2 {
		t.Fatal(got.ID, first)
	}
	if a, other := b.search(b.capture(), "org-a"), b.search(b.capture(), "org-b"); len(a) != 0 || len(other) != 1 {
		t.Fatal(a, other)
	}
}

func TestChangedPipelineReplacesAnUnpublishedOperation(t *testing.T) {
	// Arrange.
	b, first := stagedOperation(t)
	b.importer.pipeline = "whole-text/v2"
	// Act.
	state := b.pass()
	// Assert.
	got := b.active()["a.md"]
	if !state.Done || got.ID == first.ID || !strings.HasPrefix(got.Identity.Transformation, "whole-text/v2+") {
		t.Fatalf("%+v", got)
	}
}

func TestDamagedOriginalStopsTheRepeat(t *testing.T) {
	for name, damage := range map[string]func(*testing.T, *bench){
		"bytes":            damageOriginal,
		"lost description": loseDescription,
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			b, _ := stagedOperation(t)
			damage(t, b)
			// Act.
			state := b.pass()
			// Assert.
			if e := onlyEntry(t, state, "a.md"); e.State != entryHeld || e.Reason != "failed" || len(b.sources()) != 0 {
				t.Fatalf("%+v", e)
			}
		})
	}
}

func loseDescription(t *testing.T, b *bench) {
	t.Helper()
	paths, err := filepath.Glob(filepath.Join(b.root, "originals", "*.json"))
	if err != nil || len(paths) != 1 {
		t.Fatal(paths, err)
	}
	if err = os.Remove(paths[0]); err != nil {
		t.Fatal(err)
	}
}

func TestDamagedOriginalIsNotPlanned(t *testing.T) {
	// Arrange. The process stopped between saving the operation and Prepare.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	op, err := b.importer.admit(t.Context(), "a.md", staff())
	if err != nil {
		t.Fatal(err)
	}
	damageOriginal(t, b)
	// Act.
	err = b.importer.complete(t.Context(), *op)
	// Assert.
	if !errors.Is(err, ragy.ErrProtocol) || len(b.snapshot().Manifests) != 0 {
		t.Fatal(err)
	}
}

// stagedOperation restarts a host that has lost the response of Stage.
func stagedOperation(t *testing.T) (*bench, *operation) {
	t.Helper()
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.target.after = func() error { return errLost }
	first := onlyEntry(t, b.pass(), "a.md").Operation
	b.reopen()
	return b, first
}

func damageOriginal(t *testing.T, b *bench) {
	t.Helper()
	paths, err := filepath.Glob(filepath.Join(b.root, "originals", "*.data"))
	if err != nil || len(paths) != 1 {
		t.Fatal(paths, err)
	}
	write(t, filepath.Dir(paths[0]), filepath.Base(paths[0]), "omega")
}

func TestReuseIsSkippedOnlyWhenConfirmed(t *testing.T) {
	for name, test := range map[string]struct {
		change func(*bench, *memoryFeed)
		reason lifecycle.ReuseReason
	}{
		"same":           {func(*bench, *memoryFeed) {}, lifecycle.ReuseConfirmed},
		"text":           {func(_ *bench, f *memoryFeed) { f.texts["a.md"] = "alpha 2" }, lifecycle.ReuseChanged},
		"rights":         {func(b *bench, _ *memoryFeed) { b.rights["a.md"] = documentAccess{"org-a", "managers"} }, lifecycle.ReuseChanged},
		"transformation": {func(b *bench, _ *memoryFeed) { b.importer.pipeline = "whole-text/v2" }, lifecycle.ReuseChanged},
		"lost record": {func(b *bench, _ *memoryFeed) {
			b.t.Helper()
			if err := os.RemoveAll(recordPath(b.t, b, b.active()["a.md"].ID)); err != nil {
				b.t.Fatal(err)
			}
		}, lifecycle.ReuseIncomplete},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange. The first pass meets the reason absent.
			from := newMemoryFeed(map[string]string{"a.md": "alpha"})
			b := newBench(t, from)
			absent, err := b.importer.decide(t.Context(), "a.md", revisionOf([]byte("alpha")), staff())
			if err != nil || absent.Reason != lifecycle.ReuseAbsent || absent.CanSkip() {
				t.Fatal(absent, err)
			}
			b.pass()
			before := b.active()["a.md"].ID
			test.change(b, from)
			rights, _ := b.policy(t.Context(), "a.md")
			b.target.stages = 0
			// Act.
			decision, err := b.importer.decide(t.Context(), "a.md", revisionOf([]byte(from.texts["a.md"])), rights)
			state := b.pass()
			// Assert: every other reason gets a new readable publication.
			same := test.reason == lifecycle.ReuseConfirmed
			if err != nil || decision.Reason != test.reason || decision.CanSkip() != same || !state.Done ||
				state.Pass != 2 {
				t.Fatalf("%+v %v %+v", decision, err, state)
			}
			if (b.active()["a.md"].ID == before) != same || (b.target.stages == 0) != same {
				t.Fatal("wrong operation", b.target.stages)
			}
			if got := b.search(b.capture(), "org-a"); !slices.Equal(got, []string{from.texts["a.md"]}) {
				t.Fatal(got)
			}
		})
	}
}

func TestReuseComparesTheWholeTransformation(t *testing.T) {
	// Arrange. The old name starts with the new one.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.importer.pipeline = "whole-text/v1+ocr"
	b.pass()
	b.importer.pipeline = "whole-text/v1"
	// Act.
	decision, err := b.importer.decide(t.Context(), "a.md", revisionOf([]byte("alpha")), staff())
	// Assert.
	if err != nil || decision.Reason != lifecycle.ReuseChanged || decision.CanSkip() {
		t.Fatal(decision, err)
	}
}

func TestDamagedRecordIsNeitherSkippedNorReplaced(t *testing.T) {
	// Arrange. The record exists, but its bytes do not match the catalog.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.pass()
	path := recordPath(t, b, b.active()["a.md"].ID)
	files, err := filepath.Glob(filepath.Join(path, "*.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, file := range files {
		if filepath.Base(file) != "catalog.json" {
			write(t, path, filepath.Base(file), "{}")
		}
	}
	// Act.
	decision, err := b.importer.decide(t.Context(), "a.md", revisionOf([]byte("alpha")), staff())
	state := b.pass()
	// Assert.
	if !errors.Is(err, lifecycle.ErrOutcomeUnknown) || decision.CanSkip() {
		t.Fatal(decision, err)
	}
	if e := onlyEntry(
		t,
		state,
		"a.md",
	); e.State != entryHeld || e.Reason != reasonUnknown ||
		len(b.snapshot().Manifests) != 1 {
		t.Fatalf("%+v", e)
	}
	// No operation is open, so the host may go on. The publication stays.
	if err = b.importer.Exclude(t.Context(), "a.md"); err != nil || len(b.sources()) != 1 {
		t.Fatal(err)
	}
}

func TestReturnToAnOldTextIsANewOperation(t *testing.T) {
	// Arrange.
	from := newMemoryFeed(map[string]string{"a.md": "alpha"})
	b := newBench(t, from)
	b.pass()
	first := b.active()["a.md"]
	from.texts["a.md"] = "beta"
	b.pass()
	from.texts["a.md"] = "alpha"
	// Act.
	b.pass()
	// Assert: the revision is the same, the copy is another one and stays readable.
	last := b.active()["a.md"]
	if last.ID == first.ID || last.Identity.Revision != first.Identity.Revision || len(b.snapshot().Manifests) != 3 {
		t.Fatal(first.ID, last.ID)
	}
	if got := b.search(b.capture(), "org-a"); !slices.Equal(got, []string{"alpha"}) {
		t.Fatal(got)
	}
}

func TestChangedAddressKeepsTheFirstRevision(t *testing.T) {
	// Arrange. The server gives another text after the first pass.
	current := "tariff 10"
	s := newSite(t, map[string]http.HandlerFunc{"/tariff.md": func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(current))
	}})
	b := newBench(t, s.feed("/tariff.md"))
	key := s.server.URL + "/tariff.md"
	b.pass()
	r1, pinned := b.active()[key], b.capture()
	current = "tariff 20"
	b.pass()
	b.reopen()
	// Act.
	data, _, err := b.original(r1, "org-a")
	denied, loaded, deniedErr := b.original(r1, "org-b")
	// Assert: r1 comes from the saved bytes, r2 is the active one.
	if err != nil || string(data) != "tariff 10" || b.active()[key].ID == r1.ID {
		t.Fatal(string(data), err)
	}
	if !errors.Is(deniedErr, ragy.ErrUnavailable) || denied != nil || len(loaded) != 0 {
		t.Fatal("foreign organization loaded r1", string(denied), loaded, deniedErr)
	}
	if old, now := b.search(
		pinned,
		"org-a",
	), b.search(
		b.capture(),
		"org-a",
	); !slices.Equal(
		old,
		[]string{"tariff 10"},
	) ||
		!slices.Equal(now, []string{"tariff 20"}) {
		t.Fatal(old, now)
	}
}

func TestDamagedOriginalIsNotDelivered(t *testing.T) {
	// Arrange.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.pass()
	damageOriginal(t, b)
	// Act.
	data, _, err := b.original(b.active()["a.md"], "org-a")
	// Assert.
	if !errors.Is(err, ragy.ErrProtocol) || data != nil {
		t.Fatal(string(data), err)
	}
}

func recordPath(t *testing.T, b *bench, operationID string) string {
	t.Helper()
	path := filepath.Join(b.storage.indexRoot, recordKey(operationID))
	if _, err := os.Stat(path); err != nil {
		t.Fatal(err)
	}
	return path
}
