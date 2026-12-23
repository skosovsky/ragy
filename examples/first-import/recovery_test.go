//go:build darwin || linux

package firstimport

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/skosovsky/ragy/lifecycle"
)

const (
	childVariable = "FIRST_IMPORT_CHILD"
	childExit     = 41
	afterStage    = "after stage"
	afterPublish  = "after publish"
	beforeCursor  = "before cursor"
)

// childJob describes a run that ends with [os.Exit] at the named point.
type childJob struct {
	Root   string   `json:"root"`
	Folder string   `json:"folder"`
	Point  string   `json:"point"`
	Pages  []string `json:"pages"`
}

func documents() map[string]string {
	return map[string]string{
		"a.md": "alpha", "b.md": "beta", "c.md": strings.Repeat("large ", 20), "d.md": "delta",
	}
}

// openJobFeed opens the same source in the child and in the restarted parent.
func openJobFeed(t *testing.T, job childJob) feed {
	t.Helper()
	if job.Folder == "" {
		return newWebFeed(localPages(job.Pages))
	}
	folder, closer, err := openFolder("docs", job.Folder, textLimits())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = closer.Close() })
	return folder
}

// runUntilDeath is the work of the child process.
func runUntilDeath(t *testing.T, encoded string) {
	t.Helper()
	var job childJob
	if err := json.Unmarshal([]byte(encoded), &job); err != nil {
		t.Fatal(err)
	}
	b := &bench{t: t, root: job.Root, feed: openJobFeed(t, job), page: 2, rights: map[string]documentAccess{}}
	b.open()
	switch job.Point {
	case afterStage:
		b.target.after = func() error { os.Exit(childExit); return nil }
	case afterPublish:
		b.ledger.after = func(s lifecycle.Snapshot) error {
			if len(s.Publications) > 0 {
				os.Exit(childExit)
			}
			return nil
		}
	case beforeCursor:
		b.progress.before = func(state traversal) error {
			if state.Cursor != "" {
				os.Exit(childExit)
			}
			return nil
		}
	}
	b.pass()
	t.Fatal("the point was not reached")
}

// crashCase is what the dead process leaves in the ledger.
type crashCase struct {
	published, manifests int
	unknown              bool
}

func TestRestartFinishesTheSameOperations(t *testing.T) {
	// The same test binary plays the process that dies.
	if encoded := os.Getenv(childVariable); encoded != "" {
		runUntilDeath(t, encoded)
	}
	for _, source := range []string{"folder", "web"} {
		for point, test := range map[string]crashCase{
			afterStage: {0, 1, true}, afterPublish: {1, 1, false}, beforeCursor: {2, 2, false},
		} {
			t.Run(source+" "+point, func(t *testing.T) { restart(t, source, point, test) })
		}
	}
}

func restart(t *testing.T, source, point string, test crashCase) {
	t.Helper()
	// Arrange. A real process dies at the point.
	job := childJob{Root: t.TempDir(), Folder: "", Point: point, Pages: nil}
	keys := serve(t, source, &job)
	die(t, job)
	b := newRestartedBench(t, job)
	crashed := b.snapshot()
	assertCrash(t, crashed, test)
	if state, err := b.progress.Load(t.Context()); err != nil || state.Cursor != "" || len(state.Page) != 2 {
		t.Fatalf("%+v %v", state, err)
	}
	// Act.
	state := b.pass()
	// Assert: one publication per admitted document, saved operations are kept.
	if got := b.sources(); !slices.Equal(got, []string{keys[0], keys[1], keys[3]}) {
		t.Fatal(got)
	}
	assertSameOperations(t, crashed, b.snapshot())
	if b.target.stages != 3-test.manifests || b.target.inspections == 0 && test.unknown {
		t.Fatal("staged again", b.target.stages, b.target.inspections)
	}
	if got := b.search(b.capture(), "org-a"); !slices.Equal(got, []string{"alpha", "beta", "delta"}) {
		t.Fatal(got)
	}
	// The large document holds the cursor on the second page.
	if e := onlyEntry(t, state, keys[2]); e.State != entryHeld || e.Reason != "too_large" || state.Cursor != keys[1] {
		t.Fatalf("%+v", state)
	}
}

func assertSameOperations(t *testing.T, crashed, after lifecycle.Snapshot) {
	t.Helper()
	if len(after.Manifests) != 3 || len(after.Publications) != 3 {
		t.Fatal(len(after.Manifests), len(after.Publications))
	}
	for i, manifest := range crashed.Manifests {
		if after.Manifests[i].ID != manifest.ID {
			t.Fatal("the operation changed")
		}
	}
}

func assertCrash(t *testing.T, crashed lifecycle.Snapshot, test crashCase) {
	t.Helper()
	if len(crashed.Publications) != test.published || len(crashed.Manifests) != test.manifests {
		t.Fatal(len(crashed.Publications), len(crashed.Manifests))
	}
	if got := crashed.Manifests[0].Targets[0].State == lifecycle.TargetUnknown; got != test.unknown {
		t.Fatal(crashed.Manifests[0].Targets[0].State)
	}
}

func serve(t *testing.T, source string, job *childJob) []string {
	t.Helper()
	names := []string{"a.md", "b.md", "c.md", "d.md"}
	if source == "folder" {
		job.Folder = t.TempDir()
		for name, content := range documents() {
			write(t, job.Folder, name, content)
		}
		return names
	}
	routes := map[string]http.HandlerFunc{}
	for name, content := range documents() {
		routes["/"+name] = text(content)
	}
	s := newSite(t, routes)
	for _, name := range names {
		job.Pages = append(job.Pages, s.server.URL+"/"+name)
	}
	return job.Pages
}

func die(t *testing.T, job childJob) {
	t.Helper()
	encoded, err := json.Marshal(job)
	if err != nil {
		t.Fatal(err)
	}
	child := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestRestartFinishesTheSameOperations$")
	child.Env = append(os.Environ(), childVariable+"="+string(encoded))
	output, err := child.CombinedOutput()
	var exit *exec.ExitError
	if !errors.As(err, &exit) || exit.ExitCode() != childExit {
		t.Fatalf("%v %s", err, output)
	}
}

func newRestartedBench(t *testing.T, job childJob) *bench {
	t.Helper()
	b := &bench{t: t, root: job.Root, feed: openJobFeed(t, job), page: 2, rights: map[string]documentAccess{}}
	b.open()
	t.Cleanup(func() { _ = b.storage.Close() })
	return b
}

func TestLostResponsesAreReconciled(t *testing.T) {
	for name, test := range map[string]struct {
		fail   func(*bench)
		stages int
	}{
		"stage did not happen": {func(b *bench) { b.target.before = func() error { return errLost } }, 1},
		"stage happened":       {func(b *bench) { b.target.after = func() error { return errLost } }, 0},
		"prepare saved": {func(b *bench) {
			b.ledger.after = func(s lifecycle.Snapshot) error { return lostWhen(s.Manifests[0].State == lifecycle.Planned) }
		}, 1},
		"confirmation saved": {func(b *bench) {
			b.ledger.after = func(s lifecycle.Snapshot) error { return lostWhen(s.Manifests[0].State == lifecycle.Ready) }
		}, 0},
		"publication saved": {func(b *bench) {
			b.ledger.after = func(s lifecycle.Snapshot) error { return lostWhen(len(s.Publications) > 0) }
		}, 0},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			from := newMemoryFeed(map[string]string{"a.md": "alpha"})
			b := newBench(t, from)
			test.fail(b)
			held := onlyEntry(t, b.pass(), "a.md")
			if held.State != entryHeld || held.Reason != reasonUnknown {
				t.Fatalf("%+v", held)
			}
			// The source changes before the restart, the saved bytes do not.
			from.texts["a.md"] = "another text"
			b.reopen()
			// Act.
			state := b.pass()
			// Assert.
			if !state.Done || b.active()["a.md"].ID != held.Operation.ID || len(b.snapshot().Manifests) != 1 {
				t.Fatalf("%+v", state)
			}
			if b.target.stages != test.stages || from.reads["a.md"] != 1 {
				t.Fatal(b.target.stages, from.reads)
			}
			if got := b.search(b.capture(), "org-a"); !slices.Equal(got, []string{"alpha"}) {
				t.Fatal(got)
			}
		})
	}
}

func lostWhen(reached bool) error {
	if reached {
		return errLost
	}
	return nil
}

func TestFailedProgressWriteStopsTheRun(t *testing.T) {
	// Arrange. One write of the operation fails, the next one would work.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	failed := false
	b.progress.before = func(state traversal) error {
		if failed || len(state.Page) == 0 || state.Page[0].Operation == nil {
			return nil
		}
		failed = true
		return errLost
	}
	// Act.
	_, err := b.importer.Step(t.Context())
	// Assert: without the saved operation nothing reaches the ledger.
	if !errors.Is(err, errLost) || len(b.snapshot().Manifests) != 0 {
		t.Fatal(err)
	}
}

func TestOtherWriterMakesTheOperationObsolete(t *testing.T) {
	// Arrange. Another host publishes the same source while the entry is held.
	from := newMemoryFeed(map[string]string{"a.md": "alpha"})
	b := newBench(t, from)
	b.target.before = func() error { return errLost }
	held := onlyEntry(t, b.pass(), "a.md")
	b.reopen()
	other := &bench{t: t, root: b.root, feed: from, rights: b.rights, page: 2, storage: b.storage,
		ledger: b.ledger, target: b.target, progress: &faultyProgress{progressStore: &memoryProgress{}}}
	parts := *b.storage
	parts.Progress = other.progress
	var err error
	if other.importer, err = newImporter(from, other.policy, &parts, 2); err != nil {
		t.Fatal(err)
	}
	other.importer.pipeline = "whole-text/other"
	op, err := other.importer.admit(t.Context(), "a.md", staff())
	if err != nil {
		t.Fatal(err)
	}
	if err = other.importer.complete(t.Context(), *op); err != nil {
		t.Fatal(err)
	}
	// The lost outcome no longer matters: the old operation could only conflict.
	b.target.inspect = errLost
	published := b.active()["a.md"].ID
	// Act.
	state := b.pass()
	// Assert: the held operation is dropped, a new one replaces the active publication.
	last := b.active()["a.md"]
	if !state.Done || last.ID == held.Operation.ID || last.ExpectedPublication != published {
		t.Fatalf("%+v %+v", state, last)
	}
}

type memoryProgress struct{ state traversal }

func (p *memoryProgress) Load(context.Context) (traversal, error) { return p.state, nil }
func (p *memoryProgress) Save(_ context.Context, state traversal) error {
	p.state = state
	return nil
}

func TestDamagedProgressIsNotGuessed(t *testing.T) {
	// Arrange.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.pass()
	if err := b.storage.Close(); err != nil {
		t.Fatal(err)
	}
	paths, err := filepath.Glob(filepath.Join(b.root, "progress", "*.json"))
	if err != nil || len(paths) != 1 {
		t.Fatal(paths, err)
	}
	for name, content := range map[string]string{"broken": "{", "other schema": `{"schema":"other"}`} {
		t.Run(name, func(t *testing.T) {
			write(t, filepath.Dir(paths[0]), filepath.Base(paths[0]), content)
			b.open()
			defer func() { _ = b.storage.Close() }()
			// Act.
			_, err := b.importer.Step(t.Context())
			// Assert.
			if err == nil {
				t.Fatal("a damaged state started a new pass")
			}
		})
	}
}
