//go:build darwin || linux

package firstimport

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/lifecycle"
)

func TestPartialListReportsNothingMissing(t *testing.T) {
	// Arrange. Two documents were published before, now one is gone and one is held.
	from := newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta", "z.md": "zeta"})
	b := newBench(t, from)
	b.pass()
	delete(from.texts, "z.md")
	from.texts["c.md"], from.fail["c.md"] = "gamma", errTimeout
	from.texts["d.md"] = "delta"
	b.pass()
	// Act.
	report, err := b.importer.Inventory(t.Context())
	// Assert.
	receipt := report.Receipt
	if err != nil || receipt.Kind != lifecycle.DeltaInventory || receipt.Coverage != lifecycle.PartialInventory {
		t.Fatalf("%+v %v", receipt, err)
	}
	if len(receipt.Missing) != 0 || len(receipt.Imported) != 3 || !slices.Contains(b.sources(), "z.md") {
		t.Fatalf("%+v %v", receipt, b.sources())
	}
}

func TestOpenPassKeepsTheSnapshotPartial(t *testing.T) {
	// Arrange. Every listed document has a publication, but the new text is held.
	from := newMemoryFeed(map[string]string{"a.md": "alpha", "z.md": "zeta"})
	b := newBench(t, from)
	b.pass()
	delete(from.texts, "z.md")
	from.fail["a.md"] = errTimeout
	b.pass()
	// Act.
	report, err := b.importer.Inventory(t.Context())
	// Assert.
	if err != nil || report.Receipt.Kind != lifecycle.DeltaInventory || len(report.Receipt.Missing) != 0 {
		t.Fatalf("%+v %v", report, err)
	}
}

func TestExcludedDocumentKeepsTheSnapshotPartial(t *testing.T) {
	// Arrange. The pass ends, but one listed document has no publication.
	from := newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta"})
	from.fail["b.md"] = errLimit
	b := newBench(t, from)
	b.pass()
	if err := b.importer.Exclude(t.Context(), "b.md"); err != nil {
		t.Fatal(err)
	}
	if state := b.pass(); !state.Done {
		t.Fatalf("%+v", state)
	}
	// Act.
	report, err := b.importer.Inventory(t.Context())
	// Assert.
	if err != nil || report.Receipt.Kind != lifecycle.DeltaInventory {
		t.Fatalf("%+v %v", report, err)
	}
}

func TestDocumentAddedAfterThePassKeepsTheSnapshotPartial(t *testing.T) {
	// Arrange.
	from := newMemoryFeed(map[string]string{"a.md": "alpha"})
	b := newBench(t, from)
	b.pass()
	from.texts["b.md"] = "beta"
	// Act.
	report, err := b.importer.Inventory(t.Context())
	// Assert.
	if err != nil || report.Receipt.Kind != lifecycle.DeltaInventory {
		t.Fatalf("%+v %v", report, err)
	}
}

func TestCompleteSnapshotNamesMissingAndKeepsIt(t *testing.T) {
	// Arrange. One document left the source, one unknown record lies in the index.
	from := newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta"})
	b := newBench(t, from)
	b.pass()
	delete(from.texts, "b.md")
	write(t, b.storage.indexRoot, "legacy-record", "unknown data")
	b.pass()
	// Act.
	report, err := b.importer.Inventory(t.Context())
	repeated, repeatErr := b.importer.Inventory(t.Context())
	// Assert: the missing document stays published and searchable.
	receipt, gone := report.Receipt, b.active()["b.md"]
	if err != nil || receipt.Kind != lifecycle.CompleteInventory || receipt.Coverage != lifecycle.FullInventory {
		t.Fatalf("%+v %v", receipt, err)
	}
	if !slices.Equal(receipt.Missing, []lifecycle.Publication{{Source: "b.md", Manifest: gone.ID}}) || gone.Tombstone {
		t.Fatalf("%+v", receipt.Missing)
	}
	if got := b.search(b.capture(), "org-a"); !slices.Equal(got, []string{"alpha", "beta"}) {
		t.Fatal(got)
	}
	if repeatErr != nil || repeated.Receipt.Fingerprint != receipt.Fingerprint || len(b.snapshot().Inventories) != 1 {
		t.Fatal(repeatErr)
	}
	// The unknown record is reported apart from known copies and is not touched.
	data, readErr := os.ReadFile(filepath.Join(b.storage.indexRoot, "legacy-record"))
	if !slices.Equal(report.Foreign, []string{"legacy-record"}) || readErr != nil || string(data) != "unknown data" {
		t.Fatal(report.Foreign, readErr)
	}
}

func TestRepeatedSnapshotChecksTheIndexAgain(t *testing.T) {
	for name, change := range map[string]func(path string) error{
		"lost record": os.RemoveAll,
		"damaged record": func(path string) error {
			return filepath.WalkDir(path, func(file string, entry os.DirEntry, err error) error {
				if err != nil || entry.IsDir() {
					return err
				}
				return os.WriteFile(file, []byte("{}"), 0o600)
			})
		},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange. The same snapshot has been confirmed before.
			b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta"}))
			b.pass()
			if report, err := b.importer.Inventory(t.Context()); err != nil ||
				report.Receipt.Kind != lifecycle.CompleteInventory {
				t.Fatal(report, err)
			}
			if err := change(recordPath(t, b, b.active()["a.md"].ID)); err != nil {
				t.Fatal(err)
			}
			b.reopen()
			// Act.
			report, err := b.importer.Inventory(t.Context())
			// Assert.
			if err == nil || report.Receipt.Kind == lifecycle.CompleteInventory {
				t.Fatalf("%+v", report)
			}
		})
	}
}

func TestLeftoversOfAKnownOperationAreNotForeign(t *testing.T) {
	// Arrange. The process stopped while it was writing one record and removing another.
	b := newBench(t, newMemoryFeed(map[string]string{"a.md": "alpha"}))
	b.pass()
	for _, prefix := range []string{".stage-", ".retired-"} {
		write(t, b.storage.indexRoot, prefix+recordKey(b.active()["a.md"].ID)+"/data", "part")
		write(t, b.storage.indexRoot, prefix+"legacy/data", "part")
	}
	// Act.
	report, err := b.importer.Inventory(t.Context())
	// Assert.
	if err != nil || !slices.Equal(report.Foreign, []string{".retired-legacy", ".stage-legacy"}) {
		t.Fatal(report.Foreign, err)
	}
}

func TestCleanupOfOldCopiesKeepsTheSnapshotComplete(t *testing.T) {
	// Arrange. One document has an old copy, another one has left the source.
	from := newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta"})
	b := newBench(t, from)
	b.pass()
	old := b.active()["a.md"].ID
	from.texts["a.md"] = "alpha 2"
	delete(from.texts, "b.md")
	b.pass()
	owner := b.active()["a.md"].ID
	cleaner, err := lifecycle.NewCleaner(lifecycle.CleanerConfig{
		Store: b.ledger.Store, Now: time.Now,
		Targets: []lifecycle.CleanupRegistration{{Name: indexTarget, Port: b.storage.index}},
		Policy:  lifecycle.CleanupPolicy{Deadline: time.Hour, Backoff: []time.Duration{time.Millisecond}},
	})
	if err != nil {
		t.Fatal(err)
	}
	complete := func() {
		t.Helper()
		// Act.
		report, inventoryErr := b.importer.Inventory(t.Context())
		// Assert.
		receipt := report.Receipt
		if inventoryErr != nil || receipt.Kind != lifecycle.CompleteInventory || len(receipt.Missing) != 1 ||
			len(report.Foreign) != 0 {
			t.Fatalf("%+v %v", report, inventoryErr)
		}
	}
	complete()
	if _, err = cleaner.Begin(t.Context(), "docs", owner); err != nil {
		t.Fatal(err)
	}
	complete()
	job, err := cleaner.Attempt(t.Context(), "docs", owner, old, indexTarget, false)
	if err != nil || !job.Complete {
		t.Fatal(job, err)
	}
	complete()
	// The next pass still confirms the cleaned publication, and it can be withdrawn.
	if state := b.pass(); !state.Done || b.active()["a.md"].ID != owner {
		t.Fatalf("%+v", state)
	}
	if err = b.importer.Withdraw(t.Context(), lifecycle.Publication{Source: "a.md", Manifest: owner}); err != nil {
		t.Fatal(err)
	}
}

func TestWithdrawalIsExplicitAndExact(t *testing.T) {
	// Arrange. The source loses a document, which returns after the snapshot.
	from := newMemoryFeed(map[string]string{"a.md": "alpha", "b.md": "beta"})
	b := newBench(t, from)
	b.pass()
	delete(from.texts, "b.md")
	b.pass()
	report, err := b.importer.Inventory(t.Context())
	if err != nil || len(report.Receipt.Missing) != 1 {
		t.Fatal(report, err)
	}
	stale := report.Receipt.Missing[0]
	from.texts["b.md"] = "beta 2"
	b.pass()
	delete(from.texts, "b.md")
	if report, err = b.importer.Inventory(t.Context()); err != nil || len(report.Receipt.Missing) != 1 {
		t.Fatal(report, err)
	}
	// Act: the saved proposal no longer matches, the current publication does.
	staleErr := b.importer.Withdraw(t.Context(), stale)
	kept := b.search(b.capture(), "org-a")
	current := lifecycle.Publication{Source: "b.md", Manifest: b.active()["b.md"].ID}
	err = b.importer.Withdraw(t.Context(), current)
	// Assert.
	if !errors.Is(staleErr, lifecycle.ErrConflict) || !slices.Equal(kept, []string{"alpha", "beta 2"}) {
		t.Fatal(staleErr, kept)
	}
	if got := b.search(b.capture(), "org-a"); err != nil || !slices.Equal(got, []string{"alpha"}) {
		t.Fatal(got, err)
	}
	// Neither another source nor the withdrawal itself can be withdrawn.
	for _, wrong := range []lifecycle.Publication{
		{Source: "b.md", Manifest: b.active()["a.md"].ID}, {Source: "b.md", Manifest: b.active()["b.md"].ID},
	} {
		if wrongErr := b.importer.Withdraw(t.Context(), wrong); !errors.Is(wrongErr, ragy.ErrInvalidArgument) {
			t.Fatal(wrongErr)
		}
	}
	// A new snapshot does not answer with an old receipt.
	report, err = b.importer.Inventory(t.Context())
	if err != nil || report.Receipt.Kind != lifecycle.CompleteInventory || len(report.Receipt.Missing) != 0 {
		t.Fatal(report, err)
	}
	// The document is listed again, but it is only withdrawn: the snapshot is partial.
	from.texts["b.md"] = "beta 2"
	report, err = b.importer.Inventory(t.Context())
	if err != nil || report.Receipt.Kind != lifecycle.DeltaInventory {
		t.Fatal(report, err)
	}
	// A repeat changes nothing. A new pass publishes the document again.
	if err = b.importer.Withdraw(t.Context(), current); err != nil || !b.active()["b.md"].Tombstone {
		t.Fatal(err)
	}
	b.pass()
	againErr := b.importer.Withdraw(t.Context(), current)
	if got := b.search(b.capture(), "org-a"); !slices.Equal(got, []string{"alpha", "beta 2"}) ||
		!errors.Is(againErr, lifecycle.ErrConflict) {
		t.Fatal(got, againErr)
	}
}
