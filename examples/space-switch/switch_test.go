//go:build darwin || linux

package spaceswitch

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/lifecycle"
)

var errStop = errors.New("stopped here")

// failOn makes the encoder refuse a document that contains the text.
func failOn(text string) func(context.Context, dense.Request) error {
	return func(_ context.Context, request dense.Request) error {
		if slices.ContainsFunc(request.Inputs, func(input string) bool { return strings.Contains(input, text) }) {
			return errStop
		}
		return nil
	}
}

func refused(t *testing.T, err error, reason string) {
	t.Helper()
	var r *refusal
	if !errors.As(err, &r) ||
		!slices.ContainsFunc(r.Reasons, func(s string) bool { return strings.HasPrefix(s, reason) }) {
		t.Fatalf("error %v, want the reason %q", err, reason)
	}
}

func TestIncompleteIndexBlocksTheSwitch(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:4]...)
	proof := b.restored()
	b.new.set(failOn("Билеты"), nil)

	// Act
	built := b.host.CatchUp(t.Context(), newPair)
	_, err := b.host.Approve(t.Context(), newPair, proof, asked())
	forged := b.host.Switch(t.Context(), approval{target: newPair, profile: profileOf(newSpace())})

	// Assert
	if !errors.Is(built, errStop) || b.host.pairs[newPair].at() != 0 {
		t.Fatalf("build %v at %d", built, b.host.pairs[newPair].at())
	}
	refused(t, err, "lag")
	if !errors.Is(forged, errStop) {
		t.Fatalf("switch %v", forged)
	}
	b.active(oldPair)
	b.sees("staff", "отпуск", "согласуют", true)

	// A repeat encodes only what is missing.
	b.new.set(nil, nil)
	done := b.host.pairs[newPair].spent().Documents
	b.catchUp(newPair)
	if got := b.host.pairs[newPair].spent().Documents; done != 2 || got != 4 {
		t.Fatalf("documents %d, then %d", done, got)
	}
}

func TestIndexThatDiffersFromTheJournalBlocks(t *testing.T) {
	for name, damage := range map[string]func(*testing.T, *bench){
		"lost record": func(t *testing.T, b *bench) {
			if err := os.RemoveAll(b.copies(newPair)[0]); err != nil {
				t.Fatal(err)
			}
		},
		"damaged record": func(t *testing.T, b *bench) {
			files, err := filepath.Glob(filepath.Join(b.copies(newPair)[0], "*.json"))
			if err != nil {
				t.Fatal(err)
			}
			for _, file := range files {
				if err = os.WriteFile(file, []byte("{}"), privateFile); err != nil {
					t.Fatal(err)
				}
			}
		},
		"other operation in the record": func(t *testing.T, b *bench) {
			snapshot, err := b.host.pairs[newPair].ledger.Load(t.Context(), corpus)
			if err != nil {
				t.Fatal(err)
			}
			for _, m := range snapshot.Manifests {
				file := filepath.Join(b.host.pairs[newPair].indexRoot, recordFolder(m.ID), "catalog.json")
				replaceIn(t, file, m.Payload, strings.Repeat("0", len(m.Payload)))
			}
		},
		"foreign record": func(t *testing.T, b *bench) {
			if err := os.Mkdir(filepath.Join(b.host.pairs[newPair].indexRoot, "foreign"), privateFolder); err != nil {
				t.Fatal(err)
			}
		},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			b := newBench(t, handbook()[:3]...)
			b.catchUp(newPair)
			allowed := b.approve(asked())
			proof := b.restored()
			damage(t, b)

			// Act
			_, err := b.host.Approve(t.Context(), newPair, proof, asked())
			switched := b.host.Switch(t.Context(), allowed)

			// Assert
			refused(t, err, "index")
			if !errors.Is(switched, errIndex) {
				t.Fatalf("switch %v", switched)
			}
			b.active(oldPair)
			b.sees("staff", "отпуск", "согласуют", true)
		})
	}
}

func TestLagBlocksApprovalAndTheSwitchClosesIt(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:3]...)
	b.catchUp(newPair)
	allowed := b.approve(asked())
	b.write(handbook()[3])
	proof := b.restored()

	// Act
	_, late := b.host.Approve(t.Context(), newPair, proof, asked())
	b.new.set(func(context.Context, dense.Request) error { return errStop }, nil)
	stopped := b.host.Switch(t.Context(), allowed)
	b.active(oldPair)
	b.new.set(nil, nil)
	switched := b.host.Switch(t.Context(), allowed)

	// Assert
	refused(t, late, "lag")
	if !errors.Is(stopped, errStop) || switched != nil {
		t.Fatalf("stopped %v, switched %v", stopped, switched)
	}
	b.active(newPair)
	b.sees("staff", "чеки к отчёту", "пяти рабочих дней", true)
}

// copyOf returns a private copy of a good copy, which a test may damage.
func copyOf(t *testing.T, good string) string {
	t.Helper()
	directory := filepath.Join(t.TempDir(), "copy")
	if err := os.CopyFS(directory, os.DirFS(good)); err != nil {
		t.Fatal(err)
	}
	return directory
}

func listed(t *testing.T, directory string) []string {
	t.Helper()
	files, err := filesOf(directory)
	if err != nil {
		t.Fatal(err)
	}
	return files
}

func TestCopyHoldsTheWholeState(t *testing.T) {
	b := newBench(t, handbook()[:2]...)
	b.catchUp(newPair)
	files := listed(t, b.copied())
	for _, part := range []string{
		"journal.jsonl", "selection.json", copyFile, "words/pair.json", "words/position.json", "words/spent.json",
		"words/ledger/", "words/index/", "trigrams/pair.json", "trigrams/index/", "catalog.json",
	} {
		if !slices.ContainsFunc(files, func(f string) bool { return strings.Contains(f, part) }) {
			t.Errorf("the copy has no %s: %q", part, files)
		}
	}
	for _, place := range []string{filepath.Join(b.root, "copy"), filepath.Join(b.root, "pairs", "copy")} {
		if err := b.host.Copy(t.Context(), place); !errors.Is(err, errCopy) {
			t.Errorf("a copy inside the root: %v", err)
		}
	}
}

func TestDamagedCopyGivesNoReceipt(t *testing.T) {
	b := newBench(t, handbook()[:3]...)
	b.catchUp(newPair)
	good := b.copied()
	damages := map[string]func(*testing.T, string){
		"extra file": func(t *testing.T, copied string) {
			if err := os.WriteFile(filepath.Join(copied, "extra"), nil, privateFile); err != nil {
				t.Fatal(err)
			}
		},
		"escaping name": func(t *testing.T, copied string) {
			replaceIn(t, filepath.Join(copied, copyFile), `"journal.jsonl"`, `"../journal.jsonl"`)
		},
		"other head": func(t *testing.T, copied string) {
			replaceIn(t, filepath.Join(copied, copyFile), `"position":3`, `"position":2`)
		},
	}
	for _, name := range listed(t, good) {
		damages["lost "+name] = func(t *testing.T, copied string) {
			if err := os.Remove(filepath.Join(copied, name)); err != nil {
				t.Fatal(err)
			}
		}
		if name != copyFile { // it lists the others and is compared with them
			damages["changed "+name] = func(t *testing.T, copied string) {
				replaceIn(t, filepath.Join(copied, name), "", " ")
			}
		}
	}
	for name, damage := range damages {
		t.Run(name, func(t *testing.T) {
			// Arrange
			copied := copyOf(t, good)
			damage(t, copied)

			// Act
			proof, err := b.restore(copied)

			// Assert
			if !errors.Is(err, errCopy) || proof != (receipt{}) {
				t.Fatalf("error %v, receipt %+v", err, proof)
			}
		})
	}
	proof, err := restoreCopy(t.Context(), good, filepath.Join(t.TempDir(), "trial"), b.encoders(), b.limits,
		func(context.Context, *host) error { return errStop })
	if !errors.Is(err, errStop) || proof != (receipt{}) {
		t.Fatalf("failed control read: %v, receipt %+v", err, proof)
	}
}

// replaceIn adds the new text to the start of the file when the old one is empty.
func replaceIn(t *testing.T, name, old, next string) {
	t.Helper()
	data, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), old) {
		t.Fatalf("no %q in %s", old, name)
	}
	if err = os.WriteFile(name, []byte(strings.Replace(string(data), old, next, 1)), privateFile); err != nil {
		t.Fatal(err)
	}
}

func TestApprovalNeedsAReceiptOfThisJournal(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:3]...)
	b.catchUp(newPair)
	other := newBench(t, handbook()[1:4]...)

	for name, proof := range map[string]receipt{"none": {}, "other journal": other.restored()} {
		// Act
		_, err := b.host.Approve(t.Context(), newPair, proof, asked())
		// Assert
		t.Log(name)
		refused(t, err, "copy")
	}
	b.active(oldPair)
	if err := b.host.Switch(t.Context(), approval{}); err == nil {
		t.Fatal("a switch without an approval succeeded")
	}
	if err := b.host.Switch(t.Context(), approval{target: newPair, profile: profileOf(oldSpace())}); err == nil {
		t.Fatal("an approval of another profile was used")
	}
	b.active(oldPair)
}

// The control case: the same three changes are seen before, after and after the rollback.
func TestReadersAgreeBeforeAfterAndAfterRollback(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:6]...)
	b.catchUp(newPair)
	changed := vacation()
	changed.Text = "Отпуск теперь согласует директор."
	check := func(stage, pair string) {
		t.Helper()
		reading, err := b.host.Open(t.Context(), "staff")
		if err != nil {
			t.Fatalf("%s: %v", stage, err)
		}
		if reading.Pair() != pair {
			t.Fatalf("%s: read from %s", stage, reading.Pair())
		}
		reading.Close()
		b.sees("staff", "отпуск", "директор", true)
		b.sees("staff", "отпуск", "руководителем", false)
		b.sees("staff", "справка о болезни", "болезни", false)
		b.sees("staff", "билеты для командировки", "Билеты", false)
		b.sees("finance", "билеты для командировки", "Билеты", true)
	}

	// Act: an update, a removal and a revoked right arrive during the migration.
	b.write(changed)
	b.write(document{Key: "sick-leave", Deleted: true})
	moved := handbook()[2]
	moved.Group = "finance"
	b.write(moved)

	// Assert
	check("before", oldPair)
	b.switchToNew(question{"кто согласует отпуск", "staff", "vacation", "согласует директор"})
	check("after", newPair)
	oldAt := b.host.pairs[oldPair].at()
	b.write(document{Key: "expenses", Deleted: true})
	if b.host.pairs[oldPair].at() != oldAt {
		t.Fatal("a write after the switch went to both pairs")
	}
	if err := b.host.Rollback(t.Context()); err != nil {
		t.Fatal(err)
	}
	check("rollback", oldPair)
	b.sees("staff", "чеки к отчёту", "Чеки", false)
	b.reopen()
	check("reopened", oldPair)
	for _, name := range []string{oldPair, newPair} {
		b.catchUp(name)
		if err := b.host.Verify(t.Context(), name); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
	}
}

func TestOldReadLivesUntilARestriction(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:3]...)
	reading, err := b.host.Open(t.Context(), "staff")
	if err != nil {
		t.Fatal(err)
	}
	defer reading.Close()

	// Act
	b.switchToNew()
	b.write(handbook()[4])
	during := b.search(reading, "отпуск")
	b.write(document{Key: "vacation", Deleted: true})
	found, err := reading.Search(t.Context(), "отпуск", 3)

	// Assert
	if reading.Pair() != oldPair || len(during) == 0 {
		t.Fatalf("old read from %s found %q", reading.Pair(), during)
	}
	if !access.IsProtectionFailure(err) || len(found.Documents()) != 0 {
		t.Fatalf("after a removal: %v, %q", err, contents(found.Documents()))
	}
	b.sees("staff", "отпуск", "Отпуск", false)
}

func TestRestrictionThatIsNotAppliedStopsReads(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:2]...)
	b.old.set(func(context.Context, dense.Request) error { return errStop }, nil)
	moved := vacation()
	moved.Group = "finance"

	// Act
	err := b.host.Write(t.Context(), moved)
	_, opened := b.host.Open(t.Context(), "staff")

	// Assert
	if !errors.Is(err, errBehind) || !errors.Is(err, errStop) || !errors.Is(opened, errBehind) {
		t.Fatalf("write %v, open %v", err, opened)
	}
	b.old.set(nil, nil)
	b.catchUp(oldPair)
	b.sees("staff", "отпуск", "согласуют", false)
	b.sees("finance", "отпуск", "согласуют", true)
}

func TestBlockedRollbackKeepsTheNewPair(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:2]...)
	b.switchToNew()
	b.write(handbook()[2])
	b.old.set(func(context.Context, dense.Request) error { return errStop }, nil)

	// Act
	err := b.host.Rollback(t.Context())

	// Assert
	if !errors.Is(err, errStop) {
		t.Fatalf("rollback %v", err)
	}
	b.active(newPair)
	b.sees("staff", "билеты для командировки", "Билеты", true)
}

func TestRetireEndsTheOldPair(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:2]...)
	if err := b.host.Retire(oldPair); !errors.Is(err, errInUse) {
		t.Fatalf("active pair: %v", err)
	}
	reading, err := b.host.Open(t.Context(), "staff")
	if err != nil {
		t.Fatal(err)
	}
	b.switchToNew()
	if err = b.host.Retire(oldPair); !errors.Is(err, errInUse) {
		t.Fatalf("pair with a reader: %v", err)
	}
	reading.Close()
	reading.Close()

	// Act
	if err = b.host.Retire(oldPair); err != nil {
		t.Fatal(err)
	}
	b.reopen()
	calls := b.old.called()
	b.write(handbook()[2])

	// Assert
	if err = b.host.Rollback(t.Context()); !errors.Is(err, errRetired) {
		t.Fatalf("rollback %v", err)
	}
	if err = b.host.CatchUp(t.Context(), oldPair); !errors.Is(err, errRetired) {
		t.Fatalf("catch up %v", err)
	}
	if b.old.called() != calls {
		t.Fatal("a retired pair was written")
	}
	b.active(newPair)
}

func TestSwitchDeadlineReleasesTheWriter(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:2]...)
	b.catchUp(newPair)
	allowed := b.approve(asked())
	b.write(handbook()[2])
	b.new.set(func(ctx context.Context, _ dense.Request) error { <-ctx.Done(); return ctx.Err() }, nil)
	b.host.limits.MaxSwitch = 50 * time.Millisecond

	// Act
	err := b.host.Switch(t.Context(), allowed)

	// Assert
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("switch %v", err)
	}
	b.active(oldPair)
	b.write(handbook()[3])
	b.sees("staff", "чеки к отчёту", "Чеки", true)
}

func TestEveryLimitRefuses(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:3]...)
	b.catchUp(newPair)
	proof := b.restored()
	missed := append(asked(), question{"совсем другое", "staff", "vacation", "нет такой цитаты"})
	for reason, change := range map[string]func() []question{
		"recall":   func() []question { return missed },
		"p95":      func() []question { b.host.limits.MaxP95 = 1; return asked() },
		"catch-up": func() []question { b.host.limits.MaxCatchUp = 1; return asked() },
		"growth":   func() []question { b.host.limits.MaxIndexGrowth = 0.1; return asked() },
		"tokens":   func() []question { b.host.limits.MaxInputTokens = 1; return asked() },
	} {
		t.Run(reason, func(t *testing.T) {
			b.host.limits = b.limits
			about := change()

			// Act
			_, err := b.host.Approve(t.Context(), newPair, proof, about)

			// Assert
			refused(t, err, reason)
			b.active(oldPair)
		})
	}
	b.host.limits = b.limits
	if _, err := b.host.Approve(t.Context(), newPair, proof, asked()); err != nil {
		t.Fatalf("the control approval: %v", err)
	}
	if _, err := b.host.Approve(t.Context(), newPair, proof, nil); err == nil {
		t.Fatal("no question approved a switch")
	}
}

func TestUnknownUsageDoesNotPassTheTokenLimit(t *testing.T) {
	b := newBench(t, handbook()[:2]...)
	b.new.billed = false
	b.catchUp(newPair)
	_, err := b.host.Approve(t.Context(), newPair, b.restored(), asked())
	refused(t, err, "tokens")
	if spent := b.host.pairs[newPair].spent(); spent.UnknownTokenCalls != 2 || spent.InputTokens != 0 {
		t.Fatalf("spending %+v", spent)
	}
}

// A worse pair must not win only because it passes the absolute limit.
func TestWorseRecallRefuses(t *testing.T) {
	b := newBench(t, handbook()[:3]...)
	b.limits.MinRecall = 0.4
	b.host.limits = b.limits
	b.new.features = func(text string) []string {
		if strings.Contains(text, "Отпуск") {
			return []string{"far"}
		}
		return append(words(text), "near")
	}
	b.catchUp(newPair)
	_, err := b.host.Approve(t.Context(), newPair, b.restored(), []question{
		{"билеты для командировки", "staff", "travel", "Билеты для командировки"},
		{"справка о болезни в кадры", "staff", "sick-leave", "Справку приносят"},
		{"кто согласует отпуск с руководителем", "staff", "vacation", "Отпуск согласуют"},
	})
	refused(t, err, "recall")
}

func TestLostAnswerOfTheDecisionIsReadBack(t *testing.T) {
	for name, after := range map[string]bool{"written": true, "not written": false} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			b := newBench(t, handbook()[:2]...)
			b.catchUp(newPair)
			allowed := b.approve(asked())
			save := b.host.saveSelection
			b.host.saveSelection = func(next selection) error {
				if after {
					return errors.Join(save(next), errStop)
				}
				return errStop
			}

			// Act
			err := b.host.Switch(t.Context(), allowed)

			// Assert
			want := oldPair
			if after {
				want = newPair
			}
			if (err == nil) != after {
				t.Fatalf("switch %v", err)
			}
			b.active(want)
			b.reopen()
			b.active(want)
		})
	}
}

func TestLostSelectionIsNotGuessed(t *testing.T) {
	for name, damage := range map[string]func(string) error{
		"lost":    os.Remove,
		"damaged": func(p string) error { return os.WriteFile(p, []byte("{"), privateFile) },
		"unknown pair": func(p string) error {
			return os.WriteFile(p, []byte(`{"active":"other","previous":"","since":{"position":0,"sum":""},"retired":[]}`), privateFile)
		},
	} {
		t.Run(name, func(t *testing.T) {
			b := newBench(t, vacation())
			if err := b.host.Close(); err != nil {
				t.Fatal(err)
			}
			if err := damage(filepath.Join(b.root, "selection.json")); err != nil {
				t.Fatal(err)
			}
			if _, err := openHost(b.root, oldPair, b.encoders(), b.limits); !errors.Is(err, errSelection) {
				t.Fatalf("error %v", err)
			}
		})
	}
}

func TestRestartKeepsTheWork(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:5]...)
	b.new.set(failOn("Чеки"), nil)
	if err := b.host.CatchUp(t.Context(), newPair); !errors.Is(err, errStop) {
		t.Fatal(err)
	}
	b.new.set(nil, nil)
	first := b.new.called()

	// Act
	b.reopen()
	b.catchUp(newPair)
	built := b.new.called()
	b.reopen()
	b.catchUp(newPair)

	// Assert: three documents were ready, the failed one and the last are encoded.
	if first != 4 || built-first != 2 || b.new.called() != built {
		t.Fatalf("calls %d, %d, %d", first, built, b.new.called())
	}
	if err := b.host.Verify(t.Context(), newPair); err != nil {
		t.Fatal(err)
	}
	// The failed call has no known usage. Only an explicit limit admits it.
	_, err := b.host.Approve(t.Context(), newPair, b.restored(), asked())
	refused(t, err, "tokens")
	b.host.limits.MaxUnknownCalls = 1
	b.switchToNew()
	b.reopen()
	b.active(newPair)
	b.sees("staff", "отпуск", "согласуют", true)
}

func TestReturnToAnOldTextAndARecreatedDocument(t *testing.T) {
	// Arrange
	b := newBench(t, vacation())
	changed := vacation()
	changed.Text = "Отпуск теперь согласует директор."

	// Act
	b.write(changed)
	b.write(vacation())
	b.write(document{Key: "vacation", Deleted: true})
	b.write(document{Key: "vacation", Deleted: true})
	b.sees("staff", "отпуск", "согласуют", false)
	b.write(vacation())
	b.write(document{Key: "never", Deleted: true})
	b.catchUp(newPair)

	// Assert
	b.sees("staff", "отпуск", "согласуют", true)
	b.switchToNew()
	b.sees("staff", "отпуск", "согласуют", true)
	if spent := b.host.pairs[newPair].spent(); spent.Documents != 1 || spent.Vectors != 2 {
		t.Fatalf("collapsed changes were encoded: %+v", spent)
	}
}

func TestDocumentsAreEncodedAsDocuments(t *testing.T) {
	b := newBench(t, vacation())
	var purposes []embedding.Purpose
	b.old.set(func(_ context.Context, request dense.Request) error {
		purposes = append(purposes, request.Purpose)
		return nil
	}, nil)
	b.write(handbook()[1])
	b.sees("staff", "отпуск", "согласуют", true)
	if !slices.Equal(purposes, []embedding.Purpose{embedding.Document, embedding.Query}) {
		t.Fatalf("purposes %q", purposes)
	}
}

// crowd reads all the time. After forget it must not see the removed document.
type crowd struct {
	t       *testing.T
	b       *bench
	mu      sync.Mutex
	served  map[string]int
	stopped int
	removed bool
}

func (c *crowd) read() {
	c.mu.Lock()
	gone := c.removed
	c.mu.Unlock()
	pair, texts, err := c.ask()
	if err != nil && !errors.Is(err, errBehind) && !access.IsProtectionFailure(err) {
		c.t.Errorf("read: %v", err)
	}
	if gone && slices.ContainsFunc(texts, func(s string) bool { return strings.Contains(s, "болезни") }) {
		c.t.Error("a removed document was returned")
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if err != nil {
		c.stopped++
	} else {
		c.served[pair]++
	}
}

func (c *crowd) ask() (string, []string, error) {
	reading, err := c.b.host.Open(c.t.Context(), "staff")
	if err != nil {
		return "", nil, err
	}
	defer reading.Close()
	found, err := reading.Search(c.t.Context(), "справка о болезни", 5)
	return reading.Pair(), contents(found.Documents()), err
}

func (c *crowd) forget() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.removed = true
}

func (c *crowd) count(pair string) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.served[pair]
}

// wait returns after a few complete reads that began on the pair.
func (c *crowd) wait(pair string) {
	c.t.Helper()
	from := c.count(pair)
	for deadline := time.Now().Add(time.Minute); c.count(pair) <= from+8; time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			c.t.Fatalf("no reads from %s", pair)
		}
	}
}

func TestConcurrentReadsDuringTheWholeMigration(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:6]...)
	readers := &crowd{t: t, b: b, served: map[string]int{}}
	ctx, stop := context.WithCancel(t.Context())
	var group sync.WaitGroup
	defer func() { stop(); group.Wait() }()
	for range 4 {
		group.Go(func() {
			for ctx.Err() == nil {
				readers.read()
			}
		})
	}

	// Act and assert
	readers.wait(oldPair)
	b.catchUp(newPair)
	b.write(document{Key: "sick-leave", Deleted: true})
	readers.forget()
	readers.wait(oldPair)
	b.switchToNew()
	readers.wait(newPair)
	b.write(handbook()[6])
	if err := b.host.Rollback(t.Context()); err != nil {
		t.Error(err)
	}
	readers.wait(oldPair)
	stop()
	group.Wait()
	t.Logf("served %v, stopped by a restriction %d", readers.served, readers.stopped)
}

// lostStage loses one answer, before or after the work.
type lostStage struct {
	lifecycle.StagePort[[]record]

	before              bool
	stages, inspections int
}

func (l *lostStage) Stage(
	ctx context.Context, request lifecycle.StageRequest, records []record,
) (lifecycle.StageResult, error) {
	l.stages++
	if l.stages == 1 && l.before {
		return lifecycle.StageResult{}, errStop
	}
	result, err := l.StagePort.Stage(ctx, request, records)
	if l.stages == 1 {
		return lifecycle.StageResult{}, errors.Join(err, errStop)
	}
	return result, err
}

func (b *bench) loseStage(name string) {
	b.t.Helper()
	p := b.host.pairs[name]
	var err error
	if p.executor, err = newExecutor(p.ledger, &lostStage{StagePort: p.index}); err != nil {
		b.t.Fatal(err)
	}
}

func (l *lostStage) Inspect(
	ctx context.Context, request lifecycle.StageRequest,
) (lifecycle.StageResult, error) {
	l.inspections++
	return l.StagePort.Inspect(ctx, request)
}

// The repeat runs after a restart with an encoder that would give another vector.
func TestLostStageAnswerContinuesTheSameOperation(t *testing.T) {
	for name, before := range map[string]bool{"work done": false, "work not done": true} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			b := newBench(t, vacation())
			port := &lostStage{before: before}
			observe := func() {
				p := b.host.pairs[newPair]
				port.StagePort = p.index
				var err error
				if p.executor, err = newExecutor(p.ledger, port); err != nil {
					t.Fatal(err)
				}
			}
			observe()

			// Act
			lost := b.host.CatchUp(t.Context(), newPair)
			b.reopen()
			at := b.host.pairs[newPair].at()
			b.new.set(nil, func(_ dense.Request, r *dense.Result) { r.Embeddings[0].Vector[0] += 0.5 })
			observe()
			b.catchUp(newPair)
			b.new.set(nil, nil)

			// Assert
			if !errors.Is(lost, lifecycle.ErrOutcomeUnknown) || at != 0 {
				t.Fatalf("lost answer: %v at %d", lost, at)
			}
			stages := 1
			if before {
				stages = 2
			}
			if port.stages != stages || port.inspections != 1 || b.new.called() != 1 {
				t.Fatalf("stages %d, inspections %d, calls %d", port.stages, port.inspections, b.new.called())
			}
			b.switchToNew()
			b.sees("staff", "отпуск", "согласуют", true)
		})
	}
}

func TestDamagedPendingVectorsStopThePair(t *testing.T) {
	// Arrange
	b := newBench(t, vacation())
	p := b.host.pairs[newPair]
	var err error
	if p.executor, err = newExecutor(p.ledger, &lostStage{StagePort: p.index, before: true}); err != nil {
		t.Fatal(err)
	}
	if err = b.host.CatchUp(t.Context(), newPair); !errors.Is(err, errStop) {
		t.Fatal(err)
	}
	saved, err := filepath.Glob(filepath.Join(p.directory, "pending", "*.json"))
	if err != nil || len(saved) != 1 {
		t.Fatalf("saved %q, %v", saved, err)
	}
	replaceIn(t, saved[0], `"sum":"`, `"sum":"0`)

	// Act
	err = b.host.CatchUp(t.Context(), newPair)

	// Assert
	if !errors.Is(err, ragy.ErrProtocol) || b.new.called() != 1 || p.at() != 0 {
		t.Fatalf("error %v, calls %d, position %d", err, b.new.called(), p.at())
	}
}

func TestSwitchDoesNotWaitForAnotherCatchUp(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:2]...)
	b.catchUp(newPair)
	allowed := b.approve(asked())
	b.write(handbook()[2])
	encoding, release := make(chan struct{}), make(chan struct{})
	b.new.set(func(context.Context, dense.Request) error { close(encoding); <-release; return nil }, nil)
	done := make(chan error, 1)
	go func() { done <- b.host.CatchUp(t.Context(), newPair) }()
	<-encoding
	b.host.limits.MaxSwitch = 50 * time.Millisecond

	// Act
	switched := make(chan error, 1)
	go func() { switched <- b.host.Switch(t.Context(), allowed) }()
	var err error
	select {
	case err = <-switched:
	case <-time.After(10 * time.Second):
		err = errors.New("the switch waits without a deadline")
	}
	close(release)

	// Assert
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("switch %v", err)
	}
	if err = <-done; err != nil {
		t.Fatal(err)
	}
	b.active(oldPair)
}

func TestApprovalServesOneDecision(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:2]...)
	b.catchUp(newPair)
	first := b.approve(asked())
	for range 2 {
		allowed := b.approve(asked())
		if err := b.host.Switch(t.Context(), allowed); err != nil {
			t.Fatal(err)
		}
		if err := b.host.Rollback(t.Context()); err != nil {
			t.Fatal(err)
		}

		// Act and assert
		for _, old := range []approval{first, allowed} {
			refused(t, b.host.Switch(t.Context(), old), "approval")
			b.active(oldPair)
		}
	}
	if err := b.host.Rollback(t.Context()); !errors.Is(err, ragy.ErrInvalidArgument) {
		t.Fatalf("second rollback: %v", err)
	}
}

// The fixtures lose no delivery, no quote and no right, so the rule itself is checked.
func TestEachLossHasItsReason(t *testing.T) {
	good := quality{Questions: 2, Found: 2, Delivered: 2, Quoted: 2}
	h := &host{limits: generous()}
	if reasons := h.losses(good, good); len(reasons) != 0 {
		t.Fatalf("good numbers were refused: %q", reasons)
	}
	for reason, after := range map[string]quality{
		"delivery": {Questions: 2, Found: 2, Delivered: 1, Quoted: 1},
		"quotes":   {Questions: 2, Found: 2, Delivered: 2, Quoted: 1},
		"rights":   {Questions: 2, Found: 2, Delivered: 2, Quoted: 2, Denied: 1},
	} {
		refused(t, &refusal{Reasons: h.losses(good, after)}, reason)
	}
}

func TestLostDecisionStopsTheHost(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:2]...)
	b.catchUp(newPair)
	allowed := b.approve(asked())
	b.host.saveSelection = func(selection) error {
		return errors.Join(errStop, os.Remove(filepath.Join(b.root, "selection.json")))
	}

	// Act
	err := b.host.Switch(t.Context(), allowed)
	_, opened := b.host.Open(t.Context(), "staff")

	// Assert
	if !errors.Is(err, errSelection) || !errors.Is(opened, errSelection) {
		t.Fatalf("switch %v, open %v", err, opened)
	}
}

// The files are copied as they are, so the index is compared with the journal once more.
func TestCopyOfADamagedIndexGivesNoReceipt(t *testing.T) {
	b := newBench(t, handbook()[:2]...)
	if err := os.RemoveAll(b.copies(oldPair)[0]); err != nil {
		t.Fatal(err)
	}
	proof, err := b.restore(b.copied())
	if !errors.Is(err, errCopy) || !errors.Is(err, errIndex) || proof != (receipt{}) {
		t.Fatalf("error %v, receipt %+v", err, proof)
	}
}

func TestCopyNeverWritesOutsideItsFolder(t *testing.T) {
	// Arrange: the named file exists next to the copy and has the listed digest.
	b := newBench(t, vacation())
	copied := copyOf(t, b.copied())
	data, err := os.ReadFile(filepath.Join(copied, "journal.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(copied, "..", "journal.jsonl"), data, privateFile); err != nil {
		t.Fatal(err)
	}
	replaceIn(t, filepath.Join(copied, copyFile), `"journal.jsonl"`, `"../journal.jsonl"`)
	place := t.TempDir()

	// Act
	_, err = restoreCopy(t.Context(), copied, filepath.Join(place, "trial"), b.encoders(), b.limits,
		func(context.Context, *host) error { return nil })

	// Assert
	written, statErr := exists(filepath.Join(place, "journal.jsonl"))
	if !errors.Is(err, errCopy) || statErr != nil || written {
		t.Fatalf("error %v, written outside: %t %v", err, written, statErr)
	}
}

func TestPositionWithoutTheWorkIsFound(t *testing.T) {
	// Arrange: the new pair claims the position of the old one and has no document.
	b := newBench(t, vacation())
	at := b.host.pairs[oldPair].applied()
	if err := writeJSON(filepath.Join(b.host.pairs[newPair].directory, "position.json"), at); err != nil {
		t.Fatal(err)
	}
	b.reopen()

	// Act
	err := b.host.Verify(t.Context(), newPair)

	// Assert
	if !errors.Is(err, errIndex) || b.host.pairs[newPair].at() != at.Position {
		t.Fatalf("error %v at %d", err, b.host.pairs[newPair].at())
	}
}

func TestSourceOverTheIndexLimitIsNotRecorded(t *testing.T) {
	// Arrange: three documents of two paragraphs fill the limit exactly.
	b := small(t, 6, handbook()[:3]...)
	head := b.host.journal.head()

	// Act
	err := b.host.Write(t.Context(), handbook()[3])

	// Assert
	if !errors.Is(err, errFull) || b.host.journal.head() != head {
		t.Fatalf("error %v, head %+v", err, b.host.journal.head())
	}
	b.sees("staff", "отпуск", "согласуют", true)
	b.write(document{Key: handbook()[1].Key, Deleted: true})
	b.write(handbook()[3])
	b.sees("staff", "чеки к отчёту", "Чеки", true)
}

func TestCopiesOverTheIndexLimitStopThePair(t *testing.T) {
	// Arrange: five copies of one document fill the index.
	b := small(t, 5)
	for _, day := range []string{"первый", "второй", "третий", "четвёртый", "пятый"} {
		b.write(document{Key: "day", Text: "Сегодня " + day + " день.", Group: "staff"})
	}
	at := b.host.pairs[oldPair].at()

	// Act
	err := b.host.Write(t.Context(), document{Key: "day", Text: "Сегодня шестой день.", Group: "staff"})

	// Assert
	if !errors.Is(err, errFull) || !errors.Is(err, errBehind) || b.host.pairs[oldPair].at() != at {
		t.Fatalf("error %v at %d", err, b.host.pairs[oldPair].at())
	}
	b.sees("staff", "какой сегодня день", "пятый", true)
	if err = b.host.Verify(t.Context(), oldPair); err != nil {
		t.Fatal(err)
	}
}

func TestFullIndexFinishesAStagedCopy(t *testing.T) {
	// Arrange: the only place is taken by a copy whose answer was lost.
	b := small(t, 1, document{Key: "day", Text: "Сегодня первый день.", Group: "staff"})
	b.loseStage(newPair)
	err := b.host.CatchUp(t.Context(), newPair)
	if !errors.Is(err, errStop) {
		t.Fatal(err)
	}

	// Act and assert
	b.catchUp(newPair)
	if err = b.host.Verify(t.Context(), newPair); err != nil {
		t.Fatal(err)
	}
}

func TestApprovalVerifiesTheActivePairToo(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:3]...)
	b.catchUp(newPair)
	proof := b.restored()
	if err := os.RemoveAll(b.copies(oldPair)[0]); err != nil {
		t.Fatal(err)
	}

	// Act
	_, err := b.host.Approve(t.Context(), newPair, proof, asked())

	// Assert
	refused(t, err, "index")
	b.active(oldPair)
}

func TestZeroRecallLimitRefuses(t *testing.T) {
	bounds := generous()
	bounds.MinRecall = 0
	good := quality{Questions: 1, Found: 1, Delivered: 1, Quoted: 1}
	refused(t, &refusal{Reasons: (&host{limits: bounds}).losses(good, good)}, "recall")
}

// While another caller builds the new pair, nothing else waits for it without a limit.
func TestBuildBlocksNeitherWritesNorCopies(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:2]...)
	encoding, release := make(chan struct{}), make(chan struct{})
	var once sync.Once
	b.new.set(func(context.Context, dense.Request) error {
		once.Do(func() { close(encoding) })
		<-release
		return nil
	}, nil)
	done := make(chan error, 1)
	go func() { done <- b.host.CatchUp(t.Context(), newPair) }()
	<-encoding

	// Act
	results := make(chan error, 3)
	go func() {
		results <- b.host.Copy(t.Context(), filepath.Join(t.TempDir(), "copy"))
		results <- b.host.Retire(newPair)
		results <- b.host.Write(t.Context(), handbook()[2])
	}()
	got := make([]error, 0, 3)
	for range 3 {
		select {
		case err := <-results:
			got = append(got, err)
		case <-time.After(10 * time.Second):
			t.Error("a caller waits for the build")
			got = append(got, errStop)
		}
	}
	close(release)

	// Assert
	if !errors.Is(got[0], errInUse) || !errors.Is(got[1], errInUse) || got[2] != nil {
		t.Errorf("copy %v, retire %v, write %v", got[0], got[1], got[2])
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}

func TestWriteWaitsNoLongerThanItsContext(t *testing.T) {
	// Arrange: a rollback waits for the encoder of the old pair.
	b := newBench(t, handbook()[:2]...)
	b.switchToNew()
	b.write(handbook()[2])
	encoding, release := make(chan struct{}), make(chan struct{})
	b.old.set(func(context.Context, dense.Request) error { close(encoding); <-release; return nil }, nil)
	done := make(chan error, 1)
	go func() { done <- b.host.Rollback(t.Context()) }()
	<-encoding
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()

	// Act
	written := make(chan error, 1)
	go func() { written <- b.host.Write(ctx, handbook()[3]) }()
	var err error
	select {
	case err = <-written:
	case <-time.After(10 * time.Second):
	}
	close(release)

	// Assert
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("write %v", err)
	}
	if err = <-done; err != nil {
		t.Fatal(err)
	}
	b.active(oldPair)
}

func TestChangedRightInTheIndexBlocks(t *testing.T) {
	for name, group := range map[string]string{"another group": `"staff"`, "one letter": `"financf"`} {
		t.Run(name, func(t *testing.T) {
			// Arrange: the ledger is right, but the index gives the document to others.
			secret := handbook()[1]
			secret.Group = "finance"
			b := newBench(t, vacation(), secret)
			b.catchUp(newPair)
			allowed, proof := b.approve(asked()), b.restored()
			damaged := 0
			for _, folder := range b.copies(newPair) {
				file := filepath.Join(folder, "catalog.json")
				data, err := os.ReadFile(file)
				if err != nil {
					t.Fatal(err)
				}
				if strings.Contains(string(data), `"finance"`) {
					replaceIn(t, file, `"finance"`, group)
					damaged++
				}
			}

			// Act
			verified := b.host.Verify(t.Context(), newPair)
			_, approved := b.host.Approve(t.Context(), newPair, proof, asked())
			switched := b.host.Switch(t.Context(), allowed)

			// Assert
			if damaged != 1 || !errors.Is(verified, errIndex) || !errors.Is(switched, errIndex) {
				t.Fatalf("damaged %d, verify %v, switch %v", damaged, verified, switched)
			}
			refused(t, approved, "index")
			b.active(oldPair)
		})
	}
}

func TestLostLedgerIsAnError(t *testing.T) {
	for name, reopen := range map[string]bool{"running host": false, "restarted host": true} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			b := newBench(t, handbook()[:2]...)
			ledger := filepath.Join(b.host.pairs[oldPair].directory, "ledger")
			entries, err := os.ReadDir(ledger)
			if err != nil {
				t.Fatal(err)
			}
			for _, e := range entries {
				if err = os.RemoveAll(filepath.Join(ledger, e.Name())); err != nil {
					t.Fatal(err)
				}
			}
			if reopen {
				b.reopen()
			}

			// Act
			_, opened := b.host.Open(t.Context(), "staff")
			followed := b.host.CatchUp(t.Context(), oldPair)

			// Assert
			if !errors.Is(opened, errIndex) || !errors.Is(followed, errIndex) {
				t.Fatalf("open %v, catch up %v", opened, followed)
			}
		})
	}
}

func TestLostPairIsNotReplacedByAnEmptyOne(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:2]...)
	b.switchToNew()
	for _, name := range []string{oldPair, newPair} {
		copied := filepath.Join(t.TempDir(), "root")
		if err := os.CopyFS(copied, os.DirFS(b.root)); err != nil {
			t.Fatal(err)
		}
		if err := os.RemoveAll(filepath.Join(copied, "pairs", name)); err != nil {
			t.Fatal(err)
		}

		// Act
		_, err := openHost(copied, oldPair, b.encoders(), b.limits)

		// Assert
		if !errors.Is(err, ragy.ErrProtocol) {
			t.Fatalf("%s: %v", name, err)
		}
	}
}

func TestNothingWaitsForAHungWriteWithoutALimit(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:2]...)
	b.catchUp(newPair)
	allowed := b.approve(asked())
	encoding, release := make(chan struct{}), make(chan struct{})
	b.old.set(func(context.Context, dense.Request) error { close(encoding); <-release; return nil }, nil)
	done := make(chan error, 1)
	go func() { done <- b.host.Write(t.Context(), handbook()[2]) }()
	<-encoding
	b.host.limits.MaxSwitch = 3 * time.Second // enough for the switch itself, so only the wait can spend it
	place := filepath.Join(t.TempDir(), "copy")

	// Act
	results := make(chan error, 2)
	go func() {
		ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
		defer cancel()
		results <- b.host.Copy(ctx, place)
		results <- b.host.Switch(t.Context(), allowed)
	}()
	for _, step := range []string{"copy", "switch"} {
		select {
		case err := <-results:
			if !errors.Is(err, context.DeadlineExceeded) {
				t.Errorf("%s: %v", step, err)
			}
		case <-time.After(10 * time.Second):
			t.Errorf("%s waits for the write", step)
		}
	}
	close(release)

	// Assert
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	b.active(oldPair)
}

func TestInterruptedCatchUpStillServesReads(t *testing.T) {
	// Arrange: the first of two changes is applied, the position is still the old one.
	b := newBench(t, handbook()[:2]...)
	b.old.set(failOn("Билеты"), nil)
	changed := vacation()
	changed.Text = "Отпуск теперь согласует директор."
	if err := b.host.journal.append(changed, b.limits.MaxIndexEntries); err != nil {
		t.Fatal(err)
	}
	if err := b.host.Write(t.Context(), handbook()[2]); !errors.Is(err, errStop) {
		t.Fatal(err)
	}

	// Act and assert
	b.sees("staff", "отпуск", "директор", true)
	b.reopen()
	b.old.set(nil, nil)
	b.catchUp(oldPair)
	b.sees("staff", "билеты для командировки", "Билеты", true)
}

func TestPublicationIsComparedWithTheJournal(t *testing.T) {
	// Arrange
	b := newBench(t, vacation())
	p := b.host.pairs[oldPair]
	snapshot, err := p.ledger.Load(t.Context(), corpus)
	if err != nil {
		t.Fatal(err)
	}
	good := published(snapshot, "vacation")
	c := b.host.journal.between(0, 1)[0]
	if !p.shows(good, c) {
		t.Fatal("the right publication was refused")
	}
	for name, damage := range map[string]func(*lifecycle.Manifest){
		"lost":           func(m *lifecycle.Manifest) { *m = lifecycle.Manifest{} },
		"withdrawn":      func(m *lifecycle.Manifest) { m.Tombstone = true },
		"revision":       func(m *lifecycle.Manifest) { m.Identity.Revision = "other" },
		"access":         func(m *lifecycle.Manifest) { m.Identity.Access = "other" },
		"transformation": func(m *lifecycle.Manifest) { m.Identity.Transformation = p.transformation(2) },
		"not ready":      func(m *lifecycle.Manifest) { m.Targets[0].State = lifecycle.TargetUnknown },
		"paragraphs":     func(m *lifecycle.Manifest) { m.Targets[0].Artifacts = m.Targets[0].Artifacts[:1] },
	} {
		// Act
		damaged := good
		damaged.Targets = slices.Clone(good.Targets)
		damage(&damaged)

		// Assert
		if p.shows(damaged, c) {
			t.Errorf("%s was accepted", name)
		}
	}
	if gone := (change{Position: 1, Document: document{Key: "vacation", Deleted: true}}); p.shows(good, gone) {
		t.Error("a removed document was accepted")
	}
}

func TestPublicationUnknownToTheJournalIsFound(t *testing.T) {
	for name, group := range map[string]string{"new group": "ghost", "known group": "staff"} {
		t.Run(name, func(t *testing.T) {
			// Arrange: a copy is published past the journal.
			b := newBench(t, vacation())
			b.catchUp(newPair)
			allowed := b.approve(asked())
			p := b.host.pairs[newPair]
			c := change{Position: 1, Document: document{Key: "unknown", Text: "Никто этого не писал.", Group: group}}
			vectors, err := p.encode(t.Context(), c)
			if err != nil {
				t.Fatal(err)
			}
			records, err := p.recordsOf(c, vectors)
			if err != nil {
				t.Fatal(err)
			}
			plan, err := p.plan(c, "", records)
			if err != nil {
				t.Fatal(err)
			}
			if err = p.publish(t.Context(), plan, records); err != nil {
				t.Fatal(err)
			}

			// Act
			verified := b.host.Verify(t.Context(), newPair)
			_, opened := b.host.openOn(t.Context(), newPair, group)
			followed := b.host.CatchUp(t.Context(), newPair)
			switched := b.host.Switch(t.Context(), allowed)

			// Assert
			for step, err := range map[string]error{
				"verify": verified, "open": opened, "catch up": followed, "switch": switched,
			} {
				if !errors.Is(err, errIndex) {
					t.Errorf("%s: %v", step, err)
				}
			}
			b.active(oldPair)
		})
	}
}

func TestFullIndexFinishesAnInterruptedCopy(t *testing.T) {
	// Arrange: the process stopped inside the last allowed Stage.
	b := small(t, 1, document{Key: "day", Text: "Сегодня первый день.", Group: "staff"})
	b.loseStage(newPair)
	err := b.host.CatchUp(t.Context(), newPair)
	if !errors.Is(err, errStop) {
		t.Fatal(err)
	}
	folder := b.copies(newPair)[0]
	if err = os.Rename(folder, filepath.Join(filepath.Dir(folder), stagePrefix+filepath.Base(folder))); err != nil {
		t.Fatal(err)
	}

	// Act
	b.reopen()
	b.catchUp(newPair)

	// Assert
	if err = b.host.Verify(t.Context(), newPair); err != nil {
		t.Fatal(err)
	}
}

// fullLedger refuses every write the way a full store does.
type fullLedger struct{ lifecycle.Store }

func (fullLedger) CompareSwap(context.Context, uint64, lifecycle.Snapshot) (lifecycle.Snapshot, error) {
	return lifecycle.Snapshot{}, lifecycle.ErrCapacity
}

func TestFullLedgerIsReportedAsFull(t *testing.T) {
	for name, c := range map[string]struct {
		change document
		opens  error
	}{
		"publication": {handbook()[1], nil},
		"removal":     {document{Key: "vacation", Deleted: true}, errBehind},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			b := newBench(t, vacation())
			p := b.host.pairs[oldPair]
			var err error
			if p.executor, err = newExecutor(fullLedger{p.ledger}, p.index); err != nil {
				t.Fatal(err)
			}
			at := p.at()

			// Act
			written := b.host.Write(t.Context(), c.change)
			reading, opened := b.host.Open(t.Context(), "staff")

			// Assert
			if !errors.Is(written, errFull) || !errors.Is(written, errBehind) || p.at() != at {
				t.Fatalf("write %v at %d", written, p.at())
			}
			if !errors.Is(opened, c.opens) {
				t.Fatalf("open %v, want %v", opened, c.opens)
			}
			if opened == nil {
				reading.Close()
			}
		})
	}
}

func TestVerifySeesWorkAheadOfThePosition(t *testing.T) {
	// Arrange: a document of a new group is published, the next one fails.
	b := newBench(t, vacation())
	b.catchUp(newPair)
	secret := handbook()[1]
	secret.Group = "finance"
	b.write(secret)
	b.write(handbook()[2])
	b.new.set(failOn("Билеты"), nil)

	// Act
	interrupted := b.host.CatchUp(t.Context(), newPair)
	ahead := b.host.Verify(t.Context(), newPair)
	b.new.set(nil, nil)
	b.catchUp(newPair)

	// Assert
	if !errors.Is(interrupted, errStop) || !errors.Is(ahead, errIndex) {
		t.Fatalf("catch up %v, verify %v", interrupted, ahead)
	}
	if err := b.host.Verify(t.Context(), newPair); err != nil {
		t.Fatal(err)
	}
}

func TestInterruptedCatchUpNeverOverfillsTheIndex(t *testing.T) {
	// Arrange: the source is at the limit. One document has shrunk, then another has grown,
	// and the first was edited once more, so its last change is the last in the journal.
	b := small(t, 6, handbook()[:3]...)
	shrunk, grown := handbook()[1], vacation()
	shrunk.Text = "Справку о болезни присылают сразу."
	grown.Text += "\n\nОтпуск переносят по заявлению."
	last := shrunk
	last.Text = "Справку о болезни присылают в тот же день."
	for _, d := range []document{shrunk, grown, last} {
		if err := b.host.journal.append(d, 6); err != nil {
			t.Fatal(err)
		}
	}
	for _, failing := range []string{"в тот же день", "по заявлению"} {
		// Act
		b.old.set(failOn(failing), nil)
		interrupted := b.host.CatchUp(t.Context(), oldPair)

		// Assert
		if !errors.Is(interrupted, errStop) {
			t.Fatalf("catch up %v", interrupted)
		}
		b.old.set(nil, nil)
		b.sees("staff", "отпуск", "согласуют", true)
	}
	b.catchUp(oldPair)
	b.sees("staff", "перенести отпуск", "по заявлению", true)
	if err := b.host.Verify(t.Context(), oldPair); err != nil {
		t.Fatal(err)
	}
}

func TestCancelledWriteIsNeverRecorded(t *testing.T) {
	b := newBench(t)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	for range 32 {
		if err := b.host.Write(ctx, vacation()); !errors.Is(err, context.Canceled) {
			t.Fatalf("error %v", err)
		}
	}
	if head := b.host.journal.head(); head != (mark{}) {
		t.Fatalf("recorded %+v", head)
	}
}

// A later, shorter change goes first, and the interrupted one still continues with the
// vectors it began with.
func TestInterruptedChangeSurvivesAnEarlierOne(t *testing.T) {
	for name, reopen := range map[string]bool{"same process": false, "restart": true} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			b := newBench(t, vacation(), handbook()[1])
			b.loseStage(oldPair)
			err := b.host.Write(t.Context(), handbook()[2])
			if !errors.Is(err, errStop) {
				t.Fatal(err)
			}
			if reopen {
				b.reopen()
			}
			shorter := vacation()
			shorter.Text = "Отпуск теперь согласует директор."
			b.old.set(nil, func(_ dense.Request, r *dense.Result) { r.Embeddings[0].Vector[0] += 0.5 })
			calls := b.old.called()

			// Act
			err = b.host.Write(t.Context(), shorter)

			// Assert
			if err != nil || b.old.called() != calls+1 {
				t.Fatalf("error %v, calls %d after %d", err, b.old.called(), calls)
			}
			b.old.set(nil, nil)
			b.sees("staff", "билеты для командировки", "Билеты", true)
			b.sees("staff", "отпуск", "директор", true)
			if err = b.host.Verify(t.Context(), oldPair); err != nil {
				t.Fatal(err)
			}
			left, err := os.ReadDir(filepath.Join(b.host.pairs[oldPair].directory, "pending"))
			if err != nil || len(left) != 0 {
				t.Fatalf("left %v, %v", left, err)
			}
		})
	}
}

func TestFirstChangeMayNeedNoVectors(t *testing.T) {
	b := newBench(t)
	b.write(document{Key: "unknown", Deleted: true})
	b.catchUp(newPair)
	if err := b.host.Verify(t.Context(), newPair); err != nil {
		t.Fatal(err)
	}
}

func TestInterruptedCreationOfAPairIsRepeated(t *testing.T) {
	// Arrange: a folder takes the place of one file.
	root := filepath.Join(t.TempDir(), "host")
	obstacle := filepath.Join(root, "pairs", newPair, "position.json", "x")
	if err := os.MkdirAll(obstacle, privateFolder); err != nil {
		t.Fatal(err)
	}
	encoders := map[string]dense.Embedder{
		oldPair: &fixtureEncoder{space: oldSpace(), features: words},
		newPair: &fixtureEncoder{space: newSpace(), features: trigrams},
	}

	// Act
	_, failed := openHost(root, oldPair, encoders, generous())
	if err := os.RemoveAll(filepath.Dir(obstacle)); err != nil {
		t.Fatal(err)
	}
	h, err := openHost(root, oldPair, encoders, generous())

	// Assert
	if failed == nil || err != nil {
		t.Fatalf("first %v, second %v", failed, err)
	}
	if err = h.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestCatchUpThatCameBeforeTheRetirementStops(t *testing.T) {
	// Arrange: both callers have found the pair, then it is retired.
	b := newBench(t, vacation())
	b.catchUp(newPair)
	if err := b.host.Switch(t.Context(), b.approve(asked())); err != nil {
		t.Fatal(err)
	}
	old, err := b.host.pair(oldPair)
	if err != nil {
		t.Fatal(err)
	}
	if err = b.host.Retire(oldPair); err != nil {
		t.Fatal(err)
	}
	b.write(handbook()[1])
	at, calls := old.at(), b.old.called()

	// Act
	followed, verified := old.follow(t.Context()), old.verify(t.Context())

	// Assert
	if !errors.Is(followed, errRetired) || !errors.Is(verified, errRetired) {
		t.Fatalf("follow %v, verify %v", followed, verified)
	}
	if old.at() != at || b.old.called() != calls {
		t.Fatal("a retired pair was written")
	}
}
