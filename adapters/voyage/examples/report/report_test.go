//go:build darwin || linux

package main

import (
	"context"
	"errors"
	"fmt"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/lifecycle"
)

func start(t *testing.T) (*host, *service, string) {
	t.Helper()
	remote := &service{}
	server := httptest.NewServer(remote)
	t.Cleanup(server.Close)
	client, err := newClient("local", server.URL)
	if err != nil {
		t.Fatal(err)
	}
	directory := t.TempDir()
	h, err := newHost(directory, client)
	if err != nil {
		t.Fatal(err)
	}
	must(t, h.replace(north("Revenue 12")), h.replace(south()), h.update(t.Context()))
	return h, remote, directory
}

func must(t *testing.T, errs ...error) {
	t.Helper()
	if err := errors.Join(errs...); err != nil {
		t.Fatal(err)
	}
}

func open(t *testing.T, h *host, group string) access.Binding {
	t.Helper()
	read, err := h.open(t.Context(), group)
	must(t, err)
	return read
}

// all returns every line that a group can find.
func all(t *testing.T, h *host, group string) []string {
	t.Helper()
	lines, err := h.find(t.Context(), open(t, h, group), "revenue costs bonus", maxRecords)
	must(t, err)
	var out []string
	for _, l := range lines {
		out = append(out, l.Report+": "+l.Row)
	}
	slices.Sort(out)
	return out
}

func published(t *testing.T, h *host) map[string]lifecycle.Manifest {
	t.Helper()
	snapshot, err := h.ledger.Load(t.Context(), corpus)
	must(t, err)
	return latest(snapshot)
}

func TestEqualRowsKeepTheirTitles(t *testing.T) {
	// Arrange
	h, _, _ := start(t)
	for question, want := range map[string]line{
		"revenue of North": {Report: "north", Title: "North 2026, million EUR", Row: "Revenue 12"},
		"revenue of South": {Report: "south", Title: "South 2026, thousand USD", Row: "Revenue 12"},
	} {
		// Act
		lines, err := h.find(t.Context(), open(t, h, staff), question, 1)
		// Assert
		if err != nil || !slices.Equal(lines, []line{want}) {
			t.Errorf("%s: %+v, %v", question, lines, err)
		}
	}
}

func TestContextHasOneReportAndOneGroup(t *testing.T) {
	// Arrange / Act
	h, remote, _ := start(t)

	// Assert: the row of the board is in no context of the staff.
	groups, calls := remote.take()
	want := [][]string{
		{"North 2026, million EUR", "Revenue 12", "Costs 7", "Bonus 3"},
		{"North 2026, million EUR", "Revenue 12", "Costs 7"},
		{"South 2026, thousand USD", "Revenue 12", "Costs 7"},
		{"South 2026, thousand USD", "Revenue 12", "Costs 7"},
	}
	if calls != 2 || !reflect.DeepEqual(groups, want) {
		t.Fatal(calls, groups)
	}
	if got := all(t, h, staff); !slices.Equal(got, []string{
		"north: Costs 7", "north: Revenue 12", "south: Costs 7", "south: Revenue 12",
	}) {
		t.Fatal(got)
	}
	if got := all(t, h, board); !slices.Contains(got, "north: Bonus 3") {
		t.Fatal(got)
	}
	if got := all(t, h, "guest"); len(got) != 0 {
		t.Fatal(got)
	}
}

func TestHiddenRowDoesNotTouchOthers(t *testing.T) {
	// Arrange
	h, remote, _ := start(t)
	before, read := published(t, h), open(t, h, staff)
	remote.take()
	changed := north("Revenue 12")
	changed.Rows[2].Text = "Bonus 4"

	// Act
	must(t, h.replace(changed))

	// Assert: the staff goes on, the board waits.
	must(t, read.Check(t.Context()))
	if _, err := h.open(t.Context(), board); !errors.Is(err, errBehind) {
		t.Fatal(err)
	}
	must(t, h.update(t.Context()), read.Check(t.Context()))
	groups, _ := remote.take()
	if len(groups) != 1 || !slices.Contains(groups[0], "Bonus 4") {
		t.Fatal(groups)
	}
	name := fingerprint([]string{"north", staff})
	if after := published(t, h); !reflect.DeepEqual(before[name], after[name]) {
		t.Fatal("the publication of the staff has changed")
	}
}

func TestChangedNeighbourRenewsTheWholeContext(t *testing.T) {
	// Arrange
	h, remote, _ := start(t)
	before, read := published(t, h), open(t, h, staff)
	remote.take()

	// Act
	must(t, h.replace(north("Revenue 14")))

	// Assert: the earlier read gives nothing and asks nothing.
	if lines, err := h.find(t.Context(), read, "costs", 1); !errors.Is(err, errBehind) || lines != nil {
		t.Fatal(lines, err)
	}
	if _, err := h.open(t.Context(), staff); !errors.Is(err, errBehind) {
		t.Fatal(err)
	}
	if _, calls := remote.take(); calls != 0 {
		t.Fatal("a closed read has sent a question")
	}

	// Act
	must(t, h.update(t.Context()))

	// Assert: every chunk of both contexts is encoded again, and South is not.
	groups, calls := remote.take()
	if calls != 1 || !reflect.DeepEqual(groups, [][]string{
		{"North 2026, million EUR", "Revenue 14", "Costs 7", "Bonus 3"},
		{"North 2026, million EUR", "Revenue 14", "Costs 7"},
	}) {
		t.Fatal(calls, groups)
	}
	after := published(t, h)
	for _, group := range []string{staff, board} {
		name := fingerprint([]string{"north", group})
		if before[name].Identity.Transformation == after[name].Identity.Transformation {
			t.Errorf("%s has the old context", group)
		}
	}
	if got := all(
		t,
		h,
		staff,
	); slices.Contains(got, "north: Revenue 12") ||
		!slices.Contains(got, "north: Revenue 14") {
		t.Fatal(got)
	}
	// The earlier read stays closed after the update too.
	if err := read.Check(t.Context()); !errors.Is(err, errBehind) {
		t.Fatal(err)
	}
}

func TestLostRightAndRemoval(t *testing.T) {
	// Arrange
	h, remote, _ := start(t)
	read := open(t, h, staff)
	remote.take()
	revoked := north("Revenue 12")
	revoked.Rows[1].Groups = []string{board}

	// Act
	must(t, h.replace(revoked))

	// Assert
	if err := read.Check(t.Context()); !errors.Is(err, errBehind) {
		t.Fatal(err)
	}
	must(t, h.update(t.Context()))
	groups, _ := remote.take()
	if !reflect.DeepEqual(groups, [][]string{{"North 2026, million EUR", "Revenue 12"}}) {
		t.Fatal(groups)
	}
	if got := all(t, h, staff); slices.Contains(got, "north: Costs 7") {
		t.Fatal(got)
	}

	// Act: the report is gone.
	remote.take()
	must(t, h.replace(report{Name: "north"}), h.update(t.Context()))

	// Assert
	if _, calls := remote.take(); calls != 0 {
		t.Fatal("a removal has asked the service")
	}
	for _, group := range []string{staff, board} {
		if got := all(t, h, group); !slices.Equal(got, []string{"south: Costs 7", "south: Revenue 12"}) {
			t.Errorf("%s: %v", group, got)
		}
	}
	withdrawn := published(t, h)
	must(t, h.update(t.Context()))
	if !reflect.DeepEqual(published(t, h), withdrawn) {
		t.Error("the report is withdrawn twice")
	}
}

func TestFailedServiceKeepsThePublication(t *testing.T) {
	// Arrange
	h, remote, _ := start(t)
	before := published(t, h)
	must(t, h.replace(north("Revenue 14")))
	remote.setFail(true)

	// Act
	err := h.update(t.Context())

	// Assert: the earlier publication is whole, but it is closed.
	if err == nil || !reflect.DeepEqual(published(t, h), before) {
		t.Fatal("the publication has changed", err)
	}
	if _, err = h.open(t.Context(), staff); !errors.Is(err, errBehind) {
		t.Fatal(err)
	}

	// Act: the earlier text returns.
	remote.take()
	must(t, h.replace(north("Revenue 12")), h.update(t.Context()))

	// Assert: it is open again and has cost nothing.
	if _, calls := remote.take(); calls != 0 {
		t.Fatal(calls)
	}
	remote.setFail(false)
	if got := all(t, h, staff); !slices.Contains(got, "north: Revenue 12") {
		t.Fatal(got)
	}
}

func TestFailedWriteKeepsTheVectors(t *testing.T) {
	// Arrange
	h, remote, directory := start(t)
	before := published(t, h)
	remote.take()
	must(t, h.replace(north("Revenue 14")))
	index := filepath.Join(directory, "index")
	aside := index + "-aside"
	must(t, os.Rename(index, aside), os.WriteFile(index, nil, 0o600))

	// Act
	err := h.update(t.Context())

	// Assert
	if err == nil || !reflect.DeepEqual(published(t, h), before) {
		t.Fatal("the publication has changed", err)
	}
	must(t, os.Remove(index), os.Rename(aside, index), h.update(t.Context()))
	if _, calls := remote.take(); calls != 1 {
		t.Fatal("the repeat has asked again", calls)
	}
	if got := all(t, h, staff); !slices.Contains(got, "north: Revenue 14") {
		t.Fatal(got)
	}
}

func TestEditAfterAFailedWrite(t *testing.T) {
	// Arrange
	h, _, directory := start(t)
	must(t, h.replace(north("Revenue 14")))
	index := filepath.Join(directory, "index")
	aside := index + "-aside"
	must(t, os.Rename(index, aside), os.WriteFile(index, nil, 0o600))
	if h.update(t.Context()) == nil {
		t.Fatal("the write has not failed")
	}
	must(t, os.Remove(index), os.Rename(aside, index))

	// Act
	must(t, h.replace(north("Revenue 15")), h.update(t.Context()))

	// Assert
	got := all(t, h, staff)
	if !slices.Contains(got, "north: Revenue 15") || slices.Contains(got, "north: Revenue 14") {
		t.Fatal(got)
	}
}

func TestDamagedReportIsRefused(t *testing.T) {
	h, _, _ := start(t)
	for name, change := range map[string]func(*report){
		"empty row":    func(r *report) { r.Rows[0].Text = "" },
		"empty title":  func(r *report) { r.Title = " " },
		"repeated key": func(r *report) { r.Rows[1].Key = "revenue" },
		"title key":    func(r *report) { r.Rows[1].Key = titleKey },
		"two rights":   func(r *report) { r.Rows[1].Groups = []string{staff, staff} },
	} {
		// Arrange
		r := north("Revenue 14")
		change(&r)
		// Act
		err := h.replace(r)
		// Assert
		if err == nil || !slices.Contains(all(t, h, staff), "north: Revenue 12") {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestOutput(t *testing.T) {
	// Arrange
	readme, err := os.ReadFile("README.md")
	must(t, err)
	var out strings.Builder
	// Act
	err = run(t.Context(), &out)
	// Assert
	if err != nil || !strings.Contains(string(readme), "```text\n"+out.String()+"```") {
		t.Fatalf("%v\n%s", err, out.String())
	}
}

// Every earlier state may come back after it was replaced or withdrawn.
func TestEarlierStateReturns(t *testing.T) {
	revoked := north("Revenue 12")
	for i := range revoked.Rows {
		revoked.Rows[i].Groups = []string{board}
	}
	for name, between := range map[string]report{
		"another text": north("Revenue 14"), "removed": {Name: "north"}, "lost right": revoked,
	} {
		for _, text := range []string{"Revenue 12", "Revenue 15"} {
			t.Run(name+", "+text, func(t *testing.T) {
				// Arrange
				h, remote, _ := start(t)
				for range 2 {
					must(t, h.replace(between), h.update(t.Context()))

					// Act: South changes too and must not wait for ever.
					other := south()
					other.Rows[1].Text = "Costs 8"
					must(t, h.replace(north(text)), h.replace(other), h.update(t.Context()))

					// Assert
					want := []string{"north: Costs 7", "north: " + text, "south: Costs 8", "south: Revenue 12"}
					if got := all(t, h, staff); !slices.Equal(got, want) {
						t.Fatal(got)
					}
					remote.take()
					must(t, h.update(t.Context()))
					if _, calls := remote.take(); calls != 0 {
						t.Fatal("a finished update has asked again")
					}
				}
			})
		}
	}
}

func TestReturnToAFailedText(t *testing.T) {
	// Arrange: the copy of 14 was planned but not written.
	h, _, directory := start(t)
	must(t, h.replace(north("Revenue 14")))
	index := filepath.Join(directory, "index")
	aside := index + "-aside"
	must(t, os.Rename(index, aside), os.WriteFile(index, nil, 0o600))
	if h.update(t.Context()) == nil {
		t.Fatal("the write has not failed")
	}
	must(t, os.Remove(index), os.Rename(aside, index))
	must(t, h.replace(north("Revenue 12")), h.update(t.Context()))

	// Act: 14 is encoded again and gets other numbers.
	must(t, h.replace(north("Revenue 14")), h.update(t.Context()))

	// Assert
	if got := all(t, h, staff); !slices.Contains(got, "north: Revenue 14") {
		t.Fatal(got)
	}
}

func TestEditDuringTheQuestion(t *testing.T) {
	// Arrange
	h, remote, _ := start(t)
	read := open(t, h, staff)
	remote.onCall = func() { must(t, h.replace(north("Revenue 14"))) }

	// Act
	lines, err := h.find(t.Context(), read, "revenue", maxRecords)

	// Assert
	if !errors.Is(err, errBehind) || lines != nil {
		t.Fatal(lines, err)
	}
}

func readOnce(ctx context.Context, h *host) error {
	read, err := h.open(ctx, staff)
	if err != nil {
		return err
	}
	_, err = h.find(ctx, read, "revenue", maxRecords)
	return err
}

func TestEditsAndReadsTogether(t *testing.T) {
	// Arrange
	h, _, _ := start(t)
	var writers, readers sync.WaitGroup
	var written atomic.Bool

	// Act
	for i := range 3 {
		writers.Go(func() {
			for step := range 4 {
				// Only the board sees this row, so the staff reads all the time.
				edited := north("Revenue 12")
				edited.Rows[2].Text = fmt.Sprintf("Bonus %d.%d", i, step)
				if err := errors.Join(h.replace(edited), h.update(t.Context())); err != nil {
					t.Error(err)
				}
			}
		})
		readers.Go(func() {
			for !written.Load() {
				if err := readOnce(t.Context(), h); err != nil {
					t.Error(err)
				}
			}
		})
	}
	writers.Wait()
	written.Store(true)
	readers.Wait()

	// Assert: the last edit can always be published.
	must(t, h.replace(north("Revenue 16")), h.update(t.Context()))
	if got := all(t, h, staff); !slices.Contains(got, "north: Revenue 16") || slices.Contains(got, "north: Bonus 3") {
		t.Fatal(got)
	}
}

func TestSearchAndWriteWaitForEachOther(t *testing.T) {
	// Arrange
	h, _, _ := start(t)
	for name, tc := range map[string]struct {
		hold, release func()
		act           func() error
	}{
		"search":   {h.files.Lock, h.files.Unlock, func() error { return readOnce(t.Context(), h) }},
		"withdraw": {h.files.RLock, h.files.RUnlock, func() error { return h.update(t.Context()) }},
		"publish":  {h.files.RLock, h.files.RUnlock, func() error { return h.update(t.Context()) }},
	} {
		t.Run(name, func(t *testing.T) {
			switch name {
			case "search":
				must(t, h.update(t.Context()))
			case "withdraw":
				must(t, h.replace(north("Revenue 12")), h.update(t.Context()), h.replace(report{Name: "north"}))
			case "publish":
				must(t, h.replace(north("Revenue 14")), h.update(t.Context()), h.replace(north("Revenue 15")))
			}
			done := make(chan error, 1)

			// Act
			tc.hold()
			go func() { done <- tc.act() }()

			// Assert
			select {
			case err := <-done:
				tc.release()
				t.Fatal("it has not waited", err)
			case <-time.After(2 * time.Second):
				tc.release()
			}
			must(t, <-done)
		})
	}
}
