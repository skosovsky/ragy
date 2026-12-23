//go:build darwin || linux

package spaceswitch

import (
	"encoding/json"
	"os"
	"testing"
	"time"
)

// TestMigrationReport measures the whole move with the limits that the contract fixed
// before the first run. RAGY_SPACE_REPORT names a file for the numbers.
func TestMigrationReport(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()...)
	b.host.limits = generous()
	report := map[string]any{"documents": len(handbook()), "questions": len(questions()), "limits": b.host.limits}
	timed := func(name string, step func() error) {
		t.Helper()
		started := time.Now()
		if err := step(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		report[name+"_ms"] = time.Since(started).Milliseconds()
	}
	directory := ""

	// Act
	timed("copy", func() error { directory = b.copied(); return nil })
	var proof receipt
	timed("restore", func() error {
		var err error
		proof, err = b.restore(directory)
		return err
	})
	timed("build", func() error { return b.host.CatchUp(t.Context(), newPair) })
	report["build_spent"] = b.host.pairs[newPair].spent()
	changed := vacation()
	changed.Text = "Отпуск согласуют с руководителем за месяц до начала.\n\nПеренесённые дни больше не сгорают."
	b.write(changed)
	b.write(document{Key: "fire", Deleted: true})
	moved := handbook()[3]
	moved.Group = "finance"
	b.write(moved)
	timed("catch_up", func() error { return b.host.CatchUp(t.Context(), newPair) })
	allowed, err := b.host.Approve(t.Context(), newPair, proof, questions())
	if err != nil {
		t.Fatal(err)
	}
	last := handbook()[4]
	last.Text += "\n\nСтарый ноутбук сдают в день замены."
	b.write(last)
	timed("switch", func() error { return b.host.Switch(t.Context(), allowed) })
	b.write(document{Key: "medical", Deleted: true})
	timed("rollback", func() error { return b.host.Rollback(t.Context()) })

	// Assert
	b.active(oldPair)
	b.sees("staff", "полис страхования", "Полис", false)
	for _, name := range []string{oldPair, newPair} {
		b.catchUp(name)
		if err = b.host.Verify(t.Context(), name); err != nil {
			t.Fatal(err)
		}
		bytes, sizeErr := b.host.pairs[name].size()
		if sizeErr != nil {
			t.Fatal(sizeErr)
		}
		report[name] = map[string]any{
			"bytes":    bytes,
			"spent":    b.host.pairs[name].spent(),
			"position": b.host.pairs[name].at(),
		}
	}
	info, err := os.Stat(b.root + "/journal.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	report["journal_bytes"], report["receipt"] = info.Size(), proof
	report["quality_old"], report["quality_new"] = allowed.Old, allowed.New
	report["recall_old"], report["recall_new"] = allowed.Old.recall(), allowed.New.recall()
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s", data)
	if name := os.Getenv("RAGY_SPACE_REPORT"); name != "" {
		if err = os.WriteFile(name, append(data, '\n'), privateFile); err != nil {
			t.Fatal(err)
		}
	}
}
