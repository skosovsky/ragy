//go:build darwin || linux

package spaceswitch

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
)

func TestJournalSurvivesATornLine(t *testing.T) {
	// Arrange
	b := newBench(t, handbook()[:2]...)
	head := b.host.journal.head()
	if err := b.host.Close(); err != nil {
		t.Fatal(err)
	}
	name := filepath.Join(b.root, "journal.jsonl")
	data, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}

	// Act: the process died inside the third line.
	if err = os.WriteFile(name, append(data, `{"position":3,"docu`...), privateFile); err != nil {
		t.Fatal(err)
	}
	b.open()

	// Assert
	if got := b.host.journal.head(); got != head {
		t.Fatalf("head %+v, want %+v", got, head)
	}
	b.write(handbook()[2])
	b.reopen()
	if got := b.host.journal.head(); got.Position != 3 {
		t.Fatalf("head %+v", got)
	}
	b.sees("staff", "билеты для командировки", "секретарь", true)
}

func TestDamagedJournalStopsTheHost(t *testing.T) {
	for name, damage := range map[string]func(string) string{
		"changed text": func(s string) string { return strings.Replace(s, "отпуск", "Отпуск", 1) },
		"lost line":    func(s string) string { return s[strings.Index(s, "\n")+1:] },
		"swapped":      func(s string) string { l := strings.SplitAfter(s, "\n"); return l[1] + l[0] },
		"not json":     func(s string) string { return s + "x\n" },
		"shortened":    func(s string) string { return s[:strings.Index(s, "\n")+1] },
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			first, second := vacation(), handbook()[1]
			first.Text = "отпуск согласуют"
			b := newBench(t, first, second)
			if err := b.host.Close(); err != nil {
				t.Fatal(err)
			}
			file := filepath.Join(b.root, "journal.jsonl")
			data, err := os.ReadFile(file)
			if err != nil {
				t.Fatal(err)
			}

			// Act
			if err = os.WriteFile(file, []byte(damage(string(data))), privateFile); err != nil {
				t.Fatal(err)
			}
			_, err = openHost(b.root, oldPair, b.encoders(), b.limits)

			// Assert
			if !errors.Is(err, ragy.ErrProtocol) {
				t.Fatalf("error %v", err)
			}
		})
	}
}

func TestInvalidDocumentIsNotRecorded(t *testing.T) {
	b := newBench(t, vacation())
	head := b.host.journal.head()
	for name, d := range map[string]document{
		"no key":       {Text: "x", Group: "staff"},
		"no group":     {Key: "a", Text: "x"},
		"no text":      {Key: "a", Text: " \n\n ", Group: "staff"},
		"invalid text": {Key: "a", Text: "\xff", Group: "staff"},
		"invalid key":  {Key: "\xff", Text: "x", Group: "staff"},
		"long text":    {Key: "a", Text: strings.Repeat("x", maxDocumentBytes+1), Group: "staff"},
		"long key":     {Key: strings.Repeat("x", maxNameBytes+1), Text: "x", Group: "staff"},
	} {
		if err := b.host.Write(t.Context(), d); !errors.Is(err, ragy.ErrInvalidArgument) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if b.host.journal.head() != head {
		t.Fatal("a refused document moved the journal")
	}
}

func TestTheLargestDocumentFitsTheIndex(t *testing.T) {
	// Arrange
	b := newBench(t, vacation())
	part := strings.Repeat("я", (maxDocumentBytes/maxParagraphs-2)/2)
	largest := document{Key: strings.Repeat("k", maxNameBytes-len("staff")), Group: "staff",
		Text: strings.TrimSpace(strings.Repeat(part+"\n\n", maxParagraphs))}
	parts, long, name := largest, largest, largest
	parts.Text = strings.Repeat("я\n\n", maxParagraphs+1)
	long.Text = strings.Repeat("я", maxDocumentBytes/2+1)
	name.Key += "k"

	// Act
	b.write(largest)

	// Assert
	head := b.host.journal.head()
	for _, refused := range []document{parts, long, name} {
		if err := b.host.Write(t.Context(), refused); !errors.Is(err, ragy.ErrInvalidArgument) {
			t.Fatalf("error %v", err)
		}
	}
	if b.host.journal.head() != head || b.host.pairs[oldPair].at() != head.Position {
		t.Fatal("a refused document changed the journal")
	}
	if err := b.host.Verify(t.Context(), oldPair); err != nil {
		t.Fatal(err)
	}
}

func TestOneProcessOwnsTheRoot(t *testing.T) {
	b := newBench(t, vacation())
	if _, err := openHost(b.root, oldPair, b.encoders(), b.limits); !errors.Is(err, errBusy) {
		t.Fatalf("error %v", err)
	}
}
