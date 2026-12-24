//go:build darwin || linux

// Command migration moves an index from gemini-embedding-001 to gemini-embedding-2 and back.
// It talks to a server inside this process, so it needs no key and no network.
package main

import (
	"context"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"slices"
)

const (
	staff    = "staff"
	managers = "managers"

	vacation = "vacation"
	sick     = "sick"
	travel   = "travel"
	parking  = "parking"
)

func titles() map[string]string {
	return map[string]string{vacation: "Vacation", sick: "Sick leave", travel: "Travel", parking: "Parking"}
}

// handbook is invented.
func handbook() []document {
	return []document{
		{Key: vacation, Title: titles()[vacation], Group: staff, Text: "Vacation is approved by the head of the team."},
		{Key: sick, Title: titles()[sick], Group: staff, Text: "A sick note is sent on the first day."},
		{Key: travel, Title: titles()[travel], Group: staff, Text: "Travel tickets are bought by the assistant."},
		{Key: parking, Title: titles()[parking], Group: staff, Text: "Parking places are given by the office manager."},
	}
}

// changes edit one document, remove another and take a right away from the staff.
func changes() []document {
	return []document{
		{
			Key: vacation, Title: titles()[vacation], Group: staff,
			Text: "Vacation is approved by the head of the team within two days.",
		},
		{Key: sick, Deleted: true},
		{Key: travel, Title: titles()[travel], Group: managers, Text: "Travel tickets are bought by the assistant."},
	}
}

func questions() []question {
	return []question{
		{
			Text: "who approves vacation", Group: staff,
			Key: vacation, Title: titles()[vacation], Quote: "approved by the head of the team",
		},
		{
			Text: "who gives parking places", Group: staff,
			Key: parking, Title: titles()[parking], Quote: "given by the office manager",
		},
	}
}

// questionsAfter also ask for what must be gone.
func questionsAfter() []question {
	return append(questions(),
		question{Text: "sick note", Group: staff, Hidden: sick},
		question{Text: "travel tickets", Group: staff, Hidden: travel},
		question{
			Text: "travel tickets", Group: managers,
			Key: travel, Title: titles()[travel], Quote: "bought by the assistant",
		},
	)
}

func main() {
	directory, err := os.MkdirTemp("", "gemini-migration-")
	if err != nil {
		log.Fatal(err)
	}
	err = run(context.Background(), directory, os.Stdout)
	if removeErr := os.RemoveAll(directory); err == nil {
		err = removeErr
	}
	if err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, directory string, out io.Writer) error {
	address, stop, err := newService().start(ctx)
	if err != nil {
		return err
	}
	defer stop()
	sdk, err := localSDK(ctx, address)
	if err != nil {
		return err
	}
	first, err := openPair(filepath.Join(directory, "old"), sdk, oldModel)
	if err != nil {
		return err
	}
	second, err := openPair(filepath.Join(directory, "new"), sdk, newModel)
	if err != nil {
		return err
	}
	h := openHost(first)
	if err = h.change(ctx, handbook()...); err != nil {
		return err
	}
	report := func(step string, p *pair, answers []answer) {
		s := p.encoder.spent()
		_, _ = fmt.Fprintf(out, "%-8s %-20s answers=%d calls=%d documents=%d questions=%d tokens=%d unknown_calls=%d\n",
			step, p.name, len(answers), s.Calls, s.Documents, s.Questions, s.KnownTokens, s.UnknownCalls)
	}

	// 1. The new index is built beside the old one, and the readers stay where they are.
	if err = h.build(ctx, second); err != nil {
		return err
	}
	report("built", second, nil)

	// 2. The source goes on changing. Only the active pair gets these changes now.
	if err = h.change(ctx, changes()...); err != nil {
		return err
	}
	before, err := h.check(ctx, first, questionsAfter())
	if err != nil {
		return err
	}
	report("checked", first, before)

	// 3. The new pair takes the rest, is compared with the source and is then selected.
	after, err := h.move(ctx, second, questionsAfter())
	if err != nil {
		return err
	}
	report("switched", second, after)
	if !slices.Equal(before, after) {
		return errAnswer
	}
	_, _ = fmt.Fprintln(out, "both models gave the same documents, metadata and quotes")

	// 4. A document is removed after the switch. The way back applies it first.
	if err = h.change(ctx, document{Key: parking, Deleted: true}); err != nil {
		return err
	}
	control := questionsAfter()
	control[1] = question{Text: "who gives parking places", Group: staff, Hidden: parking}
	back, err := h.rollback(ctx, control)
	if err != nil {
		return err
	}
	report("returned", first, back)
	_, err = fmt.Fprintln(out, "quality, price and live providers: NOT_RUN")
	return err
}
