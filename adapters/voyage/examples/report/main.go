//go:build darwin || linux

// Command report indexes tables with contextual embeddings: a row is encoded together with its
// title and neighbours, separately for every group of readers.
package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http/httptest"
	"os"
	"slices"
)

func main() {
	if err := run(context.Background(), os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

const (
	board = "board"
	staff = "staff"
)

func north(revenue string) report {
	return report{Name: "north", Title: "North 2026, million EUR", Rows: []row{
		{Key: "revenue", Text: revenue, Groups: []string{board, staff}},
		{Key: "costs", Text: "Costs 7", Groups: []string{board, staff}},
		{Key: "bonus", Text: "Bonus 3", Groups: []string{board}},
	}}
}

func south() report {
	return report{Name: "south", Title: "South 2026, thousand USD", Rows: []row{
		{Key: "revenue", Text: "Revenue 12", Groups: []string{board, staff}},
		{Key: "costs", Text: "Costs 7", Groups: []string{board, staff}},
	}}
}

func run(ctx context.Context, out io.Writer) (err error) {
	remote := &service{}
	server := httptest.NewServer(remote)
	defer server.Close()
	directory, err := os.MkdirTemp("", "ragy-report-")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(directory)) }()
	client, err := newClient("local", server.URL)
	if err != nil {
		return err
	}
	h, err := newHost(directory, client)
	if err != nil {
		return err
	}
	return show(ctx, out, h, remote)
}

func show(ctx context.Context, out io.Writer, h *host, remote *service) error {
	if err := errors.Join(h.replace(north("Revenue 12")), h.replace(south())); err != nil {
		return err
	}
	for _, step := range []func() error{
		func() error { return update(ctx, out, h, remote, "first index") },
		func() error { return ask(ctx, out, h, "revenue of North") },
		func() error { return ask(ctx, out, h, "revenue of South") },
		func() error { return change(ctx, out, h) },
		func() error { remote.take(); return update(ctx, out, h, remote, "second index") },
		func() error { return ask(ctx, out, h, "revenue of North") },
	} {
		if err := step(); err != nil {
			return err
		}
	}
	_, err := fmt.Fprintln(out, "quality, price and live provider: NOT_RUN")
	return err
}

func change(ctx context.Context, out io.Writer, h *host) error {
	if err := h.replace(north("Revenue 14")); err != nil {
		return err
	}
	if _, err := h.open(ctx, staff); !errors.Is(err, errBehind) {
		return errors.Join(errors.New("an old context is still open"), err)
	}
	_, err := fmt.Fprintln(out, "one row of North changed: reading is closed")
	return err
}

func update(ctx context.Context, out io.Writer, h *host, remote *service, name string) error {
	if err := h.update(ctx); err != nil {
		return err
	}
	groups, calls := remote.take()
	_, err := fmt.Fprintf(out, "%s: requests=%d contexts=%d chunks=%d\n",
		name, calls, len(groups), len(slices.Concat(groups...)))
	return err
}

func ask(ctx context.Context, out io.Writer, h *host, question string) error {
	read, err := h.open(ctx, staff)
	if err != nil {
		return err
	}
	lines, err := h.find(ctx, read, question, 1)
	if err != nil {
		return err
	}
	for _, l := range lines {
		if _, err = fmt.Fprintf(out, "  %q -> %s | %s\n", question, l.Title, l.Row); err != nil {
			return err
		}
	}
	return nil
}
