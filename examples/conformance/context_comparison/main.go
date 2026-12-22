// Command context_comparison measures what a heading path in the index, a window
// of neighboring chunks and a retained parent add to the delivered evidence.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/chunking"
	"github.com/skosovsky/ragy/retrieval"
)

const reportMode = 0o600

func main() {
	if err := run(context.Background(), os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(ctx context.Context, args []string) error {
	flags := flag.NewFlagSet("context_comparison", flag.ContinueOnError)
	dataset := flags.String("dataset", "datasets/context-v1", "dataset directory")
	split := flags.String("split", "dev", "dev or holdout")
	output := flags.String("output", "", "report file")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *output == "" || flags.NArg() != 0 {
		return errors.New("-output is required")
	}
	in, err := load(*dataset, *split)
	if err != nil {
		return err
	}
	h, err := newHost(ctx, in.Documents)
	if err != nil {
		return err
	}
	if err = checkParts(h.store, in.Queries); err != nil {
		return err
	}
	var rows []row
	for _, q := range in.Queries {
		for _, profile := range profiles() {
			rows = append(rows, h.answer(ctx, q, profile, allow))
		}
	}
	data, err := json.MarshalIndent(evaluate(*split, rows), "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(*output, append(data, '\n'), reportMode)
}

func allow(ctx context.Context, _ access.Snapshot) error { return ctx.Err() }

// answer runs one profile. A failure keeps the attempt but none of its evidence.
func (h *host) answer(ctx context.Context, q rentalQuery, profile string, authority access.AuthorityFunc) row {
	started := time.Now()
	out, err := h.attempt(ctx, q, profile, authority)
	if err != nil {
		out = row{Outcome: outcomeFailed, Error: err.Error()}
	}
	out.Query, out.Profile, out.Elapsed = q.ID, profile, time.Since(started)
	return out
}

func (h *host) attempt(
	ctx context.Context,
	q rentalQuery,
	profile string,
	authority access.AuthorityFunc,
) (row, error) {
	policy, mode := profilePolicy(profile)
	read, err := h.bind(q.Scope, authority)
	if err != nil {
		return row{}, err
	}
	hits, err := h.search(ctx, read, q, policy)
	if err != nil {
		return row{}, err
	}
	built, err := assembler{host: h, read: read, parts: q.Parts}.assemble(ctx, hits, mode)
	if err != nil {
		return row{}, err
	}
	falseQuotes, err := verify(ctx, h, read, built, q.Parts)
	if err != nil {
		return row{}, err
	}
	out := row{
		Outcome: outcomeComplete, Hits: hits, Windows: built.windows, Missing: built.missing,
		Skipped: built.skipped, RequestBytes: built.report.Used, FalseQuotes: falseQuotes,
		Lookups: built.lookups, Checks: built.checks, Parts: partStates(built, q.Parts),
		AccessViolations: h.violations(built.windows, q.Scope),
	}
	return out, nil
}

// violations checks delivered windows against the corpus, not against the binding.
func (h *host) violations(windows []window, scope string) int {
	n := 0
	for _, w := range windows {
		if !readable(h.store[w.Document].scope, scope) {
			n++
		}
	}
	return n
}

// profilePolicy changes exactly one thing relative to the single profile.
func profilePolicy(profile string) (indexPolicy, expansion) {
	switch profile {
	case profilePath:
		return withHeadingPath, expandNone
	case profileNeighbors:
		return chunking.OriginalIndexText[struct{}], expandNeighbors
	case profileParent:
		return chunking.OriginalIndexText[struct{}], expandParent
	default:
		return chunking.OriginalIndexText[struct{}], expandNone
	}
}

func (h *host) search(
	ctx context.Context,
	read access.Binding,
	q rentalQuery,
	policy indexPolicy,
) ([]hit, error) {
	index, err := h.index(ctx, read, policy)
	if err != nil {
		return nil, err
	}
	found, err := index.Retrieve(ctx, retrieval.Query[struct{}]{
		Read: read, Text: q.Text, Options: retrieval.RetrieveOptions{TopK: searchTopK},
	})
	if err != nil {
		return nil, err
	}
	hits := []hit{}
	for _, d := range found.Documents() {
		hits = append(hits, hit{Document: d.Meta.Document, Chunk: d.Meta.Chunk})
	}
	return hits, nil
}

// partStates reads the final request only. A found or packed ID is not evidence.
func partStates(a assembled, parts []rentalPart) []partState {
	out := make([]partState, len(parts))
	for i, p := range parts {
		out[i] = partState{ID: p.ID, Kind: p.Kind, State: partMissing}
		for w := range a.windows {
			if g, exists := a.report.Groups[partKey{window: w, id: p.ID}]; exists {
				out[i].State = string(g.State)
			}
		}
	}
	return out
}
