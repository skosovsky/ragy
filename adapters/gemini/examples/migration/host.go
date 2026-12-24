//go:build darwin || linux

package main

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"unicode"
	"unicode/utf8"

	ragy "github.com/skosovsky/ragy"
)

var (
	errPrepared = errors.New("migration: the text already has an instruction of the model")
	errBehind   = errors.New("migration: the active pair has not applied the source")
	errIndex    = errors.New("migration: the index differs from the source")
	errAnswer   = errors.New("migration: a control question has another answer")
)

// document is the full state of one source document. Group is its only right.
type document struct {
	Key, Title, Text, Group string
	Deleted                 bool
}

// state is a document with the number of its last change.
type state struct {
	document

	position int
}

// host owns the source and the one decision which pair of an index and an encoder is read.
type host struct {
	// writing is held by a change of the source and by a switch, so nothing is lost between
	// the last catch-up and the decision.
	writing sync.Mutex
	// restricted is the last change that took a document or a right away.
	restricted atomic.Int64

	mu               sync.RWMutex
	log              []document
	active, previous *pair
}

func openHost(first *pair) *host { return &host{active: first} }

func (h *host) selected() *pair {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.active
}

// present is a copy of the source. Entry n has the position n+1.
func (h *host) present() []document {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return slices.Clone(h.log)
}

// latest keeps the last state of every document in the order of the changes.
func latest(log []document) []state {
	last := map[string]int{}
	for i, d := range log {
		last[d.Key] = i
	}
	var out []state
	for i, d := range log {
		if last[d.Key] == i {
			out = append(out, state{document: d, position: i + 1})
		}
	}
	return out
}

func living(log []document) int {
	count := 0
	for _, s := range latest(log) {
		if !s.Deleted {
			count++
		}
	}
	return count
}

// instruction finds the prefixes of gemini-embedding-2. The adapter adds them itself.
var instruction = regexp.MustCompile(`(?i)^\s*(title\s*:\s*.*?\s*\|\s*text\s*:|task\s*:\s*.*?\s*\|\s*query\s*:)`)

func accepted(text string, limit int) bool {
	return strings.TrimSpace(text) != "" && len(text) <= limit && utf8.ValidString(text)
}

func prepared(text string) bool {
	return instruction.MatchString(strings.Map(func(r rune) rune {
		if r != '\n' && unicode.IsSpace(r) || r == '\ufeff' { // a byte order mark
			return ' '
		}
		return r
	}, text))
}

// change records new states of documents and applies them to the active pair only. After
// errBehind the change is recorded: call change without documents to apply it.
func (h *host) change(ctx context.Context, documents ...document) error {
	for _, d := range documents {
		// A document that no model or index accepts would stop every later change.
		if !accepted(d.Key, maxName) || !d.Deleted &&
			(!accepted(d.Text, maxText) || !accepted(d.Title, maxName) || !accepted(d.Group, maxName)) {
			return ragy.ErrInvalidArgument
		}
		if prepared(d.Text) {
			return errPrepared
		}
	}
	h.writing.Lock()
	defer h.writing.Unlock()
	if living(append(h.present(), documents...)) > maxRecords {
		return ragy.ErrInvalidArgument
	}
	for _, d := range documents {
		if d.Deleted {
			d = document{Key: d.Key, Deleted: true}
		}
		h.record(d)
	}
	if err := h.selected().catchUp(ctx, h.present()); err != nil {
		return errors.Join(errBehind, err)
	}
	return nil
}

func (h *host) record(d document) {
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, old := range latest(h.log) {
		if old.Key == d.Key && !old.Deleted && (d.Deleted || old.Group != d.Group) {
			h.restricted.Store(int64(len(h.log) + 1))
		}
	}
	h.log = append(h.log, d)
}

// build encodes the source for a pair that nobody reads yet. Changes may go on.
func (h *host) build(ctx context.Context, p *pair) error { return p.catchUp(ctx, h.present()) }

// move selects another pair after it has the whole source and gives the expected answers.
// Every failure leaves the active pair as it was.
func (h *host) move(ctx context.Context, next *pair, control []question) ([]answer, error) {
	h.writing.Lock()
	defer h.writing.Unlock()
	if next == nil || next == h.selected() || len(control) == 0 {
		return nil, ragy.ErrInvalidArgument
	}
	source := h.present()
	if err := next.catchUp(ctx, source); err != nil {
		return nil, fmt.Errorf("build %s: %w", next.name, err)
	}
	if err := next.verify(ctx, source); err != nil {
		return nil, err
	}
	answers, err := h.check(ctx, next, control)
	if err != nil {
		return nil, err
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	h.active, h.previous = next, h.active
	return answers, nil
}

// rollback is the same move to the previous pair: later removals and rights come first.
func (h *host) rollback(ctx context.Context, control []question) ([]answer, error) {
	h.mu.RLock()
	previous := h.previous
	h.mu.RUnlock()
	return h.move(ctx, previous, control)
}
