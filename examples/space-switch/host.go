//go:build darwin || linux

package spaceswitch

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"syscall"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/dense"
)

// host owns the journal, the pairs and the decision which pair is read.
type host struct {
	root    string
	lock    *os.File
	journal *journal
	pairs   map[string]*pair
	limits  limits
	// saveSelection is a field, so a test can lose its answer.
	saveSelection func(selection) error

	// writing is held by a change of the source, a copy and a switch.
	writing gate
	// mu guards selected, pairs, readers and lost.
	mu       sync.Mutex
	selected selection
	lost     bool
}

// openHost opens every pair of encoders. The initial pair is used only in a new root.
func openHost(root, initial string, encoders map[string]dense.Embedder, bounds limits) (*host, error) {
	if err := os.MkdirAll(root, privateFolder); err != nil {
		return nil, err
	}
	lock, err := os.OpenFile(filepath.Join(root, "lock"), os.O_CREATE|os.O_RDWR, privateFile)
	if err != nil {
		return nil, err
	}
	if err = syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		return nil, errors.Join(errBusy, err, lock.Close())
	}
	h := &host{root: root, lock: lock, pairs: map[string]*pair{}, limits: bounds, writing: newGate()}
	name := filepath.Join(root, "selection.json")
	h.saveSelection = func(next selection) error { return writeJSON(name, next) }
	if h.journal, err = openJournal(filepath.Join(root, "journal.jsonl")); err != nil {
		return nil, errors.Join(err, lock.Close())
	}
	if err = h.openPairs(initial, encoders); err != nil {
		return nil, errors.Join(err, h.Close())
	}
	return h, nil
}

func (h *host) openPairs(initial string, encoders map[string]dense.Embedder) error {
	found, err := exists(filepath.Join(h.root, "selection.json"))
	if err != nil {
		return err
	}
	if !found {
		// Only an empty root has no decision yet. Later its loss is not guessed.
		if h.journal.head() != (mark{}) || encoders[initial] == nil {
			return errSelection
		}
		if err = h.saveSelection(selection{Active: initial}); err != nil {
			return err
		}
	}
	if h.selected, err = h.loadSelection(); err != nil {
		return err
	}
	for name, encoder := range encoders {
		if slices.Contains(h.selected.Retired, name) {
			continue
		}
		if encoder == nil || !filepath.IsLocal(name) || filepath.Base(name) != name || name == "." {
			return ragy.ErrInvalidArgument
		}
		if err = h.requirePair(name); err != nil {
			return err
		}
		if h.pairs[name], err = openPair(
			filepath.Join(h.root, "pairs", name),
			encoder,
			h.journal,
			h.limits.MaxIndexEntries,
		); err != nil {
			return fmt.Errorf("pair %q: %w", name, err)
		}
	}
	if h.pairs[h.selected.Active] == nil {
		return fmt.Errorf("%w: no encoder for %q", errSelection, h.selected.Active)
	}
	return nil
}

// requirePair keeps a lost pair from being replaced by an empty one.
func (h *host) requirePair(name string) error {
	if h.journal.head() == (mark{}) || (name != h.selected.Active && name != h.selected.Previous) {
		return nil
	}
	found, err := exists(filepath.Join(h.root, "pairs", name, "pair.json"))
	if err == nil && !found {
		err = fmt.Errorf("%w: the files of pair %q are lost", ragy.ErrProtocol, name)
	}
	return err
}

func (h *host) loadSelection() (selection, error) {
	var saved selection
	if err := readJSON(filepath.Join(h.root, "selection.json"), &saved); err != nil {
		return selection{}, errors.Join(errSelection, err)
	}
	if saved.Active == "" || slices.Contains(saved.Retired, saved.Active) || !h.journal.contains(saved.Since) {
		return selection{}, errSelection
	}
	return saved, nil
}

func (h *host) Close() error { return errors.Join(h.journal.Close(), h.lock.Close()) }

// Selected is the present decision.
func (h *host) Selected() selection {
	h.mu.Lock()
	defer h.mu.Unlock()
	out := h.selected
	out.Retired = slices.Clone(out.Retired)
	return out
}

// lookup needs mu.
func (h *host) lookup(name string) (*pair, error) {
	switch p := h.pairs[name]; {
	case h.lost:
		return nil, errSelection
	case slices.Contains(h.selected.Retired, name):
		return nil, errRetired
	case p == nil:
		return nil, fmt.Errorf("%w: no pair %q", ragy.ErrInvalidArgument, name)
	default:
		return p, nil
	}
}

func (h *host) pair(name string) (*pair, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.lookup(name)
}

// Write records one change and applies it to the active pair only. With errBehind the
// change is recorded, but not applied: CatchUp repeats it.
func (h *host) Write(ctx context.Context, d document) error {
	if err := h.writing.hold(ctx); err != nil {
		return err
	}
	defer h.writing.release()
	active, err := h.pair(h.Selected().Active)
	if err != nil {
		return err
	}
	if err = h.journal.append(d, h.limits.MaxIndexEntries); err != nil {
		return err
	}
	if err = active.follow(ctx); err != nil {
		return errors.Join(errBehind, err)
	}
	return nil
}

// CatchUp builds a new pair or brings a pair to the head of the journal.
func (h *host) CatchUp(ctx context.Context, name string) error {
	p, err := h.pair(name)
	if err != nil {
		return err
	}
	return p.follow(ctx)
}

// Verify compares a pair with the journal at the position of the pair.
func (h *host) Verify(ctx context.Context, name string) error {
	p, err := h.pair(name)
	if err != nil {
		return err
	}
	return p.verify(ctx)
}

// Switch stops the writer, closes the last gap, checks the index again and makes one
// decision. Every failure before the decision leaves the active pair as it was.
func (h *host) Switch(ctx context.Context, allowed approval) error {
	p, err := h.pair(allowed.target)
	if err != nil {
		return err
	}
	if allowed.profile != p.profile {
		return &refusal{Reasons: []string{"approval: another profile"}}
	}
	return h.move(ctx, func(current selection) (string, string, error) {
		if allowed.decision != current.Decision {
			return "", "", &refusal{Reasons: []string{"approval: the pair has been changed since"}}
		}
		return allowed.target, current.Active, nil
	})
}

// Rollback returns to the previous pair after it has applied the same journal. It needs
// no new approval of quality, and a later return to the new pair needs one.
func (h *host) Rollback(ctx context.Context) error {
	return h.move(ctx, func(current selection) (string, string, error) {
		if current.Previous == "" {
			return "", "", fmt.Errorf("%w: no previous pair", ragy.ErrInvalidArgument)
		}
		return current.Previous, "", nil
	})
}

// move asks choose for the next and the previous pair while no other decision can happen.
func (h *host) move(ctx context.Context, choose func(selection) (string, string, error)) error {
	ctx, cancel := context.WithTimeout(ctx, h.limits.MaxSwitch)
	defer cancel()
	if err := h.writing.hold(ctx); err != nil {
		return err
	}
	defer h.writing.release()
	current := h.Selected()
	name, previous, err := choose(current)
	if err != nil {
		return err
	}
	p, err := h.pair(name)
	if err != nil {
		return err
	}
	if current.Active == name {
		return fmt.Errorf("%w: %q is active", ragy.ErrInvalidArgument, name)
	}
	if err = p.follow(ctx); err != nil {
		return err
	}
	if err = p.verify(ctx); err != nil {
		return err
	}
	if err = ctx.Err(); err != nil {
		return err
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.decide(selection{Active: name, Previous: previous, Since: p.applied(), Retired: current.Retired})
}

// decide needs mu. It writes the selection, and after an error the file itself says what
// has happened.
func (h *host) decide(next selection) error {
	next.Decision = h.selected.Decision + 1
	err := h.saveSelection(next)
	if err != nil {
		saved, readErr := h.loadSelection()
		switch {
		case readErr != nil:
			h.lost = true
			return errors.Join(err, readErr)
		case !sameSelection(saved, next):
			return err
		}
	}
	h.selected = next
	return nil
}

func sameSelection(a, b selection) bool {
	return a.Decision == b.Decision && a.Active == b.Active && a.Previous == b.Previous && a.Since == b.Since &&
		slices.Equal(a.Retired, b.Retired)
}

// Retire ends a pair that is neither active nor read nor written. Its files stay for the host policy.
func (h *host) Retire(name string) error {
	if !h.writing.try() {
		return errInUse
	}
	defer h.writing.release()
	h.mu.Lock()
	defer h.mu.Unlock()
	p, err := h.lookup(name)
	if err != nil {
		return err
	}
	next := h.selected
	if next.Active == name || p.readers > 0 || !p.applying.try() {
		return errInUse
	}
	defer p.applying.release()
	next.Retired = append(slices.Clone(next.Retired), name)
	err = h.decide(next)
	p.retired = err == nil
	return err
}
