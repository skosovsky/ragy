//go:build darwin || linux

package firstimport

import (
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"syscall"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/source"
)

type entryState string

const (
	entryPending  entryState = "pending"
	entryHeld     entryState = "held"
	entryDone     entryState = "published"
	entryReused   entryState = "reused"
	entryExcluded entryState = "excluded"

	reasonUnknown  = "outcome_unknown"
	progressSchema = "first-import/v1"
	privateFolder  = 0o700
	privateFile    = 0o600
)

var (
	errBusy     = errors.New("first import: another importer holds the state")
	errDecision = errors.New("first import: entry cannot be excluded")
)

// operation is saved before the ledger sees it. With the retained original it is enough
// to repeat the same plan.
type operation struct {
	ID       string           `json:"id"`
	Expected string           `json:"expected"`
	Original source.Reference `json:"original"`
	Rights   documentAccess   `json:"rights"`
}

// identity derives the ID from the content of the operation, so a repeat gets the same one.
func (op operation) identity() string {
	return digest(op.Original.Namespace, op.Original.Source, op.Original.Revision, op.Original.Transformation,
		op.Original.AccessFingerprint, op.Expected)
}

func (op operation) belongs(namespace, key string) bool {
	return op.ID == op.identity() && op.Rights.fingerprint() == op.Original.AccessFingerprint &&
		op.Original.Namespace == namespace && op.Original.Source == key
}

type entry struct {
	Key       string     `json:"key"`
	State     entryState `json:"state"`
	Reason    string     `json:"reason,omitempty"`
	Operation *operation `json:"operation,omitempty"`
}

func (e entry) resolved() bool {
	return e.State == entryDone || e.State == entryReused || e.State == entryExcluded
}

// traversal is the state of one source. The cursor is the last key of the last closed page.
type traversal struct {
	Pass   int     `json:"pass"`
	Cursor string  `json:"cursor"`
	Done   bool    `json:"done"`
	Page   []entry `json:"page"`
}

type progressStore interface {
	Load(ctx context.Context) (traversal, error)
	Save(ctx context.Context, state traversal) error
}

type savedProgress struct {
	Schema string    `json:"schema"`
	Source string    `json:"source"`
	State  traversal `json:"state"`
}

// progressFile holds a lock until Close. The system releases it when the process dies.
type progressFile struct {
	directory, source string
	lock              *os.File
}

func openProgress(directory, name string) (*progressFile, error) {
	if err := os.MkdirAll(directory, privateFolder); err != nil {
		return nil, err
	}
	lock, err := os.OpenFile(filepath.Join(directory, "lock"), os.O_CREATE|os.O_RDWR, privateFile)
	if err != nil {
		return nil, err
	}
	if err = syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		return nil, errors.Join(errBusy, err, lock.Close())
	}
	return &progressFile{directory: directory, source: name, lock: lock}, nil
}

func (p *progressFile) Close() error { return p.lock.Close() }

func (p *progressFile) Load(ctx context.Context) (traversal, error) {
	data, err := os.ReadFile(filepath.Join(p.directory, "traversal.json"))
	if errors.Is(err, fs.ErrNotExist) {
		return traversal{}, ctx.Err()
	}
	if err != nil {
		return traversal{}, err
	}
	var saved savedProgress
	if err = json.Unmarshal(data, &saved); err != nil {
		return traversal{}, err
	}
	if saved.Schema != progressSchema || saved.Source != p.source {
		return traversal{}, ragy.ErrProtocol
	}
	for _, e := range saved.State.Page {
		known := e.resolved() || e.State == entryPending || e.State == entryHeld
		if !known || e.State == entryDone && e.Operation == nil ||
			e.Operation != nil && !e.Operation.belongs(p.source, e.Key) {
			return traversal{}, ragy.ErrProtocol
		}
	}
	return saved.State, ctx.Err()
}

// Save is short and local, so the importer decides what a canceled run may still write.
func (p *progressFile) Save(_ context.Context, state traversal) error {
	data, err := json.Marshal(savedProgress{Schema: progressSchema, Source: p.source, State: state})
	if err != nil {
		return err
	}
	return writeFile(p.directory, "traversal.json", data)
}

// writeFile replaces the file as a whole: after a crash it is either old or new.
func writeFile(directory, name string, data []byte) error {
	temporary, err := os.CreateTemp(directory, ".new-*")
	if err != nil {
		return err
	}
	defer func() { _ = os.Remove(temporary.Name()) }()
	_, err = temporary.Write(data)
	if err = errors.Join(err, temporary.Sync(), temporary.Close()); err != nil {
		return err
	}
	if err = os.Rename(temporary.Name(), filepath.Join(directory, name)); err != nil {
		return err
	}
	folder, err := os.Open(directory)
	if err != nil {
		return err
	}
	return errors.Join(folder.Sync(), folder.Close())
}
