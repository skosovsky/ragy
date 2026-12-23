//go:build darwin || linux

package spaceswitch

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/skosovsky/ragy/dense"
)

const (
	copyFile        = "copy.json"
	temporaryPrefix = ".new-"
)

// copyList is written last. A folder without it is not a copy.
type copyList struct {
	Head  mark         `json:"head"`
	Files []copiedFile `json:"files"`
}

type copiedFile struct {
	Name   string `json:"name"`
	Bytes  int64  `json:"bytes"`
	SHA256 string `json:"sha256"`
}

// Copy does not wait for a running catch-up. It stops writers and saves the journal with texts and rights, the settings, the
// decision, the ledgers and the indexes in a new folder outside the root.
func (h *host) Copy(ctx context.Context, directory string) error {
	if err := h.writing.hold(ctx); err != nil {
		return err
	}
	defer h.writing.release()
	h.mu.Lock()
	var pairs []*pair
	for _, p := range h.pairs {
		pairs = append(pairs, p)
	}
	h.mu.Unlock()
	for _, p := range pairs {
		if !p.applying.try() {
			return errInUse
		}
		defer p.applying.release()
	}
	if inside, err := within(h.root, directory); err != nil || inside {
		return errors.Join(err, errCopy)
	}
	if err := os.Mkdir(directory, privateFolder); err != nil {
		return err
	}
	list := copyList{Head: h.journal.head()}
	names, err := filesOf(h.root)
	if err != nil {
		return err
	}
	for _, name := range names {
		if err = ctx.Err(); err != nil {
			return err
		}
		file, copyErr := copyOne(h.root, directory, name)
		if copyErr != nil {
			return copyErr
		}
		list.Files = append(list.Files, file)
	}
	return writeJSON(filepath.Join(directory, copyFile), list)
}

func within(root, name string) (bool, error) {
	parent, err := filepath.EvalSymlinks(filepath.Dir(name))
	if err != nil {
		return false, err
	}
	if root, err = filepath.EvalSymlinks(root); err != nil {
		return false, err
	}
	relative, err := filepath.Rel(root, filepath.Join(parent, filepath.Base(name)))
	return err == nil && filepath.IsLocal(relative), err
}

// filesOf skips locks and unfinished temporary files: they are not state.
func filesOf(root string) ([]string, error) {
	var out []string
	err := filepath.WalkDir(root, func(name string, e fs.DirEntry, err error) error {
		if err != nil || e.IsDir() {
			return err
		}
		base := e.Name()
		if base == "lock" || strings.HasSuffix(base, ".lock") || strings.HasPrefix(base, temporaryPrefix) {
			return nil
		}
		if !e.Type().IsRegular() {
			return errCopy
		}
		relative, err := filepath.Rel(root, name)
		out = append(out, relative)
		return err
	})
	return out, err
}

func copyOne(from, to, name string) (copiedFile, error) {
	in, err := os.Open(filepath.Join(from, name))
	if err != nil {
		return copiedFile{}, err
	}
	defer func() { _ = in.Close() }()
	target := filepath.Join(to, name)
	if err = os.MkdirAll(filepath.Dir(target), privateFolder); err != nil {
		return copiedFile{}, err
	}
	out, err := os.OpenFile(target, os.O_CREATE|os.O_EXCL|os.O_WRONLY, privateFile)
	if err != nil {
		return copiedFile{}, err
	}
	hash := sha256.New()
	size, err := io.Copy(io.MultiWriter(out, hash), in)
	if err = errors.Join(err, out.Sync(), out.Close()); err != nil {
		return copiedFile{}, err
	}
	copied := copiedFile{Name: name, Bytes: size, SHA256: hex.EncodeToString(hash.Sum(nil))}
	return copied, syncFolder(filepath.Dir(target))
}

// restoreCopy rebuilds a host in a new folder, compares every file, the journal and the
// index, and then runs the control reads of the caller. Only all of it gives a receipt.
func restoreCopy(
	ctx context.Context, from, to string, encoders map[string]dense.Embedder, bounds limits,
	control func(context.Context, *host) error,
) (receipt, error) {
	var list copyList
	if err := readJSON(filepath.Join(from, copyFile), &list); err != nil {
		return receipt{}, errors.Join(errCopy, err)
	}
	names, err := filesOf(from)
	if err != nil {
		return receipt{}, errors.Join(errCopy, err)
	}
	if len(names) != len(list.Files)+1 {
		return receipt{}, errCopy
	}
	if err = os.Mkdir(to, privateFolder); err != nil {
		return receipt{}, err
	}
	out := receipt{At: list.Head, Files: len(list.Files)}
	for _, expected := range list.Files {
		if err = ctx.Err(); err != nil {
			return receipt{}, err
		}
		if !filepath.IsLocal(expected.Name) {
			return receipt{}, errCopy
		}
		file, copyErr := copyOne(from, to, expected.Name)
		if copyErr != nil || file != expected {
			return receipt{}, errors.Join(errCopy, copyErr)
		}
		out.Bytes += file.Bytes
	}
	trial, err := openHost(to, "", encoders, bounds)
	if err != nil {
		return receipt{}, errors.Join(errCopy, err)
	}
	if trial.journal.head() != list.Head {
		return receipt{}, errors.Join(errCopy, trial.Close())
	}
	if err = trial.Verify(ctx, trial.Selected().Active); err != nil {
		return receipt{}, errors.Join(errCopy, err, trial.Close())
	}
	if err = errors.Join(control(ctx, trial), trial.Close()); err != nil {
		return receipt{}, err
	}
	return out, nil
}
