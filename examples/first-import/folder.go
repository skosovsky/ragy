//go:build darwin || linux

package firstimport

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"slices"
	"strings"
	"syscall"
)

type folderLimits struct {
	Extensions []string
	// MaxEntries counts every visited file and directory, not only the matching ones.
	MaxEntries int
	MaxBytes   int64
}

type folderFeed struct {
	name   string
	files  fs.FS
	limits folderLimits
}

// openFolder relies on [os.Root]: nothing outside the directory can be opened, even when a
// link replaces a file between the check and the read. [os.DirFS] has no such guarantee.
func openFolder(name, directory string, limits folderLimits) (*folderFeed, io.Closer, error) {
	root, err := os.OpenRoot(directory)
	if err != nil {
		return nil, nil, err
	}
	return newFolderFeed(name, &linkless{root: root, onCheck: nil}, limits), root, nil
}

func newFolderFeed(name string, files fs.FS, limits folderLimits) *folderFeed {
	return &folderFeed{name: name, files: files, limits: limits}
}

func (f *folderFeed) Name() string { return f.name }

// List keeps links in the result, so that Read refuses them by name instead of the
// import passing them over in silence.
func (f *folderFeed) List(ctx context.Context) ([]string, error) {
	var keys []string
	visited := 0
	for pending := []string{"."}; len(pending) > 0; {
		directory := pending[0]
		pending = pending[1:]
		entries, err := f.entries(ctx, directory, f.limits.MaxEntries-visited)
		if err != nil {
			return nil, err
		}
		visited += len(entries)
		for _, entry := range entries {
			key := path.Join(directory, entry.Name())
			switch {
			case !fs.ValidPath(key):
				return nil, fmt.Errorf("%w: file name", errForbidden)
			case entry.IsDir():
				pending = append(pending, key)
			case entry.Type()&fs.ModeSymlink != 0 || slices.Contains(f.limits.Extensions, path.Ext(key)):
				keys = append(keys, key)
			}
		}
	}
	return keys, nil
}

// entries asks for one entry over the limit, so a huge directory is not read whole.
func (f *folderFeed) entries(ctx context.Context, directory string, left int) ([]fs.DirEntry, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	opened, err := f.files.Open(directory)
	if err != nil {
		return nil, errors.Join(errMissing, err)
	}
	defer func() { _ = opened.Close() }()
	listed, ok := opened.(fs.ReadDirFile)
	if !ok {
		return nil, fmt.Errorf("%w: not a directory", errMissing)
	}
	var entries []fs.DirEntry
	for len(entries) <= left {
		// One call may return a part of the directory. Only [io.EOF] ends it.
		part, readErr := listed.ReadDir(left + 1 - len(entries))
		entries = append(entries, part...)
		if errors.Is(readErr, io.EOF) {
			return entries, nil
		}
		if readErr != nil || len(part) == 0 {
			return nil, errors.Join(errMissing, readErr)
		}
	}
	return nil, fmt.Errorf("%w: files", errLimit)
}

func (f *folderFeed) Read(ctx context.Context, key string) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !fs.ValidPath(key) || !slices.Contains(f.limits.Extensions, path.Ext(key)) {
		return nil, fmt.Errorf("%w: path", errForbidden)
	}
	if err := f.check(key); err != nil {
		return nil, err
	}
	file, err := f.files.Open(key)
	if errors.Is(err, errForbidden) {
		return nil, err
	}
	if err != nil {
		return nil, errors.Join(errMissing, err)
	}
	defer func() { _ = file.Close() }()
	// The path may have changed since the check, so the opened object decides.
	if info, statErr := file.Stat(); statErr != nil || !info.Mode().IsRegular() {
		return nil, errors.Join(fmt.Errorf("%w: not a regular file", errForbidden), statErr)
	}
	return readLimited(file, f.limits.MaxBytes)
}

// check looks at every element of the path: a link may also stand for a directory.
func (f *folderFeed) check(key string) error {
	for end := range len(key) + 1 {
		if end < len(key) && key[end] != '/' {
			continue
		}
		info, err := fs.Lstat(f.files, key[:end])
		if err != nil {
			return errors.Join(errMissing, err)
		}
		if end < len(key) && !info.IsDir() || end == len(key) && !info.Mode().IsRegular() {
			return fmt.Errorf("%w: not a regular file", errForbidden)
		}
	}
	return nil
}

func readLimited(from io.Reader, limit int64) ([]byte, error) {
	data, err := io.ReadAll(io.LimitReader(from, limit+1))
	if err != nil {
		return nil, errors.Join(errMissing, err)
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("%w: document", errLimit)
	}
	return data, nil
}

// linkless opens a path element by element and compares every opened object with the
// checked one. A file or directory swapped after the check is refused.
type linkless struct {
	root    *os.Root
	onCheck func(element string)
}

func (l *linkless) Lstat(name string) (fs.FileInfo, error) { return fs.Lstat(l.root.FS(), name) }

func (l *linkless) ReadLink(name string) (string, error) { return fs.ReadLink(l.root.FS(), name) }

func (l *linkless) Open(name string) (fs.File, error) {
	if !fs.ValidPath(name) {
		return nil, fmt.Errorf("%w: path", errForbidden)
	}
	return l.open(l.root, name)
}

func (l *linkless) open(directory *os.Root, name string) (*os.File, error) {
	element, rest, nested := strings.Cut(name, "/")
	checked, err := directory.Lstat(element)
	if err != nil {
		return nil, err
	}
	if l.onCheck != nil {
		l.onCheck(element)
	}
	if nested {
		// The dot admits only a directory, so a pipe in its place cannot block the call.
		inner, innerErr := directory.OpenRoot(element + "/.")
		if innerErr != nil {
			return nil, errors.Join(errForbidden, innerErr)
		}
		defer func() { _ = inner.Close() }()
		if err = same(checked, func() (fs.FileInfo, error) { return inner.Stat(".") }); err != nil {
			return nil, err
		}
		return l.open(inner, rest)
	}
	// Without waiting: a pipe would hold the call until somebody writes.
	file, err := directory.OpenFile(element, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, errors.Join(errForbidden, err)
	}
	if err = same(checked, file.Stat); err != nil {
		return nil, errors.Join(err, file.Close())
	}
	return file, nil
}

func same(checked fs.FileInfo, stat func() (fs.FileInfo, error)) error {
	opened, err := stat()
	if err != nil {
		return err
	}
	if !os.SameFile(checked, opened) {
		return fmt.Errorf("%w: replaced after the check", errForbidden)
	}
	return nil
}
