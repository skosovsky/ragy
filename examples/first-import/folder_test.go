//go:build darwin || linux

package firstimport

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"syscall"
	"testing"
	"testing/fstest"
)

func textLimits() folderLimits {
	return folderLimits{Extensions: []string{".md"}, MaxEntries: 20, MaxBytes: 64}
}

func TestFolderListsWithinLimits(t *testing.T) {
	// Arrange.
	files := fstest.MapFS{
		"guide.md": {Data: []byte("a")}, "team/rules.md": {Data: []byte("b")}, "team/photo.png": {Data: []byte("c")},
	}
	exact, short := textLimits(), textLimits()
	exact.MaxEntries, short.MaxEntries = 4, 3
	// Act.
	keys, err := newFolderFeed("docs", files, exact).List(t.Context())
	none, shortErr := newFolderFeed("docs", files, short).List(t.Context())
	// Assert: the directory and the skipped picture count, and no shortened list appears.
	slices.Sort(keys)
	if err != nil || !slices.Equal(keys, []string{"guide.md", "team/rules.md"}) {
		t.Fatal(keys, err)
	}
	if !errors.Is(shortErr, errLimit) || none != nil {
		t.Fatal(none, shortErr)
	}
}

// slowFS lists one entry a call, as [fs.ReadDirFile] allows.
type slowFS struct{ fstest.MapFS }

type slowFolder struct{ fs.ReadDirFile }

func (f slowFS) Open(name string) (fs.File, error) {
	file, err := f.MapFS.Open(name)
	if folder, ok := file.(fs.ReadDirFile); ok {
		return slowFolder{folder}, err
	}
	return file, err
}

func (f slowFolder) ReadDir(int) ([]fs.DirEntry, error) { return f.ReadDirFile.ReadDir(1) }

func TestFolderReadsADirectoryToItsEnd(t *testing.T) {
	// Arrange.
	files := slowFS{fstest.MapFS{"a.md": {Data: []byte("a")}, "b.md": {Data: []byte("b")}, "c.md": {Data: []byte("c")}}}
	exact, short := textLimits(), textLimits()
	exact.MaxEntries, short.MaxEntries = 3, 2
	// Act.
	keys, err := newFolderFeed("docs", files, exact).List(t.Context())
	none, shortErr := newFolderFeed("docs", files, short).List(t.Context())
	// Assert.
	if err != nil || !slices.Equal(keys, []string{"a.md", "b.md", "c.md"}) {
		t.Fatal(keys, err)
	}
	if !errors.Is(shortErr, errLimit) || none != nil {
		t.Fatal(none, shortErr)
	}
}

func TestFolderRefusesPathsAndSizes(t *testing.T) {
	// Arrange.
	files := fstest.MapFS{
		"exact.md": {Data: make([]byte, 64)}, "large.md": {Data: make([]byte, 65)}, "key.pem": {Data: []byte("secret")},
		"folder.md/a.md": {Data: []byte("a")},
	}
	for name, test := range map[string]struct {
		key  string
		want error
	}{
		"parent":          {"../exact.md", errForbidden},
		"inner parent":    {"team/../exact.md", errForbidden},
		"absolute":        {"/exact.md", errForbidden},
		"invalid UTF-8":   {"a\xff.md", errForbidden},
		"other extension": {"key.pem", errForbidden},
		"directory":       {"folder.md", errForbidden},
		"too large":       {"large.md", errLimit},
		"absent":          {"absent.md", errMissing},
		"exact size":      {"exact.md", nil},
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			data, err := newFolderFeed("docs", files, textLimits()).Read(t.Context(), test.key)
			// Assert.
			if !errors.Is(err, test.want) || (err != nil) != (test.want != nil) || (data != nil) != (test.want == nil) {
				t.Fatal(len(data), err)
			}
		})
	}
}

func TestFolderRefusesLinksAndPipes(t *testing.T) {
	// Arrange. One link leaves the root, one stays inside, one names a directory outside.
	outside, root := t.TempDir(), t.TempDir()
	write(t, outside, "secret.md", "outside secret")
	write(t, root, "guide.md", "guide")
	for link, target := range map[string]string{
		"away.md": filepath.Join(outside, "secret.md"), "near.md": "guide.md", "folder": outside,
	} {
		if err := os.Symlink(target, filepath.Join(root, link)); err != nil {
			t.Fatal(err)
		}
	}
	if err := syscall.Mkfifo(filepath.Join(root, "pipe.md"), 0o600); err != nil {
		t.Fatal(err)
	}
	opened, closer, err := openFolder("docs", root, textLimits())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = closer.Close() }()
	// Act.
	keys, err := opened.List(t.Context())
	// Assert: links stay visible in the list, and nothing outside is listed or read.
	slices.Sort(keys)
	if err != nil || !slices.Equal(keys, []string{"away.md", "folder", "guide.md", "near.md", "pipe.md"}) {
		t.Fatal(keys, err)
	}
	for _, key := range []string{"away.md", "folder", "near.md", "pipe.md"} {
		if data, readErr := opened.Read(t.Context(), key); !errors.Is(readErr, errForbidden) || data != nil {
			t.Fatal(key, string(data), readErr)
		}
	}
	// The last element is regular here, the directory before it is a link.
	if data, readErr := opened.Read(t.Context(), "folder/secret.md"); !errors.Is(readErr, errForbidden) || data != nil {
		t.Fatal(string(data), readErr)
	}
	if data, readErr := opened.Read(t.Context(), "guide.md"); readErr != nil || string(data) != "guide" {
		t.Fatal(string(data), readErr)
	}
}

func TestFolderRefusesInnerLinks(t *testing.T) {
	// Arrange. The same tree on disk and in memory.
	root := t.TempDir()
	write(t, root, "private/a.md", "private")
	if err := os.Symlink("private", filepath.Join(root, "team")); err != nil {
		t.Fatal(err)
	}
	disk, closer, err := openFolder("disk", root, textLimits())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = closer.Close() }()
	memory := newFolderFeed("docs", fstest.MapFS{
		"private/a.md": {Data: []byte("private")}, "team": {Data: []byte("private"), Mode: fs.ModeSymlink},
		"near.md": {Data: []byte("private/a.md"), Mode: fs.ModeSymlink},
	}, textLimits())
	for name, test := range map[string]struct {
		folder *folderFeed
		key    string
	}{
		"disk": {disk, "team/a.md"}, "memory": {memory, "team/a.md"}, "memory file": {memory, "near.md"},
	} {
		// Act.
		data, readErr := test.folder.Read(t.Context(), test.key)
		// Assert.
		if !errors.Is(readErr, errForbidden) || data != nil {
			t.Fatal(name, string(data), readErr)
		}
	}
}

func TestFolderRefusesAnObjectSwappedAfterTheCheck(t *testing.T) {
	for name, test := range map[string]struct {
		swapped string
		replace func(path string) error
	}{
		"file by link":      {"team/a.md", func(path string) error { return os.Symlink("../key.pem", path) }},
		"file by pipe":      {"team/a.md", func(path string) error { return syscall.Mkfifo(path, 0o600) }},
		"file by file":      {"team/a.md", func(path string) error { return os.WriteFile(path, []byte("other"), 0o600) }},
		"directory by link": {"team", func(path string) error { return os.Symlink("private", path) }},
		"directory by pipe": {"team", func(path string) error { return syscall.Mkfifo(path, 0o600) }},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			root := t.TempDir()
			write(t, root, "key.pem", "secret")
			write(t, root, "private/a.md", "private")
			write(t, root, "team/a.md", "team")
			opened, closer, err := openFolder("docs", root, textLimits())
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = closer.Close() }()
			opened.files.(*linkless).onCheck = func(element string) {
				if element != filepath.Base(test.swapped) {
					return
				}
				path := filepath.Join(root, test.swapped)
				// The old object keeps its identity while it is moved away.
				if swapErr := errors.Join(os.Rename(path, path+".old"), test.replace(path)); swapErr != nil {
					t.Error(swapErr)
				}
			}
			// Act.
			data, readErr := opened.Read(t.Context(), "team/a.md")
			// Assert.
			if !errors.Is(readErr, errForbidden) || data != nil {
				t.Fatal(string(data), readErr)
			}
		})
	}
}

// lateSwap replaces a file after the feed has checked its path and before Open.
type lateSwap struct {
	*linkless

	swap func()
}

func (l lateSwap) Lstat(name string) (fs.FileInfo, error) {
	info, err := l.linkless.Lstat(name)
	l.swap()
	return info, err
}

func TestFolderReadsOnlyAnOpenedRegularFile(t *testing.T) {
	for name, replace := range map[string]func(path string) error{
		"pipe":      func(path string) error { return syscall.Mkfifo(path, 0o600) },
		"directory": func(path string) error { return os.Mkdir(path, 0o700) },
		"link":      func(path string) error { return os.Symlink("key.pem", path) },
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			root := t.TempDir()
			write(t, root, "key.pem", "secret")
			write(t, root, "a.md", "text")
			opened, closer, err := openFolder("docs", root, textLimits())
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = closer.Close() }()
			files, ok := opened.files.(*linkless)
			if !ok {
				t.Fatal("other file system")
			}
			opened.files = lateSwap{linkless: files, swap: func() {
				path := filepath.Join(root, "a.md")
				if swapErr := errors.Join(os.Remove(path), replace(path)); swapErr != nil {
					t.Error(swapErr)
				}
			}}
			// Act.
			data, readErr := opened.Read(t.Context(), "a.md")
			// Assert.
			if !errors.Is(readErr, errForbidden) || data != nil {
				t.Fatal(string(data), readErr)
			}
		})
	}
}

func TestFolderStopsOnCancel(t *testing.T) {
	// Arrange.
	folder := newFolderFeed("docs", fstest.MapFS{"guide.md": {Data: []byte("a")}}, textLimits())
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	// Act.
	keys, listErr := folder.List(ctx)
	data, readErr := folder.Read(ctx, "guide.md")
	// Assert.
	if !errors.Is(listErr, context.Canceled) || !errors.Is(readErr, context.Canceled) || keys != nil || data != nil {
		t.Fatal(keys, listErr, readErr)
	}
}

func write(t *testing.T, directory, name, text string) {
	t.Helper()
	path := filepath.Join(directory, name)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(text), 0o600); err != nil {
		t.Fatal(err)
	}
}
