//go:build integration || e2e

package tooling_test

import (
	"io/fs"
	"os"
	"path/filepath"
	"testing"
)

func copyTree(t *testing.T, from, to string) {
	t.Helper()
	if err := filepath.WalkDir(from, func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if entry.IsDir() {
			if entry.Name() == ".git" {
				return filepath.SkipDir
			}
			return nil
		}
		if entry.Type()&os.ModeSymlink != 0 {
			t.Fatalf("unexpected symlink %s", path)
		}
		relative, err := filepath.Rel(from, path)
		if err != nil {
			return err
		}
		write(t, filepath.Join(to, relative), read(t, path))
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestE2EContextBridgeCheckout(t *testing.T) {
	// Arrange. Only ragy comes from the checkout. Resolve peers from their released modules.
	root := repoRoot(t)
	dir := filepath.Join(t.TempDir(), "consumer")
	copyTree(t, filepath.Join(root, "examples/context-bridge"), dir)
	command(t, dir, nil, "go", "mod", "edit", "-replace="+libraryPath+"="+root)
	// Act / Assert.
	command(t, dir, nil, "go", "test", "-mod=readonly", "-race", "-count=1", "./...")
	command(t, dir, nil, "go", "run", "-mod=readonly", "./cmd/demo")
}
