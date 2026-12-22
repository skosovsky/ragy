//go:build integration || e2e

package tooling_test

import (
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"golang.org/x/mod/modfile"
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

// contextConsumer uses the example shipped by the selected source. Its own
// manifest defines the internal modules, including any optional integration.
func contextConsumer(t *testing.T, root, version string, env, paths []string) {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "consumer")
	copyTree(t, filepath.Join(root, "examples/context-bridge"), dir)
	file := filepath.Join(dir, "go.mod")
	m, err := modfile.Parse(file, read(t, file), nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range slices.Clone(m.Replace) {
		if !internalModule(r.Old.Path) {
			t.Fatal("unexpected external replacement")
		}
		if err = m.DropReplace(r.Old.Path, r.Old.Version); err != nil {
			t.Fatal(err)
		}
	}
	var dependencies []string
	for _, r := range m.Require {
		path := r.Mod.Path
		if !internalModule(path) {
			continue
		}
		if !slices.Contains(paths, path) {
			t.Fatal("unavailable internal dependency", path)
		}
		dependencies = append(dependencies, path)
		if err = m.AddRequire(path, version); err != nil {
			t.Fatal(err)
		}
	}
	if !slices.Contains(dependencies, libraryPath) {
		t.Fatal("missing root dependency")
	}
	data, err := m.Format()
	if err != nil {
		t.Fatal(err)
	}
	write(t, file, data)
	command(t, dir, env, "go", "mod", "tidy")
	runContextExample(t, dir, env)
	selected := command(t, dir, env, "go", "list", "-mod=readonly", "-m", "all")
	verifyConsumer(t, selected, m.Module.Mod.Path, version, dependencies)
}

func verifyConsumer(t *testing.T, selected, module, version string, dependencies []string) {
	t.Helper()
	if strings.Contains(selected, "=>") {
		t.Fatal("unexpected module replacement")
	}
	var resolved []string
	for line := range strings.SplitSeq(selected, "\n") {
		fields := strings.Fields(line)
		if len(fields) == 0 || !internalModule(fields[0]) || fields[0] == module {
			continue
		}
		if len(fields) != 2 || fields[1] != version || !slices.Contains(dependencies, fields[0]) {
			t.Fatal("unexpected release dependency", line)
		}
		resolved = append(resolved, fields[0])
	}
	if len(resolved) != len(dependencies) {
		t.Fatal("missing release dependencies", dependencies, resolved)
	}
	t.Logf("isolated bridge %s %v", version, resolved)
}

func runContextExample(t *testing.T, dir string, env []string) {
	t.Helper()
	t.Log(command(t, dir, env, "go", "test", "-mod=readonly", "-race", "-count=1", "-v", "./..."))
	t.Log(command(t, dir, env, "go", "run", "-mod=readonly", "./cmd/demo"))
}

func TestE2EContextBridgeCheckout(t *testing.T) {
	// Arrange. Both ragy modules come from one checkout. Resolve peers only through the module proxy.
	root := repoRoot(t)
	dir := filepath.Join(t.TempDir(), "consumer")
	copyTree(t, filepath.Join(root, "examples/context-bridge"), dir)
	env := []string{"GOPROXY=https://proxy.golang.org", "GONOPROXY=none", "GOVCS=*:off"}
	command(t, dir, env, "go", "mod", "edit", "-replace="+libraryPath+"="+root,
		"-replace="+libraryPath+"/integration/contexty="+filepath.Join(root, "integration/contexty"))
	// Act / Assert.
	runContextExample(t, dir, env)
}
