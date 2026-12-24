//go:build integration || e2e

package tooling_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"golang.org/x/mod/modfile"
	"golang.org/x/mod/module"
	modzip "golang.org/x/mod/zip"
)

const libraryPath = "github.com/skosovsky/ragy"

func internalModule(path string) bool {
	return path == libraryPath || strings.HasPrefix(path, libraryPath+"/")
}

func artifactProxy(t *testing.T, source, version, proxy string) []string {
	t.Helper()
	dirs := strings.Fields(command(t, source, nil, "make", "--no-print-directory", "-s", "modules"))
	paths := make([]string, 0, len(dirs))
	for _, dir := range dirs {
		base := filepath.Join(source, dir)
		data := read(t, filepath.Join(base, "go.mod"))
		manifest, err := modfile.Parse("go.mod", data, nil)
		if err != nil {
			t.Fatal(err)
		}
		path := manifest.Module.Mod.Path
		paths = append(paths, path)
		if len(manifest.Replace) > 0 || !internalModule(path) ||
			path != filepath.ToSlash(filepath.Join(libraryPath, dir)) {
			t.Fatalf("unexpected module or replacement in %s", base)
		}
		for _, r := range manifest.Require {
			if internalModule(r.Mod.Path) && r.Mod.Version != version {
				t.Fatalf("wrong candidate dependency %s", r.Mod)
			}
		}
		escaped, err := module.EscapePath(path)
		if err != nil {
			t.Fatal(err)
		}
		target := filepath.Join(proxy, escaped, "@v")
		var archive bytes.Buffer
		if err := modzip.CreateFromDir(&archive, module.Version{Path: path, Version: version}, base); err != nil {
			t.Fatal(err)
		}
		write(t, filepath.Join(target, version+".zip"), archive.Bytes())
		write(t, filepath.Join(target, version+".mod"), data)
		write(
			t,
			filepath.Join(target, version+".info"),
			fmt.Appendf(nil, `{"Version":%q,"Time":"2026-01-01T00:00:00Z"}`, version),
		)
		write(t, filepath.Join(target, "list"), []byte(version+"\n"))
	}
	return paths
}

func requireArtifacts(t *testing.T, dir string, env, paths []string, version string) {
	t.Helper()
	args := []string{"go", "mod", "edit"}
	for _, path := range paths {
		args = append(args, "-require="+path+"@"+version)
	}
	command(t, dir, env, args...)
}

// The root wildcard also matches packages in selected nested modules.
// Group by the owning module before compiling so each package runs once.
func compileArtifacts(t *testing.T, dir string, env, paths []string, version string) []string {
	t.Helper()
	const format = `{{.Module.Path}} {{.Module.Version}} {{.ImportPath}} {{if and (ne .Name "main") (or .GoFiles .CgoFiles)}}public{{else}}test-or-command{{end}}`
	args := []string{"go", "list", "-mod=mod", "-f", format}
	for _, path := range paths {
		args = append(args, path+"/...")
	}
	packages := command(t, dir, env, args...)
	groups := map[string][]string{}
	seen := map[string]bool{}
	var imports []string
	for line := range strings.SplitSeq(packages, "\n") {
		row := strings.Fields(line)
		if len(row) != 4 || !slices.Contains(paths, row[0]) || row[1] != version || seen[row[2]] {
			t.Fatalf("invalid release package %q", line)
		}
		owner, path := row[0], row[2]
		seen[path] = true
		groups[owner] = append(groups[owner], path)
		if row[3] == "public" && !strings.Contains(path+"/", "/internal/") {
			imports = append(imports, path)
		}
	}
	for _, path := range paths {
		group := groups[path]
		if len(group) == 0 {
			t.Fatal("no packages for", path)
		}
		t.Logf("compile %s@%s (%d packages)", path, version, len(group))
		command(t, dir, env, append([]string{"go", "test", "-mod=mod", "-run=^$"}, group...)...)
		checkResolvedModules(t, dir, env, paths, version)
	}
	if len(imports) == 0 {
		t.Fatal("empty external consumer")
	}
	slices.Sort(imports)
	return imports
}

// consume uses a release from an external module. Examples newer than the last published
// release are named by the caller, because the published archive does not have them.
func consume(t *testing.T, source, version string, env []string, paths []string, examples ...string) {
	t.Helper()
	dir := t.TempDir()
	command(t, dir, env, "go", "mod", "init", "example.invalid/releaseconsumer")
	requireArtifacts(t, dir, env, paths, version)
	imports := compileArtifacts(t, dir, env, paths, version)
	var code strings.Builder
	code.WriteString("package consumer\nimport (\n")
	for _, path := range imports {
		fmt.Fprintf(&code, "_ %q\n", path)
	}
	code.WriteString(")\n")
	write(t, filepath.Join(dir, "consumer.go"), []byte(code.String()))
	command(t, dir, env, "go", "mod", "tidy")
	// Tidy removes modules containing only commands/tests; still verify their exact versions.
	requireArtifacts(t, dir, env, paths, version)
	command(t, dir, env, "go", "mod", "download")
	checkResolvedModules(t, dir, env, paths, version)
	command(t, dir, env, "go", "test", "-race", "-count=1", "./...")
	command(t, dir, env, "go", "build", "./...")
	// Execute the repository onboarding against artifacts, not local source replacements.
	example := read(t, filepath.Join(source, "examples/local-bm25/main.go"))
	write(t, filepath.Join(dir, "cmd/demo/main.go"), example)
	command(t, dir, env, "go", "run", "./cmd/demo")
	checkResolvedModules(t, dir, env, paths, version)
	for _, name := range examples {
		if folder, ok := strings.CutSuffix(name, "/..."); ok { // the tests of a released module
			ran := command(t, dir, env, "go", "test", "-mod=mod", "-race", "-count=1", libraryPath+"/"+name)
			if !strings.Contains(ran, "ok  \t"+libraryPath+"/"+folder) {
				t.Fatalf("%s did not run\n%s", name, ran)
			}
			checkResolvedModules(t, dir, env, paths, version)
			continue
		}
		if !strings.HasSuffix(name, "_test.go") { // a command of a released module
			command(t, dir, env, "go", "run", "-mod=mod", libraryPath+"/"+name)
			checkResolvedModules(t, dir, env, paths, version)
			continue
		}
		folder := strings.ReplaceAll(filepath.Dir(name), "/", "-")
		write(t, filepath.Join(dir, folder, "example_test.go"), read(t, filepath.Join(source, name)))
		ran := command(t, dir, env, "go", "test", "-count=1", "-run=^Example$", "-v", "./"+folder)
		if !strings.Contains(ran, "--- PASS: Example ") {
			t.Fatalf("%s did not run\n%s", name, ran)
		}
		checkResolvedModules(t, dir, env, paths, version)
	}
	const bridge = libraryPath + "/examples/context-bridge"
	command(t, dir, env, "go", "test", "-mod=mod", "-race", "-count=1", bridge+"/...")
	checkResolvedModules(t, dir, env, paths, version)
	command(t, dir, env, "go", "run", "-mod=readonly", bridge+"/cmd/demo")
	contextConsumer(t, source, version, env, paths)
	checkResolvedModules(t, dir, env, paths, version)
}

func checkResolvedModules(t *testing.T, dir string, env []string, paths []string, version string) {
	t.Helper()
	listed := command(t, dir, env, "go", "list", "-m", "-json", "all")
	decoder := json.NewDecoder(strings.NewReader(listed))
	seen := map[string]bool{}
	for decoder.More() {
		var m struct {
			Path    string `json:"Path"`
			Version string `json:"Version"`
			Replace any    `json:"Replace"`
		}
		if err := decoder.Decode(&m); err != nil {
			t.Fatal(err)
		}
		if m.Replace != nil {
			t.Fatalf("replacement in external graph: %s", m.Path)
		}
		if internalModule(m.Path) && !slices.Contains(paths, m.Path) {
			t.Fatalf("unexpected internal module %s", m.Path)
		}
		if internalModule(m.Path) {
			if m.Version != version {
				t.Fatalf("wrong resolved dependency %+v", m)
			}
			seen[m.Path] = true
		}
	}
	if len(seen) != len(paths) {
		t.Fatal("missing published modules")
	}
}

func TestIntegrationReleaseArtifacts(t *testing.T) {
	// Arrange. Always package this checkout in a fresh proxy, including during release gates.
	const version = "v0.0.999"
	source := sourceCandidate(t, repoRoot(t))
	proxy := filepath.Join(t.TempDir(), "proxy")
	paths := artifactProxy(t, source, version, proxy)
	env := candidateEnv(t, proxy)
	// Act / Assert: actual external Go resolution, compilation and executable example.
	consume(
		t,
		source,
		version,
		env,
		paths,
		"adapters/openai/compatible/example_test.go",
		"adapters/tei/rerank/example_test.go",
		"adapters/jina/rerank/example_test.go",
		"adapters/gemini/examples/migration",
		"adapters/voyage/examples/report",
		"examples/rerankers/...",
	)
}

func sourceCandidate(t *testing.T, root string) string {
	t.Helper()
	target := filepath.Join(t.TempDir(), "source")
	// Export tracked current files, preserving edits under test but never ignored/untracked payload.
	for name := range strings.SplitSeq(command(t, root, nil, "git", "ls-files", "-z"), "\x00") {
		if name == "" {
			continue
		}
		data, err := os.ReadFile(filepath.Join(root, name))
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		write(t, filepath.Join(target, name), data)
	}
	for dir := range strings.FieldsSeq(command(t, target, nil, "make", "--no-print-directory", "-s", "modules")) {
		rewriteFixtureManifest(t, filepath.Join(target, dir))
	}

	return target
}

func candidateEnv(t *testing.T, proxy string) []string {
	t.Helper()
	// A missing file must never resolve ragy from a public module proxy.
	external := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/"+libraryPath+"/") || strings.HasPrefix(r.URL.Path, "/"+libraryPath+"@") {
			http.Error(w, "missing internal archive", http.StatusForbidden)
			return
		}
		http.Redirect(w, r, "https://proxy.golang.org"+r.URL.EscapedPath(), http.StatusTemporaryRedirect)
	}))
	t.Cleanup(external.Close)
	uri := (&url.URL{Scheme: "file", Path: filepath.ToSlash(proxy)}).String()
	return []string{
		"GOENV=off", "GOWORK=off", "GOFLAGS=-modcacherw -trimpath",
		"GOPROXY=" + uri + "," + external.URL, "GONOPROXY=none",
		"GONOSUMDB=" + libraryPath, "GOSUMDB=sum.golang.org",
		"GOMODCACHE=" + filepath.Join(t.TempDir(), "modcache"),
	}
}

func TestE2EPublishedRelease(t *testing.T) {
	// Arrange. Use the selected release's inventory and examples even on newer checkouts.
	version := os.Getenv("RAGY_PUBLISHED_VERSION")
	if version == "" {
		version = "v0.11.1"
	}
	if module.CanonicalVersion(version) != version || module.Check(libraryPath, version) != nil {
		t.Fatalf("invalid published version %q", version)
	}
	root := t.TempDir()
	command(t, root, nil, "git", "init", "--quiet")
	command(
		t,
		root,
		nil,
		"git",
		"fetch",
		"--quiet",
		"--depth=1",
		"--no-tags",
		"https://github.com/skosovsky/ragy.git",
		"refs/tags/"+version,
	)
	command(t, root, nil, "git", "checkout", "--quiet", "--detach", "FETCH_HEAD")
	sha := command(t, root, nil, "git", "rev-parse", "HEAD")
	if version == "v0.11.1" && sha != "4bb44326c8845e44466fce4888a8e9ce8866d5d3" {
		t.Fatal("unexpected baseline commit", sha)
	}
	files := command(t, root, nil, "git", "ls-files", "--", "go.mod", "**/go.mod")
	var paths []string
	for file := range strings.SplitSeq(files, "\n") {
		m, err := modfile.Parse(file, read(t, filepath.Join(root, file)), nil)
		if err != nil {
			t.Fatal(err)
		}
		expected := filepath.ToSlash(filepath.Join(libraryPath, filepath.Dir(file)))
		if m.Module.Mod.Path != expected || len(m.Replace) != 0 {
			t.Fatal("unexpected published manifest", file)
		}
		paths = append(paths, expected)
	}
	remote := command(
		t,
		root,
		nil,
		"git",
		"ls-remote",
		"--tags",
		"https://github.com/skosovsky/ragy.git",
		"refs/tags/"+version,
		"refs/tags/*/"+version,
	)
	refs := strings.Split(remote, "\n")
	for _, path := range paths {
		tag := strings.TrimPrefix(strings.TrimPrefix(path, libraryPath), "/")
		ref := sha + "\trefs/tags/" + filepath.ToSlash(filepath.Join(tag, version))
		if !slices.Contains(refs, ref) {
			t.Fatal("missing or divergent release tag", ref)
		}
	}
	t.Logf("published %s %s %v", version, sha, paths)
	env := []string{
		"GOENV=off",
		"GOFLAGS=-modcacherw -trimpath",
		"GOPROXY=https://proxy.golang.org",
		"GONOPROXY=none",
		"GONOSUMDB=none",
		"GOSUMDB=sum.golang.org",
		"GOMODCACHE=" + filepath.Join(t.TempDir(), "modcache"),
	}
	// Act / Assert.
	consume(t, root, version, env, paths)
}

func rewriteFixtureManifest(t *testing.T, base string) {
	t.Helper()
	path := filepath.Join(base, "go.mod")
	m, err := modfile.Parse(path, read(t, path), nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range m.Require {
		if internalModule(r.Mod.Path) {
			if err = m.AddRequire(r.Mod.Path, "v0.0.999"); err != nil {
				t.Fatal(err)
			}
		}
	}
	for _, r := range append([]*modfile.Replace(nil), m.Replace...) {
		if internalModule(r.Old.Path) {
			if err = m.DropReplace(r.Old.Path, r.Old.Version); err != nil {
				t.Fatal(err)
			}
		}
	}
	data, err := m.Format()
	if err != nil {
		t.Fatal(err)
	}
	write(t, path, data)
}

func TestIntegrationMissingNestedArchive(t *testing.T) {
	// Arrange. Even a published version must be unavailable when absent locally.
	proxy := t.TempDir()
	dir := t.TempDir()
	const version = "v0.11.1"
	const nested = "github.com/skosovsky/ragy/adapters/openai"
	base := filepath.Join(proxy, nested, "@v", version)
	write(t, base+".info", []byte(`{"Version":"v0.11.1","Time":"2026-01-01T00:00:00Z"}`))
	write(t, base+".mod", []byte("module "+nested+"\n\ngo 1.27.5\n"))
	source := t.TempDir()
	write(t, filepath.Join(source, "go.mod"), read(t, base+".mod"))
	write(t, filepath.Join(source, "example.go"), []byte("package openai\n"))
	var archive bytes.Buffer
	if err := modzip.CreateFromDir(&archive, module.Version{Path: nested, Version: version}, source); err != nil {
		t.Fatal(err)
	}
	write(t, base+".zip", archive.Bytes())
	command(t, dir, candidateEnv(t, proxy), "go", "mod", "download", nested+"@"+version)
	if err := os.Remove(base + ".zip"); err != nil {
		t.Fatal(err)
	}
	env := candidateEnv(t, proxy)
	cmd := exec.CommandContext(t.Context(), "go", "mod", "download", "-json", nested+"@"+version)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), env...)
	// Act.
	out, err := cmd.CombinedOutput()
	// Assert.
	if err == nil || !bytes.Contains(out, []byte("missing internal archive")) {
		t.Fatalf("expected closed proxy: %v %s", err, out)
	}
}
