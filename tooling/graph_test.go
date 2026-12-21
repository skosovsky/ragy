//go:build !integration && !e2e

package tooling_test

import (
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/mod/semver"
)

func graphViolations(t *testing.T, dir string) []string {
	t.Helper()
	floors := map[string]string{
		"golang.org/x/net":       "v0.64.0",
		"google.golang.org/grpc": "v1.83.1",
	}
	const format = "{{.Path}} {{if .Replace}}replace{{else}}{{.Version}}{{end}}"
	selected := command(t, dir, nil, "go", "list", "-mod=readonly", "-m", "-f", format, "all")
	var problems []string
	for line := range strings.SplitSeq(selected, "\n") {
		name, version, _ := strings.Cut(line, " ")
		if minimum, ok := floors[name]; ok && semver.Compare(version, minimum) < 0 {
			problems = append(problems, line+" requires "+minimum)
		}
	}
	return problems
}

func TestStandaloneGraphs(t *testing.T) {
	// Arrange.
	root := repoRoot(t)
	modules := strings.FieldsSeq(command(t, root, nil, "make", "--no-print-directory", "-s", "modules"))
	for module := range modules {
		t.Run(module, func(t *testing.T) {
			// Act.
			problems := graphViolations(t, filepath.Join(root, module))
			// Assert.
			if len(problems) > 0 {
				t.Error(problems)
			}
		})
	}
}

func TestGraphRejectsDowngrade(t *testing.T) {
	// Arrange. Resolve a local copy with a historical requirement and its original sums.
	dir := t.TempDir()
	write(
		t,
		filepath.Join(dir, "go.mod"),
		[]byte("module example.invalid/client\n\ngo 1.27.5\n\nrequire golang.org/x/net v0.60.0\n"),
	)
	command(t, dir, nil, "go", "mod", "download", "golang.org/x/net")
	// Act.
	problems := graphViolations(t, dir)
	// Assert.
	if len(problems) != 1 || !strings.Contains(problems[0], "golang.org/x/net v0.60.0") {
		t.Fatal(problems)
	}
}
