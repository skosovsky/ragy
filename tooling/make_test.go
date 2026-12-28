//go:build !integration && !e2e

package tooling_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func makeFixture(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	for _, path := range []string{"Makefile", "scripts/check.py", "scripts/declarations.go"} {
		write(t, filepath.Join(root, path), read(t, filepath.Join(repoRoot(t), path)))
	}
	write(t, filepath.Join(root, "go.mod"), []byte("module example.invalid/root\n"))
	return root
}

func TestMakeDiscoversModules(t *testing.T) {
	// Arrange: new modules need no registry or Git staging; hidden/vendor trees are excluded.
	root := makeFixture(t)
	for _, dir := range []string{"adapters/new", "examples/new", ".cache/ignored", "vendor/ignored", "adapters/new/vendor/ignored"} {
		write(t, filepath.Join(root, dir, "go.mod"), []byte("module example.invalid/fixture\n"))
	}
	// Act.
	actual := command(t, root, nil, "make", "--no-print-directory", "-s", "modules")
	// Assert.
	if actual != ".\nadapters/new\nexamples/new" {
		t.Fatalf("discovered modules: %q", actual)
	}
}

func TestMakePropagatesToolFailures(t *testing.T) {
	for _, target := range []string{"test", "lint"} {
		t.Run(target, func(t *testing.T) {
			// Arrange: use the actual Make recipes with a failing tool.
			root := makeFixture(t)
			cmd := exec.CommandContext(t.Context(), "make", target)
			cmd.Dir = root
			cmd.Env = makeToolPath(t, root, "#!/bin/sh\nexit 1\n")
			// Act.
			out, err := cmd.CombinedOutput()
			// Assert.
			if err == nil {
				t.Fatalf("%s swallowed failure: %s", target, out)
			}
		})
	}
}

func TestMakeLintRejectsFormattingDiff(t *testing.T) {
	// Arrange: the pinned formatter returns a nonzero status when formatting differs.
	root := makeFixture(t)
	tool := filepath.Join(root, "golangci-lint")
	write(t, tool, []byte("#!/bin/sh\nif [ \"$1\" = fmt ]; then echo 'formatting differs'; exit 1; fi\n"))
	if err := os.Chmod(tool, 0700); err != nil {
		t.Fatal(err)
	}
	cmd := exec.CommandContext(t.Context(), "make", "lint")
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "PATH="+root+string(os.PathListSeparator)+os.Getenv("PATH"))
	// Act.
	out, err := cmd.CombinedOutput()
	// Assert.
	if err == nil || !strings.Contains(string(out), "formatting differs") {
		t.Fatalf("format gate: %v %s", err, out)
	}
}

func TestFuzzSelectsIndividualGoTargets(t *testing.T) {
	// Arrange: Go list output includes two fuzz targets, Unicode and tool diagnostics.
	root := makeFixture(t)
	tool := filepath.Join(root, "go")
	log := filepath.Join(root, "calls")
	write(t, tool, []byte(`#!/bin/sh
case "$1" in
list) echo '{}' ;;
run) printf '["example.invalid/fuzz","FuzzOne","a_test.go"]\n["example.invalid/fuzz","FuzzТекст","a_test.go"]\n' ;;
test) case " $* " in
*' -list='*) printf 'FuzzOne\nFuzzТекст\nok example.invalid/fuzz\n' ;;
*) printf '%s\n' "$*" >> "$CALLS"
   case "$*" in *FuzzOne*) name=FuzzOne ;; *) name=FuzzТекст ;; esac
   printf '{"Action":"pass","Package":"example.invalid/fuzz","Test":"%s"}\n' "$name" ;;
esac ;;
esac
`))
	if err := os.Chmod(tool, 0700); err != nil {
		t.Fatal(err)
	}
	// Act: discover targets using the normal Go executable lookup.
	command(
		t,
		root,
		[]string{"PATH=" + root + string(os.PathListSeparator) + os.Getenv("PATH"), "CALLS=" + log},
		"make",
		"fuzz",
	)
	// Assert: one anchored target per invocation, no broad pattern or diagnostic line.
	calls := string(read(t, log))
	if strings.Count(calls, "-fuzz=") != 2 || !strings.Contains(calls, "-fuzz=^FuzzOne$") ||
		!strings.Contains(calls, "-fuzz=^FuzzТекст$") || strings.Count(calls, "-fuzztime=30s") != 2 {
		t.Fatalf("incorrect fuzz selection: %s", calls)
	}
}

func TestFuzzStopsAfterCampaignFailure(t *testing.T) {
	// Arrange: listing succeeds; the first campaign fails before a second target.
	root := makeFixture(t)
	log := filepath.Join(root, "calls")
	cmd := exec.CommandContext(t.Context(), "make", "fuzz")
	cmd.Dir = root
	cmd.Env = append(makeToolPath(t, root, `#!/bin/sh
case "$1" in
list) echo '{}' ;;
run) printf '["example.invalid/fuzz","FuzzOne","a_test.go"]\n["example.invalid/fuzz","FuzzTwo","a_test.go"]\n' ;;
test) case " $* " in
*' -list='*) printf 'FuzzOne\nFuzzTwo\nok example.invalid/fuzz\n' ;;
*) printf '%s\n' "$*" >> "$CALLS"; exit 7 ;;
esac ;;
esac
`), "CALLS="+log)
	// Act.
	out, err := cmd.CombinedOutput()
	// Assert: the pipeline propagates failure and does not start another campaign.
	if err == nil {
		t.Fatalf("campaign failure swallowed: %s", out)
	}
	calls := string(read(t, log))
	if strings.Count(calls, "-fuzz=") != 1 || !strings.Contains(calls, "-fuzz=^FuzzOne$") {
		t.Fatalf("unexpected campaigns: %s", calls)
	}
}

func TestMakeTaggedProfilesExcludeOrdinaryTests(t *testing.T) {
	t.Parallel()
	// Arrange: an ordinary test fails if either tagged profile executes it.
	root := makeFixture(t)
	write(
		t,
		filepath.Join(root, "ordinary_test.go"),
		[]byte(
			"package fixture\nimport \"testing\"\nfunc TestOrdinary(t *testing.T) { t.Fatal(\"ordinary test executed\") }\n",
		),
	)
	for _, profile := range []struct{ tag, prefix string }{{"integration", "TestIntegration"}, {"e2e", "TestE2E"}} {
		code := "//go:build " + profile.tag + "\n\npackage fixture\nimport (\"os\"; \"testing\")\nfunc " + profile.prefix + "Marker(t *testing.T) { if err := os.WriteFile(os.Getenv(\"MARKER\"), []byte(\"executed\"),0600); err != nil { t.Fatal(err) } }\n"
		write(t, filepath.Join(root, profile.tag+"_test.go"), []byte(code))
		marker := filepath.Join(root, profile.tag+".marker")
		// Act.
		command(t, root, []string{"MARKER=" + marker}, "make", "test-"+profile.tag)
		// Assert: tagged tests actually executed, without the ordinary failing test.
		if string(read(t, marker)) != "executed" {
			t.Fatal("tagged test did not execute")
		}
	}
}

func TestMakePublicationUsesAllModules(t *testing.T) {
	// Arrange: every discovered module belongs to the same inventory.
	root := makeFixture(t)
	for _, dir := range []string{"packages/new", "examples/demo", "tooling", "vendor/ignored", ".cache/ignored"} {
		write(t, filepath.Join(root, dir, "go.mod"), []byte("module example.invalid/fixture\n"))
	}
	// Act.
	actual := command(t, root, nil, "make", "--no-print-directory", "-s", "modules")
	// Assert: a new library module requires no manually maintained list.
	if actual != ".\nexamples/demo\npackages/new\ntooling" {
		t.Fatalf("publication modules: %q", actual)
	}
}

func TestMakeStopsOnAnEarlierModuleFailure(t *testing.T) {
	for _, target := range []string{"test", "test-integration", "test-e2e", "lint", "bench", "cover", "fix", "fuzz"} {
		t.Run(target, func(t *testing.T) {
			// Arrange: the first module fails, but a later module would succeed.
			root := makeFixture(t)
			write(t, filepath.Join(root, "packages/last/go.mod"), []byte("module example.invalid/last\n"))
			cmd := exec.CommandContext(t.Context(), "make", target)
			cmd.Dir = root
			cmd.Env = makeToolPath(
				t,
				root,
				"#!/bin/sh\nif [ \"$1\" = config ]; then exit 0; fi\ncase \"$PWD\" in */last) exit 0;; *) exit 1;; esac\n",
			)
			// Act.
			out, err := cmd.CombinedOutput()
			// Assert: successful later modules cannot hide an earlier failure.
			if err == nil {
				t.Fatalf("earlier module failure swallowed: %s", out)
			}
		})
	}
}

func makeToolPath(t *testing.T, root, script string) []string {
	t.Helper()
	bin := filepath.Join(root, "bin")
	for _, name := range []string{"go", "golangci-lint"} {
		path := filepath.Join(bin, name)
		write(t, path, []byte(script))
		if err := os.Chmod(path, 0700); err != nil {
			t.Fatal(err)
		}
	}
	return append(os.Environ(), "PATH="+bin+string(os.PathListSeparator)+os.Getenv("PATH"))
}

func TestMakeRejectsMissingProfileAndVulnerableFixture(t *testing.T) {
	t.Parallel()
	for _, profile := range []string{"test-e2e", "test-integration", "vuln"} {
		t.Run(profile, func(t *testing.T) {
			t.Parallel()
			// Arrange.
			root := makeFixture(t)
			write(t, filepath.Join(root, "fixture.go"), []byte("package fixture\n"))
			write(
				t,
				filepath.Join(root, "lost_test.go"),
				[]byte(
					"//go:build race && integration\n\npackage fixture\nimport \"testing\"\nfunc TestLiveLost(t *testing.T) {}\n",
				),
			)
			write(
				t,
				filepath.Join(root, "probe_test.go"),
				[]byte("//go:build e2e\n\npackage fixture\nimport \"testing\"\nfunc TestForgotten(t *testing.T) {}\n"),
			)
			scanner := filepath.Join(root, "govulncheck")
			write(t, scanner, []byte(`#!/bin/sh
if [ "$1" = -version ]; then
  printf 'Scanner: govulncheck@v1.11.0\nDB updated: 2026-01-01 00:00:00 +0000 UTC\n'
  exit 0
fi
echo vulnerable-fixture
exit 3
`))
			if err := os.Chmod(scanner, 0700); err != nil {
				t.Fatal(err)
			}
			cmd := exec.CommandContext(t.Context(), "make", profile)
			cmd.Dir = root
			cmd.Env = append(os.Environ(), "PATH="+root+string(os.PathListSeparator)+os.Getenv("PATH"))
			want := "outside profile filter"
			if profile == "vuln" {
				want = "vulnerable-fixture"
			}
			// Act.
			out, err := cmd.CombinedOutput()
			// Assert.
			if err == nil || !strings.Contains(string(out), want) {
				t.Fatalf("unexpected gate outcome %v %s", err, out)
			}
		})
	}
}

func TestOfflineScannerContract(t *testing.T) {
	// Arrange. A harmless dependency and a synthetic database stay in a local fixture.
	root := makeFixture(t)
	script := filepath.Join(repoRoot(t), "tooling/testdata/scanner/fixture.py")
	// Act.
	out := command(t, root, nil, "python3", script)
	// Assert.
	if !strings.Contains(out, "govulncheck exit 3") || !strings.Contains(out, "govulncheck exit 0") {
		t.Fatal(out)
	}
}

func TestReleaseRejectsSkippedBenchmark(t *testing.T) {
	// Arrange.
	root := makeFixture(t)
	write(
		t,
		filepath.Join(root, "bench_test.go"),
		[]byte("package fixture\nimport \"testing\"\nfunc BenchmarkSkipped(b *testing.B){b.Skip(\"fixture skip\")}\n"),
	)
	cmd := exec.CommandContext(t.Context(), "make", "bench")
	cmd.Env = append(os.Environ(), "RELEASE_GATE=1")
	cmd.Dir = root
	// Act.
	out, err := cmd.CombinedOutput()
	// Assert.
	if err == nil || !strings.Contains(string(out), "fixture skip") ||
		!strings.Contains(string(out), "skipped release tests") {
		t.Fatalf("unexpected benchmark result %v %s", err, out)
	}
}

func TestMakeDetectsReplacedDeclaration(t *testing.T) {
	t.Parallel()
	// Arrange.
	root := makeFixture(t)
	for _, tag := range []string{"integration", "!integration"} {
		src := "//go:build " + tag + "\n\npackage fixture\nimport \"testing\"\nfunc TestContract(t *testing.T) {}\n"
		write(t, filepath.Join(root, strings.ReplaceAll(tag, "!", "no")+"_test.go"), []byte(src))
	}
	cmd := exec.CommandContext(t.Context(), "make", "test-integration")
	cmd.Dir = root
	// Act.
	out, err := cmd.CombinedOutput()
	// Assert.
	if err == nil || !strings.Contains(string(out), "outside profile filter") {
		t.Fatalf("different declaration silently excluded: %v %s", err, out)
	}
}

func TestMakeCountsSameNameAcrossPackages(t *testing.T) {
	t.Parallel()
	// Arrange.
	root := makeFixture(t)
	for _, pkg := range []string{"fixture", "fixture_test"} {
		src := "package " + pkg + "\nimport \"testing\"\nfunc TestSame(t *testing.T){t.Skip(\"fixture\")}\n"
		write(t, filepath.Join(root, pkg+"pkg_test.go"), []byte(src))
	}
	// Act.
	out := command(t, root, []string{"RELEASE_GATE=0"}, "make", "test")
	// Assert. Go reports both occurrences under one package path.
	if !strings.Contains(out, "selected 2 completed 2 skipped (including subtests) 2 unselected 0") {
		t.Fatal(out)
	}
}

func TestMakeRejectsFuzzOnlyOrdinaryTest(t *testing.T) {
	t.Parallel()
	// Arrange.
	root := makeFixture(t)
	write(t, filepath.Join(root, "fixture.go"), []byte("package fixture\n"))
	src := "//go:build fuzz\n\npackage fixture\nimport \"testing\"\nfunc TestLost(t *testing.T){t.Fatal(\"unselected\")}\n"
	write(t, filepath.Join(root, "lost_test.go"), []byte(src))
	cmd := exec.CommandContext(t.Context(), "make", "fuzz")
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "RELEASE_GATE=1")
	// Act.
	out, err := cmd.CombinedOutput()
	// Assert.
	if err == nil || !strings.Contains(string(out), "outside profile filter") ||
		!strings.Contains(string(out), "TestLost") {
		t.Fatalf("missing test: %v %s", err, out)
	}
}

func TestMakeRejectsSilentTestMain(t *testing.T) {
	t.Parallel()
	// Arrange. An absent prerequisite makes TestMain return before discovery.
	root := makeFixture(t)
	write(t, filepath.Join(root, "probe_test.go"), []byte(`//go:build integration

package fixture
import ("os";"testing")
func TestMain(m *testing.M) {
	if os.Getenv("FIXTURE_ENABLED") == "1" { os.Exit(m.Run()) }
}
func TestIntegrationProbe(t *testing.T) {}
func Testhelper() {}
type helper struct{}
func (helper) TestMethod() {}
func Example() {}
`))
	cmd := exec.CommandContext(t.Context(), "make", "test-integration")
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "FIXTURE_ENABLED=0", "RELEASE_GATE=1")
	// Act.
	out, err := cmd.CombinedOutput()
	// Assert.
	if err == nil || !strings.Contains(string(out), "TestIntegrationProbe") ||
		!strings.Contains(string(out), "discovery mismatch") {
		t.Fatalf("silent TestMain: %v %s", err, out)
	}
	got := command(t, root, []string{"FIXTURE_ENABLED=1"}, "make", "test-integration")
	if !strings.Contains(got, "selected 1 completed 1") {
		t.Fatal(got)
	}
}

func TestMakeCountsRunnableExamples(t *testing.T) {
	t.Parallel()
	// Arrange.
	root := makeFixture(t)
	write(t, filepath.Join(root, "example_test.go"), []byte(`package fixture
func Example() {
	// Output:
}
func Example_unlisted() {}
`))
	// Act.
	got := command(t, root, nil, "make", "test")
	// Assert.
	if !strings.Contains(got, "selected 1 completed 1") {
		t.Fatal(got)
	}
}

func TestMakeRejectsFailureWithSuccessfulExit(t *testing.T) {
	t.Parallel()
	// Arrange.
	root := makeFixture(t)
	write(t, filepath.Join(root, "fail_test.go"), []byte(`package fixture
import ("os";"testing")
func TestMain(m *testing.M){m.Run();os.Exit(0)}
func TestLost(t *testing.T){t.Error("failed test")}
`))
	cmd := exec.CommandContext(t.Context(), "make", "test")
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "RELEASE_GATE=1")
	// Act.
	out, err := cmd.CombinedOutput()
	// Assert.
	if err == nil || !strings.Contains(string(out), "failed test events") ||
		!strings.Contains(string(out), "TestLost") ||
		!strings.Contains(string(out), "exit 0 selected 1") {
		t.Fatalf("masked failure: %v %s", err, out)
	}
}

func TestMakeIsolatesOptionalProbes(t *testing.T) {
	// Arrange. No HTTP transport. The imitation reports its environment and selection via a local marker.
	root := makeFixture(t)
	if live, err := os.ReadFile(filepath.Join(repoRoot(t), "scripts/live.py")); err == nil {
		write(t, filepath.Join(root, "scripts/live.py"), live)
	}
	write(t, filepath.Join(root, "adapters/jina/dense/probe.txt"), nil)
	write(t, filepath.Join(root, "adapters/openai/dense/probe.txt"), nil)
	goPath := filepath.Join(root, "go")
	write(t, goPath, []byte(`#!/bin/sh
echo "$PWD $*" >> "$HOME/marker"
echo "private-fixture-value" >&2
test -z "$OPENAI_API_KEY$GEMINI_API_KEY$COHERE_API_KEY$RAGY_LIVE_GEMINI$RAGY_GEMINI_IMAGE" || exit 11
test "$RAGY_LIVE_PROVIDERS" = 1 || exit 12
test "$JINA_DENSE_MODEL" = jina-embeddings-v5-text-nano || exit 14
if test "$JINA_API_KEY" = wrong; then
  echo '{"Action":"build-fail","ImportPath":"example.invalid/fixture"}'
  exit 1
fi
test "$JINA_API_KEY" = private-fixture-value || exit 13
echo '{"Action":"run","Test":"TestLiveProviderSmoke","Package":"github.com/skosovsky/ragy/adapters/jina/dense"}'
echo '{"Action":"pass","Test":"TestLiveProviderSmoke","Package":"github.com/skosovsky/ragy/adapters/jina/dense"}'
`))
	if err := os.Chmod(goPath, 0700); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		probe, key, confirm, gate, want string
		ok                              bool
	}{
		{"", "", "", "", "invalid-selection", false},
		{"jina-typo", "fake", "approved", "", "invalid-selection", false},
		{"jina-dense", "", "approved", "", "missing-profile", false},
		{"jina-dense", "private-fixture-value", "", "", "approval-required", false},
		{"jina-dense", "private-fixture-value", "approved", "1", "release-gate", false},
		{"jina-dense", "private-fixture-value", "approved", "", "PASS", true},
		{"jina-dense", "wrong", "approved", "", "FAIL build-failed probe_attempts=0", false},
	} {
		cmd := exec.CommandContext(t.Context(), "make", "test-live")
		cmd.Dir = root
		cmd.Env = []string{
			"PATH=" + root + ":" + os.Getenv("PATH"),
			"HOME=" + root,
			"LIVE_PROBE=" + tc.probe,
			"LIVE_CONFIRM=" + tc.confirm,
			"RELEASE_GATE=" + tc.gate,
			"JINA_API_KEY=" + tc.key,
			"OPENAI_API_KEY=fake",
			"COHERE_API_KEY=fake",
			"GEMINI_API_KEY=fake",
			"RAGY_LIVE_GEMINI=1",
			"RAGY_GEMINI_IMAGE=fake",
			"RAGY_LIVE_PROVIDERS=1",
			"JINA_DENSE_MODEL=jina-embeddings-v5-text-nano",
		}
		// Act.
		out, err := cmd.CombinedOutput()
		// Assert.
		if (err == nil) != tc.ok || !strings.Contains(string(out), tc.want) ||
			strings.Contains(string(out), "private-fixture-value") {
			t.Fatalf("unexpected diagnostic status for %s", tc.want)
		}
	}
	got := string(read(t, filepath.Join(root, "marker")))
	if strings.Count(got, "\n") != 2 || strings.Count(got, "-run=^TestLiveProviderSmoke$") != 2 ||
		strings.Count(got, "/adapters/jina/dense ") != 2 {
		t.Fatal("unexpected dispatch", got)
	}
}

func TestOptionalFilesStayOutsideMandatoryDiscovery(t *testing.T) {
	t.Parallel()
	// Arrange. Even an inherited live tag cannot add a provider to ordinary tests.
	root := makeFixture(t)
	write(
		t,
		filepath.Join(root, "local_test.go"),
		[]byte("package fixture\nimport \"testing\"\nfunc TestLocalCapture(t *testing.T) {}\n"),
	)
	write(
		t,
		filepath.Join(root, "probe_test.go"),
		[]byte(
			"//go:build live\n\npackage fixture\nimport \"testing\"\nfunc TestLiveProbe(t *testing.T){t.Fatal(\"provider selected\")}\n",
		),
	)
	// Act.
	out := command(t, root, []string{"GOFLAGS=-tags=live", "RELEASE_GATE=1", "RAGY_LIVE_PROVIDERS=1"}, "make", "test")
	// Assert.
	if !strings.Contains(out, "TestLocalCapture") || strings.Contains(out, "TestLiveProbe") ||
		!strings.Contains(out, "selected 1 completed 1") {
		t.Fatal(out)
	}
}

func TestDiagnosticPreviewNeedsAModel(t *testing.T) {
	for _, tc := range []struct {
		probe, variable string
		models          []string
	}{
		{"cohere-rerank", "COHERE_RERANK_MODEL", []string{"rerank-v5.0-fast", "rerank-v5.0-pro"}},
		{"jina-dense", "JINA_DENSE_MODEL", []string{
			"jina-embeddings-v3", "jina-embeddings-v5-text-small", "jina-embeddings-v5-text-nano",
		}},
		{"gemini-dense", "GEMINI_DENSE_MODEL", []string{"gemini-embedding-001", "gemini-embedding-2"}},
	} {
		// Arrange.
		root := makeFixture(t)
		write(t, filepath.Join(root, "scripts/live.py"), read(t, filepath.Join(repoRoot(t), "scripts/live.py")))
		preview := func(model string) (string, error) {
			cmd := exec.CommandContext(t.Context(), "make", "--no-print-directory", "live-list", "LIVE_PROBE="+tc.probe)
			cmd.Dir = root
			cmd.Env = append(os.Environ(), tc.variable+"="+model)
			out, err := cmd.CombinedOutput()
			return strings.TrimSpace(string(out)), err
		}
		for _, model := range tc.models {
			// Act.
			out, err := preview(model)
			// Assert.
			if err != nil || !strings.HasSuffix(out, " "+model) {
				t.Errorf("wrong preview of %s: %s", model, out)
			}
		}
		for _, model := range []string{"typo", "", strings.Join(tc.models, "|"), "jina-embeddings-v5-omni-small"} {
			if out, err := preview(model); err == nil || !strings.Contains(out, "missing-profile") {
				t.Errorf("%s accepted %q", tc.probe, model)
			}
		}
	}
}

func TestDiagnosticAccounting(t *testing.T) {
	// Arrange. Exercise real Go JSON framing on a local test with no network calls.
	root := makeFixture(t)
	write(t, filepath.Join(root, "scripts/live.py"), read(t, filepath.Join(repoRoot(t), "scripts/live.py")))
	dir := filepath.Join(root, "adapters/jina/dense")
	write(t, filepath.Join(dir, "go.mod"), []byte("module github.com/skosovsky/ragy/adapters/jina/dense\n"))
	write(t, filepath.Join(dir, "live_test.go"), []byte(`package dense
import ("os";"testing")
func TestLiveProviderSmoke(t *testing.T){
	t.Logf("RAGY_USAGE tokens=%d known=%t units=%d known=%t",12,true,0,false)
	switch os.Getenv("JINA_API_KEY"){
	case "fixture-skip":t.Skip("fixture-skip")
	case "fixture-failure":t.Fatal("fixture-failure")
	}
}
`))
	for _, tc := range []struct{ key, want string }{{"fixture-success", "PASS"}, {"fixture-failure", "FAIL test-failed"}, {"fixture-skip", "FAIL skipped"}, {"", "NOT_RUN missing-profile"}} {
		cmd := exec.CommandContext(t.Context(), "make", "test-live", "LIVE_PROBE=jina-dense", "LIVE_CONFIRM=approved")
		cmd.Dir = root
		cmd.Env = append(os.Environ(), "RELEASE_GATE=0", "JINA_API_KEY="+tc.key, "RAGY_LIVE_PROVIDERS=1",
			"JINA_DENSE_MODEL=jina-embeddings-v5-text-small")
		// Act.
		out, err := cmd.CombinedOutput()
		// Assert.
		report := string(out)
		if (err == nil) != (tc.want == "PASS") || !strings.Contains(report, tc.want) ||
			!strings.Contains(report, "jina-dense jina-embeddings-v5-text-small") ||
			!strings.Contains(report, "sha=") ||
			strings.Contains(report, "fixture-") {
			t.Errorf("bad status for %s", tc.want)
		}
		if tc.key != "" && !strings.Contains(report, "input_tokens=12 billed_units=unknown") {
			t.Errorf("missing usage for %s", tc.want)
		}
	}
}

func TestCompareIsolatesOpenAIEnvironment(t *testing.T) {
	// Arrange.
	root := makeFixture(t)
	write(
		t,
		filepath.Join(root, "scripts/compare.py"),
		[]byte("import os\nassert not any(k.startswith('OPENAI_') for k in os.environ)\n"),
	)
	t.Setenv("OPENAI_CUSTOM_HEADERS", "X-Example: fixture")
	t.Setenv("OPENAI_ADMIN_KEY", "fixture")
	cmd := exec.CommandContext(t.Context(), "make", "compare")
	cmd.Dir = root

	// Act.
	out, err := cmd.CombinedOutput()

	// Assert.
	if err != nil {
		t.Fatalf("compare environment: %v %s", err, out)
	}
}
