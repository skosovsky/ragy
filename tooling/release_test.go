//go:build !integration && !e2e

package tooling_test

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

type releaseFixture struct{ repo, remote, source, initialRefs string }

func newReleaseFixture(t *testing.T) releaseFixture {
	t.Helper()
	base := t.TempDir()
	repo := filepath.Join(base, "caller")
	remote := filepath.Join(base, "remote.git")
	command(t, base, nil, "git", "init", "--bare", "--quiet", remote)
	command(t, base, nil, "git", "init", "--quiet", "-b", "main", repo)
	for _, pair := range [][2]string{{"user.name", "Fixture"}, {"user.email", "fixture@example.invalid"}, {"commit.gpgsign", "true"}, {"tag.gpgsign", "true"}, {"push.gpgsign", "true"}, {"gpg.program", "/nonexistent/signing-disabled"}} {
		command(t, repo, nil, "git", "config", pair[0], pair[1])
	}
	command(t, repo, nil, "git", "remote", "add", "origin", remote)
	write(t, filepath.Join(repo, "scripts/release.sh"), read(t, filepath.Join(repoRoot(t), "scripts/release.sh")))
	write(t, filepath.Join(repo, "scripts/graph.py"), read(t, filepath.Join(repoRoot(t), "scripts/graph.py")))
	write(t, filepath.Join(repo, "docs/releases/v0.12.0/NOTICE.md"), []byte("fixture notice"))
	write(t, filepath.Join(repo, "go.mod"), []byte("module github.com/skosovsky/ragy\n\ngo 1.27.5\n"))
	write(t, filepath.Join(repo, "fixture.go"), []byte("package fixture\n"))
	write(
		t,
		filepath.Join(repo, "packages/Demo/go.mod"),
		[]byte(
			"module github.com/skosovsky/ragy/packages/Demo\n\ngo 1.27.5\n\nrequire github.com/skosovsky/ragy v0.0.0\n\nreplace github.com/skosovsky/ragy => ../..\n",
		),
	)
	write(
		t,
		filepath.Join(repo, "packages/Demo/adapter.go"),
		[]byte("package adapter\nimport _ \"github.com/skosovsky/ragy\"\n"),
	)
	write(
		t,
		filepath.Join(repo, "Makefile"),
		[]byte(`test-live:
	@exit 91
lint test test-integration test-e2e vuln cover fuzz bench:
	@test ! -f reject-check
	@test "$@" != bench || test ! -f reject-candidate || grep -q replace packages/Demo/go.mod
modules:
	@printf '.\npackages/Demo\n'
`),
	)
	command(t, repo, nil, "git", "add", ".")
	command(t, repo, nil, "git", "commit", "--no-gpg-sign", "--quiet", "-m", "fixture")
	command(t, repo, nil, "git", "push", "--no-signed", "origin", "main")
	initialRefs := command(t, repo, nil, "git", "ls-remote", "--refs", remote)
	write(t, filepath.Join(repo, "source.txt"), []byte("unpublished source\n"))
	command(t, repo, nil, "git", "add", "source.txt")
	command(t, repo, nil, "git", "commit", "--no-gpg-sign", "--quiet", "-m", "source")
	source := command(t, repo, nil, "git", "rev-parse", "HEAD")
	return releaseFixture{repo: repo, remote: remote, source: source, initialRefs: initialRefs}
}

func (f releaseFixture) invoke(t *testing.T, args ...string) (string, error) {
	t.Helper()
	return f.answer(t, "y", args...)
}

func (f releaseFixture) answer(t *testing.T, answer string, args ...string) (string, error) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, "bash", append([]string{"scripts/release.sh"}, args...)...)
	isolateProcess(cmd)
	cmd.Dir = f.repo
	cmd.Env = append(os.Environ(), "GOWORK=off", "GONOSUMDB=example.invalid/*")
	cmd.Stdin = strings.NewReader(answer + "\n")
	cmd.WaitDelay = 5 * time.Second
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func TestReleasePreservesCallerAndPublishesExactRefs(t *testing.T) {
	t.Parallel()
	// Arrange: unrelated local tag and private untracked contents.
	f := newReleaseFixture(t)
	command(t, f.repo, nil, "git", "tag", "unrelated")
	write(t, filepath.Join(f.repo, "private.txt"), []byte("private"))
	before := command(t, f.repo, nil, "git", "status", "--porcelain")
	// Act.
	out, err := f.invoke(t, "patch", f.source)
	// Assert.
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if got := command(t, f.repo, nil, "git", "rev-parse", "HEAD"); got != f.source {
		t.Fatal("caller HEAD changed")
	}
	if got := command(t, f.repo, nil, "git", "status", "--porcelain"); got != before {
		t.Fatal("caller contents changed")
	}
	refs := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote)
	if !strings.Contains(refs, "refs/tags/v0.0.1") || strings.Contains(refs, "unrelated") {
		t.Fatalf("wrong refs %s", refs)
	}
	for _, op := range []string{"inspect", "resume", "finish"} {
		if out, err := f.invoke(t, op); err != nil {
			t.Fatalf("%s: %v\n%s", op, err, out)
		} else if op == "inspect" && !strings.Contains(out, "remote-main: "+f.source) {
			t.Fatalf("stale main after delivery: %s", out)
		}
	}
}

func TestReleaseRejectsDirtySourceAndFailedGate(t *testing.T) {
	t.Parallel()
	for _, mode := range []string{"dirty", "staged", "gate"} {
		t.Run(mode, func(t *testing.T) {
			t.Parallel()
			// Arrange.
			f := newReleaseFixture(t)
			if mode == "gate" {
				write(t, filepath.Join(f.repo, "reject-check"), []byte("fail"))
				command(t, f.repo, nil, "git", "add", "reject-check")
				command(t, f.repo, nil, "git", "commit", "--no-gpg-sign", "--quiet", "-m", "reject gate")
				f.source = command(t, f.repo, nil, "git", "rev-parse", "HEAD")
			} else {
				write(t, filepath.Join(f.repo, "fixture.go"), []byte("package changed\n"))
				if mode == "staged" {
					command(t, f.repo, nil, "git", "add", "fixture.go")
				}
			}
			// Act.
			out, err := f.invoke(t, "patch", f.source)
			// Assert.
			if err == nil {
				t.Fatalf("unexpected success: %s", out)
			}
			if refs := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote); refs != f.initialRefs {
				t.Fatalf("gate published %s", refs)
			}
		})
	}
}

func TestReleaseRecoveryAfterRejectedPush(t *testing.T) {
	t.Parallel()
	// Arrange: actual remote rejecting hook.
	f := newReleaseFixture(t)
	hook := filepath.Join(f.remote, "hooks/pre-receive")
	write(t, hook, []byte("#!/bin/sh\nexit 1\n"))
	if err := os.Chmod(hook, 0700); err != nil {
		t.Fatal(err)
	}
	// Act: failure keeps immutable candidate; subsequent retry publishes that same object.
	out, err := f.invoke(t, "patch", f.source)
	if err == nil {
		t.Fatalf("rejected push succeeded: %s", out)
	}
	record := filepath.Join(f.repo, ".git/library-releases/active")
	candidate := string(read(t, filepath.Join(record, "candidate")))
	if err = os.Remove(hook); err != nil {
		t.Fatal(err)
	}
	if out, err = f.invoke(t, "resume"); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	// Assert.
	if string(read(t, filepath.Join(record, "candidate"))) != candidate {
		t.Fatal("retry replaced candidate")
	}
	if !strings.Contains(
		command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote),
		strings.TrimSpace(candidate),
	) {
		t.Fatal("wrong published object")
	}
}

func TestReleaseRejectsChangedCandidateAndUnknownOutcome(t *testing.T) {
	t.Parallel()
	for _, mode := range []string{"candidate", "unknown", "destination", "collision", "hidden", "rewrite", "shadow"} {
		t.Run(mode, func(t *testing.T) {
			t.Parallel()
			// Arrange: retain a candidate after rejecting publication.
			f := newReleaseFixture(t)
			hook := filepath.Join(f.remote, "hooks/pre-receive")
			write(t, hook, []byte("#!/bin/sh\nexit 1\n"))
			if err := os.Chmod(hook, 0700); err != nil {
				t.Fatal(err)
			}
			if out, err := f.invoke(t, "patch", f.source); err == nil {
				t.Fatalf("expected rejection: %s", out)
			}
			record := filepath.Join(f.repo, ".git/library-releases/active")
			if err := os.Remove(hook); err != nil {
				t.Fatal(err)
			}
			checkout := filepath.Join(record, "checkout")
			switch mode {
			case "hidden":
				command(t, checkout, nil, "git", "update-index", "--assume-unchanged", "fixture.go")
				write(t, filepath.Join(checkout, "fixture.go"), []byte("package different\n"))
			case "rewrite":
				command(t, checkout, nil, "git", "config", "url."+f.remote+" with space.pushInsteadOf", f.remote)
			case "shadow":
				command(t, checkout, nil, "git", "config", "remote."+f.remote+".url", f.remote)
				command(t, checkout, nil, "git", "config", "remote."+f.remote+".pushurl", f.remote+"-other")
			case "candidate":
				write(t, filepath.Join(record, "checkout/fixture.go"), []byte("package changed\n"))
			case "unknown":
				write(t, filepath.Join(record, "status"), []byte("unknown\n"))
			case "destination":
				command(t, f.repo, nil, "git", "remote", "set-url", "origin", f.remote+"-other")
			case "collision":
				write(t, filepath.Join(record, "refs"), []byte("refs/tags/v0.0.1 "+strings.Repeat("0", 40)+"\n"))
			}
			// Act / Assert.
			if out, err := f.invoke(t, "resume"); err == nil {
				t.Fatalf("unsafe resume: %s", out)
			} else if strings.Contains(out, "Publish these") || strings.Contains(out, "Destination:") {
				t.Fatalf("unsafe confirmation: %s", out)
			}
		})
	}
}

func TestReleaseChecksSelectedSource(t *testing.T) {
	t.Parallel()
	// Arrange: current HEAD differs from the explicitly selected, failing source.
	f := newReleaseFixture(t)
	write(t, filepath.Join(f.repo, "reject-check"), []byte("failure"))
	command(t, f.repo, nil, "git", "add", "reject-check")
	command(t, f.repo, nil, "git", "commit", "--no-gpg-sign", "--quiet", "-m", "failing source")
	selected := command(t, f.repo, nil, "git", "rev-parse", "HEAD")
	command(t, f.repo, nil, "git", "rm", "reject-check")
	command(t, f.repo, nil, "git", "commit", "--no-gpg-sign", "--quiet", "-m", "passing head")
	// Act.
	out, err := f.invoke(t, "patch", selected)
	// Assert: checking only the current passing HEAD would incorrectly publish.
	if err == nil {
		t.Fatalf("unverified source published: %s", out)
	}
	if refs := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote); refs != f.initialRefs {
		t.Fatal(refs)
	}
}

func TestReleaseRequiresAtomicPush(t *testing.T) {
	t.Parallel()
	// Arrange: server does not advertise the required atomic capability.
	f := newReleaseFixture(t)
	command(t, f.repo, nil, "git", "--git-dir="+f.remote, "config", "receive.advertiseAtomic", "false")
	// Act.
	out, err := f.invoke(t, "patch", f.source)
	// Assert: no silent fallback to non-atomic publication.
	if err == nil {
		t.Fatalf("non-atomic release succeeded: %s", out)
	}
	if refs := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote); refs != f.initialRefs {
		t.Fatal(refs)
	}
}

func TestReleaseUnknownRequiresSuccessfulInspection(t *testing.T) {
	t.Parallel()
	// Arrange: prepared candidate after server rejection.
	f := newReleaseFixture(t)
	hook := filepath.Join(f.remote, "hooks/pre-receive")
	write(t, hook, []byte("#!/bin/sh\nexit 1\n"))
	if err := os.Chmod(hook, 0700); err != nil {
		t.Fatal(err)
	}
	if out, err := f.invoke(t, "patch", f.source); err == nil {
		t.Fatal(out)
	}
	moved := f.remote + "-offline"
	if err := os.Rename(f.remote, moved); err != nil {
		t.Fatal(err)
	}
	// Act: unavailable remote observation records unknown.
	if out, err := f.invoke(t, "inspect"); err != nil {
		t.Fatalf("%v %s", err, out)
	}
	record := filepath.Join(f.repo, ".git/library-releases/active")
	if strings.TrimSpace(string(read(t, filepath.Join(record, "status")))) != "unknown" {
		t.Fatal("unknown not retained")
	}
	if err := os.Rename(moved, f.remote); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(hook); err != nil {
		t.Fatal(err)
	}
	// Assert: resume remains blocked until inspect resolves uncertainty.
	if out, err := f.invoke(t, "resume"); err == nil {
		t.Fatalf("unknown resume succeeded: %s", out)
	}
	if out, err := f.invoke(t, "inspect"); err != nil {
		t.Fatalf("%v %s", err, out)
	}
	if out, err := f.invoke(t, "resume"); err != nil {
		t.Fatalf("%v %s", err, out)
	}
}

func TestReleaseRetainsInterruptedCandidate(t *testing.T) {
	t.Parallel()
	// Arrange: emulate interruption after candidate/ref creation, before phase bookkeeping.
	f := newReleaseFixture(t)
	hook := filepath.Join(f.remote, "hooks/pre-receive")
	write(t, hook, []byte("#!/bin/sh\nexit 1\n"))
	if err := os.Chmod(hook, 0700); err != nil {
		t.Fatal(err)
	}
	if out, err := f.invoke(t, "patch", f.source); err == nil {
		t.Fatal(out)
	}
	record := filepath.Join(f.repo, ".git/library-releases/active")
	candidate := string(read(t, filepath.Join(record, "candidate")))
	write(t, filepath.Join(record, "phase"), []byte("preparing\n"))
	if err := os.Remove(hook); err != nil {
		t.Fatal(err)
	}
	// Act.
	out, err := f.invoke(t, "resume")
	// Assert.
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if string(read(t, filepath.Join(record, "candidate"))) != candidate {
		t.Fatal("candidate replaced after interruption")
	}
}

func TestReleaseRejectsExistingTags(t *testing.T) {
	t.Parallel()
	for _, location := range []string{"local", "remote"} {
		t.Run(location, func(t *testing.T) {
			t.Parallel()
			// Arrange: an annotated tag already reserves the next adapter version.
			f := newReleaseFixture(t)
			tag := "packages/Demo/v0.0.1"
			command(t, f.repo, nil, "git", "tag", "-a", tag, "-m", "reserved")
			if location == "remote" {
				command(t, f.repo, nil, "git", "push", "--no-signed", "origin", "refs/tags/"+tag)
				command(t, f.repo, nil, "git", "tag", "-d", tag)
			}
			before := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote)
			// Act.
			out, err := f.invoke(t, "patch", f.source)
			// Assert: no overwritten tag and no partial root publication.
			if err == nil || !strings.Contains(out, "tag collision") {
				t.Fatalf("collision accepted: %v %s", err, out)
			}
			if got := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote); got != before {
				t.Fatal("remote changed after collision")
			}
		})
	}
}

func TestReleaseObservesSuccessfulPushDespiteTransportError(t *testing.T) {
	// Arrange: transport reports failure after the real atomic push has completed.
	f := newReleaseFixture(t)
	realGit, err := exec.LookPath("git")
	if err != nil {
		t.Fatal(err)
	}
	bin := t.TempDir()
	shim := filepath.Join(bin, "git")
	write(t, shim, []byte(`#!/bin/bash
case " $* " in
*' push --atomic '*) "$REAL_GIT" "$@"; exit 75 ;;
*) exec "$REAL_GIT" "$@" ;;
esac
`))
	if err = os.Chmod(shim, 0700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("REAL_GIT", realGit)
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	// Act.
	out, err := f.invoke(t, "patch", f.source)
	// Assert: exact remote identities resolve ambiguity, without a second candidate.
	if err != nil || !strings.Contains(out, "Published and verified") {
		t.Fatalf("publication was not observed: %v %s", err, out)
	}
}

func TestReleaseBreakVersionPolicy(t *testing.T) {
	t.Parallel()
	for _, baseline := range []string{"v0.11.1", "v1.2.3"} {
		t.Run(baseline, func(t *testing.T) {
			t.Parallel()
			// Arrange: version selection must use the destination's root tags.
			f := newReleaseFixture(t)
			command(t, f.repo, nil, "git", "tag", baseline)
			command(t, f.remote, nil, "git", "update-ref", "refs/tags/adapters/refs/tags/v9.0.0", "main")
			command(t, f.repo, nil, "git", "push", "--no-signed", "origin", "refs/tags/"+baseline)
			before := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote)
			// Act.
			out, err := f.invoke(t, "break", f.source)
			// Assert.
			refs := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote)
			switch {
			case baseline == "v1.2.3":
				if err == nil || !strings.Contains(out, "import-version migration") || refs != before {
					t.Fatalf("unprepared major migration: %v %s", err, out)
				}
			case err != nil || !strings.Contains(refs, "refs/tags/packages/Demo/v0.12.0"):
				t.Fatalf("incorrect v0 break: %v %s", err, out)
			default:
				candidate := command(t, f.remote, nil, "git", "rev-parse", "refs/tags/v0.12.0")
				raw := command(t, f.remote, nil, "git", "cat-file", "-p", candidate)
				if strings.Contains(raw, "gpgsig ") || candidate == f.source ||
					command(t, f.remote, nil, "git", "cat-file", "-t", candidate) != "commit" ||
					command(t, f.remote, nil, "git", "rev-parse", "refs/tags/packages/Demo/v0.12.0") != candidate {
					t.Fatalf("unexpected candidate %s", raw)
				}
			}
		})
	}
}

func TestReleasePublishesSourceAndPreparedManifests(t *testing.T) {
	t.Parallel()
	// Arrange: release an older ancestor while the caller remains ahead.
	f := newReleaseFixture(t)
	write(t, filepath.Join(f.repo, "later.txt"), []byte("later\n"))
	command(t, f.repo, nil, "git", "add", "later.txt")
	command(t, f.repo, nil, "git", "commit", "--no-gpg-sign", "--quiet", "-m", "later")
	head := command(t, f.repo, nil, "git", "rev-parse", "HEAD")
	// Act.
	out, err := f.invoke(t, "patch", f.source)
	// Assert.
	if err != nil {
		t.Fatalf("%v %s", err, out)
	}
	if got := command(t, f.repo, nil, "git", "--git-dir="+f.remote, "rev-parse", "main"); got != f.source {
		t.Fatalf("main = %s, want source %s", got, f.source)
	}
	if got := command(t, f.repo, nil, "git", "rev-parse", "HEAD"); got != head {
		t.Fatal("local main moved")
	}
	changed := command(t, f.repo, nil, "git", "--git-dir="+f.remote, "diff", "--name-only", "main", "v0.0.1")
	if changed != "packages/Demo/go.mod\npackages/Demo/go.sum" {
		t.Fatalf("expected only pinned module and verified checksums: %s", changed)
	}
	sourceMod := command(t, f.repo, nil, "git", "--git-dir="+f.remote, "show", "main:packages/Demo/go.mod")
	candidateMod := command(t, f.repo, nil, "git", "--git-dir="+f.remote, "show", "v0.0.1:packages/Demo/go.mod")
	if !strings.Contains(sourceMod, "replace") || strings.Contains(candidateMod, "replace") ||
		!strings.Contains(candidateMod, "v0.0.1") {
		t.Fatalf("source/candidate manifests: %s / %s", sourceMod, candidateMod)
	}
}

func TestReleaseRejectsInvalidMain(t *testing.T) {
	t.Parallel()
	for _, mode := range []string{"detached", "feature", "foreign-source", "diverged", "missing-remote-main", "legacy-record", "previous-format"} {
		t.Run(mode, func(t *testing.T) {
			t.Parallel()
			// Arrange.
			f := newReleaseFixture(t)
			switch mode {
			case "detached":
				command(t, f.repo, nil, "git", "checkout", "--detach")
			case "feature":
				command(t, f.repo, nil, "git", "checkout", "-b", "feature")
			case "foreign-source":
				command(t, f.repo, nil, "git", "checkout", "-b", "feature")
				command(t, f.repo, nil, "git", "commit", "--no-gpg-sign", "--allow-empty", "-m", "foreign")
				f.source = command(t, f.repo, nil, "git", "rev-parse", "HEAD")
				command(t, f.repo, nil, "git", "checkout", "main")
			case "diverged":
				command(t, f.repo, nil, "git", "checkout", "-b", "remote-change", "HEAD^")
				command(t, f.repo, nil, "git", "commit", "--no-gpg-sign", "--allow-empty", "-m", "remote")
				command(t, f.repo, nil, "git", "push", "--no-signed", "origin", "HEAD:main")
				command(t, f.repo, nil, "git", "checkout", "main")
			case "missing-remote-main":
				command(t, f.repo, nil, "git", "--git-dir="+f.remote, "update-ref", "-d", "refs/heads/main")
			case "previous-format":
				write(t, filepath.Join(f.repo, ".git/library-releases/active/format"), []byte("2\n"))
			case "legacy-record":
				if err := os.MkdirAll(filepath.Join(f.repo, ".git/ragy-releases/shell-active"), 0755); err != nil {
					t.Fatal(err)
				}
			}
			before := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote)
			// Act.
			out, err := f.invoke(t, "patch", f.source)
			// Assert.
			if err == nil {
				t.Fatalf("unsafe release: %s", out)
			}
			if got := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote); got != before {
				t.Fatal("remote changed")
			}
		})
	}
}

func TestReleaseRecoveryAfterMainAdvances(t *testing.T) {
	t.Parallel()
	// Arrange: complete a publication, then move remote main forward.
	f := newReleaseFixture(t)
	if out, err := f.invoke(t, "patch", f.source); err != nil {
		t.Fatalf("%v %s", err, out)
	}
	record := filepath.Join(f.repo, ".git/library-releases/active")
	candidate := string(read(t, filepath.Join(record, "candidate")))
	command(t, f.repo, nil, "git", "commit", "--no-gpg-sign", "--allow-empty", "-m", "next work")
	command(t, f.repo, nil, "git", "push", "--no-signed", "origin", "main")
	before := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote)
	// Act.
	out, err := f.invoke(t, "resume")
	// Assert: ancestry proves source delivery; recovery must never rewind main.
	if err != nil {
		t.Fatalf("%v %s", err, out)
	}
	if got := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote); got != before {
		t.Fatal("recovery changed refs")
	}
	if got := string(read(t, filepath.Join(record, "candidate"))); got != candidate {
		t.Fatal("candidate changed")
	}
}

func TestReleaseRejectsMainAdvancingDuringPreparation(t *testing.T) {
	t.Parallel()
	// Arrange: a prepared candidate was retained after rejected push.
	f := newReleaseFixture(t)
	hook := filepath.Join(f.remote, "hooks/pre-receive")
	write(t, hook, []byte("#!/bin/sh\nexit 1\n"))
	if err := os.Chmod(hook, 0700); err != nil {
		t.Fatal(err)
	}
	if out, err := f.invoke(t, "patch", f.source); err == nil {
		t.Fatal(out)
	}
	if err := os.Remove(hook); err != nil {
		t.Fatal(err)
	}
	command(t, f.repo, nil, "git", "commit", "--no-gpg-sign", "--allow-empty", "-m", "newer main")
	command(t, f.repo, nil, "git", "push", "--no-signed", "origin", "main")
	before := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote)
	// Act.
	out, err := f.invoke(t, "resume")
	// Assert: unpublished tags cannot cause the branch to rewind to the older source.
	if err == nil || !strings.Contains(out, "fast-forward") {
		t.Fatalf("%v %s", err, out)
	}
	if got := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote); got != before {
		t.Fatal("remote changed")
	}
}

func TestReleaseRecoversMissingRemoteMainBeforePreparation(t *testing.T) {
	t.Parallel()
	// Arrange: initial remote prerequisite fails before any candidate is prepared.
	f := newReleaseFixture(t)
	baseline := strings.Fields(f.initialRefs)[0]
	command(t, f.repo, nil, "git", "--git-dir="+f.remote, "update-ref", "-d", "refs/heads/main")
	if out, err := f.invoke(t, "patch", f.source); err == nil {
		t.Fatal(out)
	}
	if leftovers, err := filepath.Glob(
		filepath.Join(f.repo, ".git/library-releases/preflight.*"),
	); err != nil ||
		len(leftovers) != 0 {
		t.Fatalf("preparation leaked: %v %v", leftovers, err)
	}
	command(t, f.repo, nil, "git", "--git-dir="+f.remote, "update-ref", "refs/heads/main", baseline)
	// Act.
	out, err := f.invoke(t, "patch", f.source)
	// Assert: fresh preparation is possible after the prerequisite is restored.
	if err != nil {
		t.Fatalf("%v %s", err, out)
	}
	if got := command(t, f.repo, nil, "git", "--git-dir="+f.remote, "rev-parse", "main"); got != f.source {
		t.Fatal("source was not published")
	}
}

func TestReleaseUnsentRecovery(t *testing.T) {
	t.Parallel()
	// Arrange. The new minor needs a tracked notice before preparation.
	f := newReleaseFixture(t)
	record := filepath.Join(f.repo, ".git/library-releases/active")
	out, err := f.invoke(t, "break", f.source)
	if err == nil || !strings.Contains(out, "NOTICE") {
		t.Fatalf("missing notice: %v %s", err, out)
	}
	if _, statErr := os.Stat(record); !os.IsNotExist(statErr) {
		t.Fatal("unexpected active release")
	}
	// Act. Decline, archive and start again.
	out, err = f.answer(t, "n", "patch", f.source)
	if err == nil || !strings.Contains(out, "aborted") {
		t.Fatalf("confirmation: %v %s", err, out)
	}
	if got := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote); got != f.initialRefs {
		t.Fatalf("unexpected refs %s", got)
	}
	if out, err = f.invoke(t, "abandon"); err != nil {
		t.Fatalf("abandon: %v %s", err, out)
	}
	command(t, f.repo, nil, "git", "commit", "--no-gpg-sign", "--allow-empty", "-m", "corrected")
	out, err = f.invoke(t, "patch")
	// Assert.
	if err != nil || !strings.Contains(out, "Published and verified") {
		t.Fatalf("restart: %v %s", err, out)
	}
}

func TestReleaseRejectsRewrite(t *testing.T) {
	t.Parallel()
	for _, key := range []string{"insteadOf", "pushInsteadOf"} {
		t.Run(key, func(t *testing.T) {
			t.Parallel()
			// Arrange.
			f := newReleaseFixture(t)
			command(t, f.repo, nil, "git", "config", "url.ssh://example.invalid/."+key, f.remote)
			// Act.
			out, err := f.invoke(t, "patch", f.source)
			// Assert.
			if err == nil || !strings.Contains(out, "rewritten") {
				t.Fatalf("rewrite: %v %s", err, out)
			}
			if got := command(
				t,
				f.remote,
				nil,
				"git",
				"show-ref",
			); got != strings.ReplaceAll(
				f.initialRefs,
				"\t",
				" ",
			) {
				t.Fatalf("refs changed %s", got)
			}
		})
	}
}

func TestReleaseCandidateGate(t *testing.T) {
	t.Parallel()
	for _, mode := range []string{"manifest", "compile", "unfinished", "version", "receipt"} {
		t.Run(mode, func(t *testing.T) {
			t.Parallel()
			// Arrange.
			f := newReleaseFixture(t)
			active := filepath.Join(f.repo, ".git/library-releases/active")
			f.prepareGate(t, mode)
			// Act. No first push is allowed.
			out, err := f.answer(t, "n", "patch")
			if err == nil {
				t.Fatal(out)
			}
			switch mode {
			case "manifest", "compile", "unfinished":
				if strings.Contains(out, "aborted") {
					t.Fatalf("gate reached confirmation: %s", out)
				}
			case "version":
				command(t, f.remote, nil, "git", "update-ref", "refs/tags/v0.1.0", "main")
				f.initialRefs = command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote)
			case "receipt":
				write(t, filepath.Join(active, "gate"), []byte("wrong candidate"))
			}
			// Assert. A retry cannot bypass a failed or stale gate.
			if out, err = f.invoke(t, "resume"); err == nil {
				t.Fatalf("unexpected delivery: %s", out)
			}
			if got := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote); got != f.initialRefs {
				t.Fatalf("unexpected refs %s", got)
			}
		})
	}
}

func (f releaseFixture) prepareGate(t *testing.T, mode string) {
	t.Helper()
	switch mode {
	case "manifest":
		write(t, filepath.Join(f.repo, "packages/Demo/go.mod"), []byte("module example.invalid/wrong\n"))
	case "compile":
		write(t, filepath.Join(f.repo, "fixture.go"), []byte("package fixture\nvar _ = undefinedSymbol\n"))
	case "unfinished":
		write(t, filepath.Join(f.repo, "reject-candidate"), []byte("stop"))
	}
	command(t, f.repo, nil, "git", "add", ".")
	command(t, f.repo, nil, "git", "commit", "--no-gpg-sign", "--allow-empty", "-m", "gate")
}

func TestReleaseExactDeliveryAndReceipt(t *testing.T) {
	t.Parallel()
	// Arrange. Origin may inherit followTags from a developer's config.
	f := newReleaseFixture(t)
	active := filepath.Join(f.repo, ".git/library-releases/active")
	checkout := filepath.Join(active, "checkout")
	if out, err := f.answer(t, "n", "patch"); err == nil || !strings.Contains(out, "aborted") {
		t.Fatalf("preparation: %v %s", err, out)
	}
	command(t, checkout, nil, "git", "config", "push.followTags", "true")
	command(t, checkout, nil, "git", "tag", "--no-sign", "-a", "unexpected", "-m", "extra")
	// Act.
	out, err := f.invoke(t, "resume")
	// Assert. The saved receipt remains mandatory after the push.
	if err != nil {
		t.Fatalf("delivery: %v %s", err, out)
	}
	if refs := command(t, f.remote, nil, "git", "show-ref"); strings.Contains(refs, "unexpected") {
		t.Fatalf("unconfirmed tag: %s", refs)
	}
	if err = os.Remove(filepath.Join(active, "gate")); err != nil {
		t.Fatal(err)
	}
	if out, err = f.invoke(t, "resume"); err == nil || !strings.Contains(out, "gate") {
		t.Fatalf("missing receipt: %v %s", err, out)
	}
}

func TestReleaseRejectsConsistentForeignPaths(t *testing.T) {
	t.Parallel()
	// Arrange.
	f := newReleaseFixture(t)
	for _, name := range []string{"go.mod", "packages/Demo/go.mod", "packages/Demo/adapter.go"} {
		path := filepath.Join(f.repo, name)
		write(
			t,
			path,
			[]byte(strings.ReplaceAll(string(read(t, path)), "github.com/skosovsky/ragy", "example.invalid/other")),
		)
	}
	command(t, f.repo, nil, "git", "commit", "--no-gpg-sign", "-am", "foreign")
	// Act.
	out, err := f.invoke(t, "patch")
	// Assert.
	if err == nil || !strings.Contains(out, "unexpected module path") {
		t.Fatalf("foreign module: %v %s", err, out)
	}
	if got := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote); got != f.initialRefs {
		t.Fatalf("unexpected refs %s", got)
	}
}

func TestReleaseRejectsTruncatedInventory(t *testing.T) {
	t.Parallel()
	// Arrange.
	f := newReleaseFixture(t)
	if out, err := f.answer(t, "n", "patch"); err == nil || !strings.Contains(out, "aborted") {
		t.Fatalf("preparation: %v %s", err, out)
	}
	for _, name := range []string{"refs", "modules", "module-paths", "files", "gate", "status", "phase"} {
		path := filepath.Join(f.repo, ".git/library-releases/active", name)
		data := read(t, path)
		write(t, path, data[:len(data)-1])
		// Act.
		out, err := f.invoke(t, "resume")
		write(t, path, data)
		// Assert.
		if err == nil {
			t.Fatalf("truncated %s accepted: %s", name, out)
		}
		if got := command(t, f.repo, nil, "git", "ls-remote", "--refs", f.remote); got != f.initialRefs {
			t.Fatalf("unexpected refs %s", got)
		}
	}
}

func TestReleaseExcludesOptionalProbes(t *testing.T) {
	for _, flags := range []bool{false, true} {
		// Arrange. A local bare target and a trace outside the release checkout.
		f := newReleaseFixture(t)
		command(t, f.remote, nil, "git", "update-ref", "refs/tags/v0.11.1", "main")
		dir := filepath.Dir(f.repo)
		trace := filepath.Join(dir, "trace")
		mk := filepath.Join(f.repo, "Makefile")
		data := strings.Replace(
			string(read(t, mk)),
			"@test ! -f reject-check",
			"@echo $@ >> "+trace+"\n\t@test \"$@\" != test-live\n\t@test ! -f reject-check",
			1,
		)
		write(t, mk, []byte(data))
		command(t, f.repo, nil, "git", "commit", "--no-gpg-sign", "-am", "trace")
		for _, key := range []string{"RAGY_LIVE_PROVIDERS", "RAGY_LIVE_GEMINI", "RAGY_PROVIDER_SMOKE", "OPENAI_API_KEY", "JINA_API_KEY", "GEMINI_API_KEY", "COHERE_API_KEY", "JINA_DENSE_MODEL", "GEMINI_DENSE_MODEL", "LIVE_CONFIRM", "LIVE_PROBE"} {
			value := ""
			if flags {
				value = "1"
				if key == "LIVE_CONFIRM" {
					value = "approved"
				}
				if key == "LIVE_PROBE" {
					value = "jina-dense"
				}
			}
			t.Setenv(key, value)
		}
		// Act. Decline first, then reuse the identical gate on the fixture.
		out, err := f.answer(t, "n", "break")
		if err == nil || !strings.Contains(out, "aborted") || strings.Count(out, "packages/Demo\n") < 2 ||
			!strings.Contains(out, "v0.12.0") {
			t.Fatalf("preparation: %v %s", err, out)
		}
		before := string(read(t, trace))
		out, err = f.invoke(t, "resume")
		// Assert.
		const expected = "lint\ntest\ntest-integration\ntest-e2e\nvuln\ncover\nfuzz\nbench\nlint\ntest\ntest-integration\ntest-e2e\nvuln\ncover\nfuzz\nbench\n"
		if err != nil || before != expected || string(read(t, trace)) != expected {
			t.Fatalf("gate order: %v %q %s", err, before, out)
		}
	}
}
