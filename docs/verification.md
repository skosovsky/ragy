# Repository verification

Make uses Go, golangci-lint and Python 3.10+ for discovery and reporting. Modules are discovered
from go.mod files, excluding hidden directories and vendor. Make checks each module with GOWORK=off, including tooling and examples/context-bridge.
Use Go 1.27.5, golangci-lint v2.16.0 and govulncheck v1.11.0 to reproduce CI.
In each module run `go build ./...`, `go vet ./...` and the Make profiles below.
For the additional workspace check, set GOWORK to the absolute path of go.work.
Run build, vet, race tests, tagged integration and e2e tests, lint and govulncheck
from each directory listed by `go work edit -json` using that same workspace.
Record the selected versions and database date. A reachable finding or scanner
failure blocks acceptance. List import-only warnings separately. Set RELEASE_GATE=1 to reject skipped checks during acceptance. The two
TestActualPhysicalCrashChild entries in dense/persistent and tensor/persistent
are subprocess helpers. Their ordinary invocation reports a skip. Require the
corresponding TestActualPersistentPhysicalPhaseCrashRecovery parent to pass
and record the two skips separately. They never count as passed tests.

| Command | Scope |
|---|---|
| `make setup` | Install pinned tools and the PDF environment in .tools and download Go dependencies. On a fresh Debian container start with `bash scripts/setup.sh`. |
| `make build`, `make vet` | Compile or vet every module independently. |
| `make fmt` | Apply the repository formatters. Review the diff before committing. |
| `make check` | Run build, vet, lint (including formatting) and race tests. Requires a populated cache. |
| `make run` | Run the local BM25 example without credentials. |
| `make modules` | List all discovered development modules. |
| `make test` | Fresh ordinary race tests across all modules. |
| `make test-integration` | Files with integration build tag; execute TestIntegration… functions only. |
| `make test-e2e` | Files with e2e build tag; execute TestE2E… functions only. |
| `make test-live` | Optional [single-provider probe](LIVE.md) with explicit selection and permission. |
| `make vuln` | Verify govulncheck v1.11.0 and database timestamp, then scan each module. |
| `make lint` | Formatting diff and lint without rewriting files. |
| `make fix` | Go fix, formatting and lint fixes; modifies files. |
| `make fuzz` | Every discovered fuzz function separately, 30 seconds per function. |
| `make bench` / `make cover` | Benchmarks / per-module coverage. |

Build tags alone do not exclude ordinary test files. Profile targets combine the tag
with a matching test-name prefix so a module without such tests executes none.
Use the same convention for new tests; each profile runs directly through Go too:

```sh
GOWORK=off go test -race -tags=integration -run '^TestIntegration' ./...
GOWORK=off go test -race -tags=e2e -run '^TestE2E' ./...
```

Recipes use tools from PATH and explicitly propagate command failures.
Install the pinned scanner with the same Go toolchain used for the build
(`go install golang.org/x/vuln/cmd/govulncheck@v1.11.0`). The unit suite uses it
with a local synthetic database, a marker call and a clean control.
CI runs setup, PDF checks, check, vuln, integration and e2e sequentially. Release
acceptance also requires the [full matrix](release/runbook.md). Keep stdout
and stderr outside the checkout. The test profiles report unselected names,
Go JSON events including skip messages, and per-module exit status. Coverage
profiles are temporary. A group with no matching tests provides no evidence
of execution. The three graph comparison TestLocalCapture preflight tests run in the ordinary suite.
Optional provider calls are excluded from all required checks.

## Project content

`examples/` contains runnable usage/consumer examples. `tooling/` is a separate
Go test module for Make/release contracts, historical schema/receipt guarantees and
consumer composition; its dependencies do not enter the core module. All discovered
modules are tested and published, including examples and tooling.
There is no separate publication inventory or directory exclusion.

Example packages compile as part of ordinary tests. Integration and e2e dispatch
is common to every module and needs no project hooks.
The complete linter configuration remains a regular .golangci.yml, with local
import grouping and fixture exceptions marked in place.

PostgreSQL tests use the integration tag. Each test starts a uniquely named container
from a pinned image, waits for TCP readiness and cleans it up with t.Cleanup. Missing
Docker or a failed prerequisite fails the selected profile, never skips it.

PDF parser checks use integration; projection, durable publication and retrieval
pipelines use e2e. The retained backend requires RAGY_PDF_PYTHON pointing to an
interpreter with the packages from [requirements.txt](../adapters/pdf/requirements.txt).
Missing configuration fails selected profiles. Three Python checks from
`adapters/pdf/testdata` run before Make in CI: the fixture, error classes and ASCII85
streams in a process with limits.
Ordinary PDF tests need no Python. The evaluated pure-Go replacements did not meet
the required geometry/layout and cancellation contracts.

Performance measurements, fuzz campaigns and paid provider calls remain separate.
Historical reports retain the commands used when their results were recorded.

Discovery checks the complete multiset of runnable declarations in active
Go test files against `go test -list` for each build context, before filtering.
A TestMain that exits before listing its tests fails verification even when Go
returns zero. Methods, helpers and examples without output are excluded.

Any failed test, subtest, benchmark or package reported by the JSON stream
fails the profile, including when TestMain returns a successful exit code.

## Release consumer profiles

Inventory and candidate tests require Git and a checkout with its index.
A source directory without that index is an environment error.
Run `make test-integration MODULES=tooling` from the checkout. The candidate
test packages tracked files, rewrites internal requirements to a single fixture
version and builds a consumer outside the repository namespace. The source,
fixture version and proxy are private to the test and cannot be overridden by the environment. A local file
proxy supplies ragy modules. Missing internal archives cannot fall through to
the public proxy. Third-party dependencies still need network access.
The compile-only package inventory is separate from the consumer build,
local BM25 demo, context-bridge race suite and context-bridge demo.

`make test-e2e MODULES=tooling` checks the checkout with released peers and
independently fetches the v0.11.1 source tag for the published inventory and
BM25 example. The published context demo comes from the matching module archive.
After all release tags are available, set `RAGY_PUBLISHED_VERSION` to the exact
version to repeat the published check. Both artifact profiles require a
single ragy version after minimum version selection. Run `make test MODULES=tooling`
to enforce the standalone x/net v0.64.0 and grpc v1.83.1 floors on selected graphs.

## Local GitHub Actions

Run `make local-ci` on a trusted commit after starting local Docker with a
Unix socket. The integration suite creates disposable databases, so the
runner has access to the Docker daemon. Tested configuration is act 0.2.97,
Docker Engine 29.9.2, linux/arm64 and catthehacker/ubuntu:act-latest pinned
by digest in [local-ci.sh](../scripts/local-ci.sh). Pull that digest first
if missing. Use a fresh shell without credentials. The script clones HEAD
without local changes, isolates HOME, ignores personal input files and runs
only [ci.yml](../.github/workflows/ci.yml). It prints the SHA, fixtures and
exit codes. There is one job, check, without a matrix or dependencies. The
fixtures cover pull_request to main, push to main and push to v*. No tag is
created. A skipped job is a failure. Keep logs outside the checkout.
GitHub workflow 250861767 is disabled manually. Leave it disabled after releases.

`make compare` repeats the OpenAI comparison and the bridge tests on
disposable copies with GOWORK off. It needs access to public modules.
The development replacements point inside each copy. The selected contexty
versions are 0.14.2 and 0.14.4 with memy 0.5.1 in the example. See
[SDK-L13](provider-sdk/limitations.md) and [0049](tasks/0049-cloud-readiness.md).
Use the artifact profiles above for candidate and published modules.

The workflow name includes ragy because act derives container and volume
names from the workflow and job names. Run one ragy session per Docker daemon.
The three events share an anonymous Docker volume for Go and lint caches
only. The script removes its volume on exit.
