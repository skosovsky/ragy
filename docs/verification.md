# Repository verification

Make uses Go, golangci-lint and Python 3.10+ for discovery and reporting. Modules are discovered
from go.mod files, excluding hidden directories and vendor. All commands use
GOWORK=off. Set RELEASE_GATE=1 to reject skipped checks during acceptance. The two
TestActualPhysicalCrashChild entries in dense/persistent and tensor/persistent
are subprocess helpers. Their ordinary invocation reports a skip. Require the
corresponding TestActualPersistentPhysicalPhaseCrashRecovery parent to pass
and record the two skips separately. They never count as passed tests.

| Command | Scope |
|---|---|
| `make modules` | List all discovered development modules. |
| `make test` | Fresh ordinary race tests across all modules. |
| `make test-integration` | Files with integration build tag; execute TestIntegration… functions only. |
| `make test-e2e` | Files with e2e build tag; execute TestE2E… functions only. |
| `make test-live` | Optional [single-provider probe](LIVE.md) with explicit selection and permission. |
| `make vuln` | Verify govulncheck v1.8.0 and database timestamp, then scan each module. |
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
(`go install golang.org/x/vuln/cmd/govulncheck@v1.8.0`). The unit suite uses it
with a local synthetic database, a marker call and a clean control.
CI runs lint, fresh unit tests, integration and e2e sequentially. Release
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
interpreter with pdfplumber/pypdf. Missing configuration fails selected profiles.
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
