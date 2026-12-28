# Release from main

Use Bash, Git, Python 3.10+, Make, Go, golangci-lint and govulncheck v1.11.0.
Keep the tracked tree and index clean. Save the full tested SHA on main.
Use an isolated test environment for databases and PDF. Never use production credentials.
Keep the console log outside both checkouts. After `make setup`, make the
tools available to the isolated source and candidate as well:

```sh
export PATH="$PWD/.tools/go/bin:$PWD/.tools/bin:$PATH"
export RAGY_PDF_PYTHON="$PWD/.tools/pdf/bin/python"
```

```sh
set -e
export GIT_ALLOW_PROTOCOL=https:file RELEASE_GATE=1
for key in commit.gpgSign tag.gpgSign push.gpgSign; do
  n=${GIT_CONFIG_COUNT:-0}
  export "GIT_CONFIG_KEY_$n=$key" "GIT_CONFIG_VALUE_$n=false" GIT_CONFIG_COUNT=$((n+1))
done
unset n key
source_sha=$(git -c commit.gpgSign=false -c tag.gpgSign=false -c push.gpgSign=false rev-parse --verify HEAD)
make modules
make lint
make test
make test-integration
make test-e2e
make vuln
make cover
make fuzz
make bench
test "$source_sha" = "$(git -c commit.gpgSign=false -c tag.gpgSign=false -c push.gpgSign=false rev-parse --verify HEAD)"
# Inspect the full acceptance log before continuing.
make release RELEASE_SOURCE="$source_sha"
```

Check the SHA and all test outcomes before running the last command. A skipped
required test blocks release. After setup and PDF checks, CI runs `make check`, `make vuln`,
`make test-integration` and `make test-e2e` in that order. The scanner must report
a valid, nonzero UTC database timestamp. Run coverage, fuzzing and benchmarks
as part of the full release checks above.
Use make release-patch for an independent patch. An explicit ancestor of
local main must still fast-forward remote main. Caller files and tags stay local.
Use one origin for github.com/skosovsky/ragy over HTTPS. Canonical SSH spelling
is normalized in memory. Rewrites and alternate recipients are rejected.
Local bare repositories are for fixtures only.

Break increments the highest remote v0 minor and resets patch. v2 needs a path
migration. Track docs/releases/<version>/NOTICE.md in the selected commit,
for example the [v0.12.0 notice](../releases/v0.12.0/NOTICE.md).
Missing notice, invalid module inventory, incompatible main and existing tags
stop preparation. The isolated checkout pins internal requirements, removes
development replacements and checks final archives with GOWORK off and a
private module cache. Public dependencies retain checksum verification.
Only manifests can differ. An external consumer builds against those archives.
The full sequence above through bench runs again on the isolated source and on a changed candidate before
confirmation. Check source, candidate, version, destination and every ref.
One unsigned atomic push sends source to main and lightweight candidate tags
to the root and each nested module. There is no force or partial fallback.

## Recovery

The Git common directory holds library-releases/active. Its plain text fields
identify source, candidate, kind, version, destination, modules, module paths,
allowed files, exact refs, phase and observed status. A successful gate binds
the immutable commit and inventory. Preserve the lock until the process exits.
Use make release-inspect after any interruption. Use make release-resume for
the same transaction. An absent gate requires another mandatory check.
A mismatched result, changed destination, collision, partial delivery or
unknown outcome blocks sending. Never bump again to resolve uncertainty.
A declined confirmation retains the candidate. Before any push attempt,
make release-abandon can archive an unsent preparation only if every remote
ref still matches its initial snapshot. Fix the source and start separately.
After a lost response verify all tags and main ancestry. Only make release-finish
archives a verified complete transaction in history. Older formats require
their original tooling. Never delete active to retry.

See [verification](../verification.md) for the PDF runtime.

## Optional diagnostics

Source, changed candidate, resume and CI never run provider probes. Their
status defaults to NOT_RUN. A failed diagnostic is reported separately.
Keep all local SDK contracts and graph preflight checks in the required
matrix. See [diagnostic selection and limits](../LIVE.md).

## Local workflow gate

Before publication confirm that only the intended CI workflow is disabled
(`gh workflow list --all --repo skosovsky/ragy --json id,path,state`,
ID 250861767, .github/workflows/ci.yml, previously active). Check main rules.
Stop on a required disabled status. Keep the YAML and run
[make local-ci](../verification.md#local-github-actions) at the source SHA.
Record the three check outcomes, including make compare. Complete missing
Make checks locally and retain failed job evidence. Require all mandatory
results before release. Repeat the workflow state check after publication.
Only the owner should decide when to re-enable the original workflow.
