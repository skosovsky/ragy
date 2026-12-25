#!/usr/bin/env bash
# Bootstrap a Debian/Ubuntu container or a host with the system prerequisites.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname) == Linux && $EUID == 0 ]] && command -v apt-get >/dev/null; then
    export DEBIAN_FRONTEND=noninteractive
    packages=(ca-certificates curl git make build-essential python3 python3-venv)
    if ! dpkg-query -W -f='${Status}\n' "${packages[@]}" 2>/dev/null | grep -c '^install ok installed$' | grep -qx "${#packages[@]}"; then
        apt-get update
        apt-get install -y --no-install-recommends "${packages[@]}"
    fi
fi
for cmd in curl git make cc python3; do
    command -v "$cmd" >/dev/null || { echo "Missing prerequisite: $cmd" >&2; exit 1; }
done
export GOWORK=off GOTOOLCHAIN=local GIT_TERMINAL_PROMPT=0
tools="$PWD/.tools"
export GOBIN="$tools/bin"
mkdir -p "$GOBIN"
version=$(awk '$1=="go" {print $2}' go.mod)
export PATH="$tools/go/bin:$GOBIN:$PATH"
if [[ $(go env GOVERSION 2>/dev/null || true) != go"$version" ]]; then
    case "$(uname -s)-$(uname -m)-$version" in
        Linux-x86_64-1.27.5) arch=amd64; sha=174b28eaedab04ef98bf14ee72d24122d14f66fcde618c76028b61d9f88fff91 ;;
        Linux-aarch64-1.27.5) arch=arm64; sha=6646f0fca41f88090aef3ebbfc2b93a80b33c329f16f8a140302809eea0ebbdb ;;
        *) echo "Install Go $version and run setup again" >&2; exit 1 ;;
    esac
    archive="$tools/go$version.linux-$arch.tar.gz"
    curl -fsSL --retry 3 "https://go.dev/dl/${archive##*/}" -o "$archive"
    echo "$sha  $archive" | sha256sum -c -
    tar -C "$tools" -xzf "$archive"
    unset GOROOT
    hash -r
fi
[[ $(go env GOVERSION) == go"$version" ]]
go version
go install github.com/golangci/golangci-lint/v2/cmd/golangci-lint@v2.16.0
go install golang.org/x/vuln/cmd/govulncheck@v1.11.0
make -s --no-print-directory modules | while IFS= read -r module; do
    echo "[download] $module"
    (cd "$module" && go mod download && go list -mod=readonly -m all >/dev/null)
done
# TestGraphRejectsDowngrade uses this older module in a disposable consumer.
cp tooling/testdata/downgrade.mod "$tools/downgrade.mod"
go mod download -modfile="$tools/downgrade.mod" golang.org/x/net
go list -modfile="$tools/downgrade.mod" -mod=readonly -m all >/dev/null
python3 -m venv "$tools/pdf"
"$tools/pdf/bin/python" -m pip install --disable-pip-version-check -r adapters/pdf/requirements.txt
"$tools/pdf/bin/python" -m pip check
