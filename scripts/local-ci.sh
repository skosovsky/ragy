#!/usr/bin/env bash
set -euo pipefail
sha=$(git -c commit.gpgSign=false -c tag.gpgSign=false -c push.gpgSign=false rev-parse --verify HEAD)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/home"
socket=$(docker context inspect --format '{{.Endpoints.docker.Host}}')
case "$socket" in unix://*) ;; *) echo "Local Docker socket required" >&2; exit 1 ;; esac
image=catthehacker/ubuntu@sha256:6a02a73c40afee2b08159858a4c57fc1977da4c6f53a2e9b807f7677f16616f1
act --version
docker version --format '{{.Client.Version}} / {{.Server.Version}}'
echo "$sha $image linux/arm64"
export GIT_ALLOW_PROTOCOL=https:file
for key in commit.gpgSign tag.gpgSign push.gpgSign; do
    n=${GIT_CONFIG_COUNT:-0}
    export "GIT_CONFIG_KEY_$n=$key" "GIT_CONFIG_VALUE_$n=false" GIT_CONFIG_COUNT=$((n+1))
done
repo_git() { git -c commit.gpgSign=false -c tag.gpgSign=false -c push.gpgSign=false "$@"; }
repo_git clone --quiet --no-hardlinks --no-checkout . "$tmp/source"
cd "$tmp/source"
repo_git checkout --quiet --detach "$sha"
repo_git remote set-url origin https://github.com/skosovsky/ragy.git
for file in .env .secrets .vars .input .actrc; do
    [[ ! -e "$file" ]] || exit 1
done
settings=("GIT_CONFIG_COUNT=$GIT_CONFIG_COUNT")
for ((i=0; i<GIT_CONFIG_COUNT; i++)); do
    key="GIT_CONFIG_KEY_$i"
    value="GIT_CONFIG_VALUE_$i"
    settings+=("$key=${!key}" "$value=${!value}")
done
# Share only disposable build caches among the three runs of this SHA.
cache=$(docker volume create)
trap 'docker volume rm "$cache" >/dev/null; rm -rf "$tmp"' EXIT
result=0
for event in pull_request main tag; do
    case "$event" in
        pull_request) trigger=pull_request
            payload='{"action":"opened","number":49,"pull_request":{"number":49,"head":{"ref":"task-0049","sha":"'"$sha"'"},"base":{"ref":"main"}}}' ;;
        main) trigger=push; payload='{"ref":"refs/heads/main","after":"'"$sha"'"}' ;;
        tag) trigger=push; payload='{"ref":"refs/tags/v0.0.0-local","after":"'"$sha"'"}' ;;
    esac
    echo "$payload" > "$tmp/event.json"
    echo "$event $payload"
    code=0
    env -i PATH="$PATH" HOME="$tmp/home" DOCKER_HOST="$socket" GIT_ALLOW_PROTOCOL=https:file \
        "${settings[@]}" \
        act "$trigger" -W .github/workflows/ci.yml -e "$tmp/event.json" \
        --container-architecture linux/arm64 -P "ubuntu-latest=$image" --pull=false \
        --secret-file /dev/null --env-file /dev/null --var-file /dev/null --input-file /dev/null \
        --container-options "-v $cache:/var/cache/ragy" --container-daemon-socket /var/run/docker.sock \
        --env GOCACHE=/var/cache/ragy/build --env GOMODCACHE=/var/cache/ragy/mod \
        --env GOLANGCI_LINT_CACHE=/var/cache/ragy/lint --no-cache-server 2>&1 | tee "$tmp/job" || code=$?
    if ! grep -Eq 'Job succeeded|Job success' "$tmp/job"; then
        echo "Missing successful check job"
        result=1
    fi
    echo "$event act exit=$code"
    if ((code)); then result=1; fi
done
exit "$result"
