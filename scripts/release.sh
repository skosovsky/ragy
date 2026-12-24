#!/bin/bash
# Isolated, exact-source releases. No caller files or refs are changed.
set -euo pipefail
export GOWORK=off GIT_ALLOW_PROTOCOL=https:file GIT_NO_REPLACE_OBJECTS=1
unset MAKEFLAGS MAKEOVERRIDES MODULES MFLAGS MAKEFILES GNUMAKEFLAGS GOFLAGS
unset LIVE_PROBE LIVE_CONFIRM RAGY_LIVE_PROVIDERS RAGY_LIVE_GEMINI RAGY_PROVIDER_SMOKE RAGY_GEMINI_IMAGE
unset OPENAI_API_KEY JINA_API_KEY GEMINI_API_KEY COHERE_API_KEY COHERE_RERANK_MODEL JINA_DENSE_MODEL GEMINI_DENSE_MODEL VOYAGE_API_KEY
umask 077
for key in commit.gpgSign tag.gpgSign push.gpgSign; do
  n=${GIT_CONFIG_COUNT:-0}
  export "GIT_CONFIG_KEY_$n=$key" "GIT_CONFIG_VALUE_$n=false" GIT_CONFIG_COUNT=$((n+1))
done
git() { command git -c commit.gpgSign=false -c tag.gpgSign=false -c push.gpgSign=false "$@"; }
fail() { echo "release: $*" >&2; exit 1; }
for key in GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_NAMESPACE GIT_CONFIG; do
  [[ -z ${!key:-} ]] || fail "unsupported repository selector: $key"
done
repo=$(git rev-parse --show-toplevel)
cd "$repo"
common=$(git rev-parse --git-common-dir)
[[ "$common" = /* ]] || common="$repo/$common"
base="$common/library-releases"
[[ ! -L "$base" ]] || fail 'state directory must not be a symlink'
mkdir -p "$base"
for legacy in "$common"/*-releases; do
  [[ "$legacy" == "$base" ]] && continue
  [[ ! -e "$legacy/active" && ! -e "$legacy/shell-active" ]] || fail "legacy active release at $legacy; inspect/finish with the previous tooling revision"
done
active="$base/active"
lock="$base/lock"
mkdir "$lock" 2>/dev/null || fail "another release is running; inspect stale lock manually: $lock"
preflight=
cleanup() {
  if [[ -n "$preflight" && "$preflight" == "$base"/preflight.* ]]; then
    rm -rf -- "$preflight"
  fi
  rmdir "$lock" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
put() {
  [[ ! -L "$active/$1" && ! -L "$active/$1.tmp" ]] || fail "record must not be a symlink: $1"
  printf '%s\n' "$2" > "$active/$1.tmp"; mv "$active/$1.tmp" "$active/$1"
}
get() {
  local file="$active/$1" value
  [[ -f "$file" && ! -L "$file" ]] || fail "invalid record $1"
  value=$(cat "$file") || fail "unreadable record $1"
  [[ -n "$value" ]] && printf '%s\n' "$value" | cmp -s - "$file" || fail "noncanonical record $1"
  printf '%s\n' "$value"
}
check_index() {
  # Status alone can hide entries marked assume-unchanged or skip-worktree.
  git -C "$1" ls-files --stage -v -z | python3 -c '
import hashlib, os, stat, sys
os.chdir(sys.argv[1])
for row in sys.stdin.buffer.read().split(b"\0"):
    if not row:
        continue
    header, path = row.split(b"\t", 1)
    flag, mode, oid, stage = header.split()
    if flag != b"H" or stage != b"0" or not stat.S_ISREG(os.lstat(path).st_mode):
        sys.exit("unsupported index entry")
    with open(path, "rb") as f:
        data = f.read()
    if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode() != oid:
        sys.exit("tracked bytes changed")
' "$1" || fail 'index verification failed'
}
clean() {
  check_index "$repo"
  local changes
  changes=$(git status --porcelain --untracked-files=no)
  [[ -z "$changes" ]] || fail 'tracked files and index must be clean'
}
main_source() {
  [[ $(git symbolic-ref --quiet HEAD) == refs/heads/main ]] || fail 'release requires local main checkout'
  git merge-base --is-ancestor "$source" refs/heads/main || fail 'source must belong to local main'
}
destination() {
  local url push
  url=$(git config --get-all remote.origin.url) || fail 'missing origin'
  push=$(git config --get-all remote.origin.pushurl || true)
  [[ -n "$url" && "$url" != *$'\n'* && ( -z "$push" || "$push" == "$url" ) ]] || fail 'exactly one origin required'
  [[ $(git remote get-url --all origin) == "$url" && $(git remote get-url --push --all origin) == "$url" ]] || fail 'origin rewritten'
  case "$url" in
    https://github.com/skosovsky/ragy.git|git@github.com:skosovsky/ragy.git|ssh://git@github.com/skosovsky/ragy.git)
      url=https://github.com/skosovsky/ragy.git;;
    /*) [[ ! -e "$url" || $(git -C "$url" rev-parse --is-bare-repository) == true ]] || fail 'expected bare fixture';;
    *) fail 'unexpected origin';;
  esac
  printf '%s' "$url"
}
check_url() {
  local dir=$1
  [[ $(destination) == "$remote" ]] || fail 'destination changed'
  [[ $(git -C "$dir" ls-remote --get-url -- "$remote") == "$remote" ]] || fail 'destination rewritten'
  local names key
  names=$(git -C "$dir" config --name-only --get-regexp '^remote\.' || [[ $? == 1 ]]) || fail 'cannot check remote names'
  while IFS= read -r key; do
    [[ "$key" != "remote.$remote."* ]] || fail 'URL shadowed by named remote'
  done <<< "$names"
  # Git separates key and value with LF and terminates records with NUL.
  { git -C "$dir" config --null --get-regexp '^url\..*\.(pushinsteadof|insteadof)$' || [[ $? == 1 ]]; } |
    python3 -c 'import os, sys
url = os.fsencode(sys.argv[1])
for row in sys.stdin.buffer.read().split(b"\0"):
    if row and url.startswith(row.partition(b"\n")[2]):
        sys.exit("URL rewrite forbidden")' "$remote" || fail 'destination rewritten'
}
remote=$(destination)
check_url "$repo"
notice() {
  [[ "$kind" != break ]] && return
  local file="docs/releases/$version/NOTICE.md"
  [[ $(git ls-tree "$source" -- "$file" | awk '{print $1}') == 100644 ]] &&
    [[ $(git cat-file -s "$source:$file") -gt 0 ]] || fail 'missing tracked NOTICE'
}
fresh() {
  local rows
  rows=$(git ls-remote --refs -- "$remote" 'refs/tags/*')
  [[ $(next_version) == "$version" ]] || fail 'remote version changed'
  while read -r ref oid; do
    if git show-ref --verify --quiet "$ref" || printf '%s\n' "$rows" | awk -v r="$ref" '$2==r {found=1} END {exit !found}'; then
      fail "tag collision: $ref"
    fi
  done < "$active/refs"
}
next_version() {
  local latest major minor patch
    latest=$(printf '%s\n' "$rows" | awk '$2 ~ /^refs\/tags\/v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$/ {print substr($2,12)}' | sort -t. -k1,1n -k2,2n -k3,3n | tail -n 1)
    IFS=. read -r major minor patch <<< "${latest:-0.0.0}"
    if [[ "$kind" == patch ]]; then patch=$((patch+1)); elif (( major == 0 )); then minor=$((minor+1)); patch=0; else fail 'v2+ requires a semantic import-version migration'; fi
  echo "v$major.$minor.$patch"
}
remote_main() {
  local rows
  rows=$(git ls-remote --refs -- "$remote" refs/heads/main) || return 1
  remote_oid=$(printf '%s\n' "$rows" | awk '$2=="refs/heads/main" {print $1}')
  [[ "$remote_oid" =~ ^[0-9a-f]{40}$ ]] || return 1
  git -C "$checkout" fetch --quiet --no-tags -- "$remote" "$remote_oid" || return 1
}
fast_forward() {
  check_url "$checkout"
  remote_main || fail 'cannot read existing remote main'
  git -C "$checkout" merge-base --is-ancestor "$remote_oid" "$source" || fail 'remote main cannot fast-forward to selected source'
  put remote-main "$remote_oid"
}
observe() {
  local rows ref oid found count=0 total=0 delivered=0
  if ! remote_main; then put remote-main unknown; put status unknown; return 1; fi
  put remote-main "$remote_oid"
  if git -C "$checkout" merge-base --is-ancestor "$source" "$remote_oid"; then delivered=1; fi
  if ! rows=$(git ls-remote --refs -- "$remote" 'refs/tags/*'); then put status unknown; return 1; fi
  while IFS=' ' read -r ref oid; do
    [[ -n "$ref" ]] || continue
    total=$((total+1))
    found=$(printf '%s\n' "$rows" | awk -v r="$ref" '$2==r {print $1}')
    if [[ -n "$found" && "$found" != "$oid" ]]; then put status collision; return 1; fi
    [[ -z "$found" ]] || count=$((count+1))
  done < "$active/refs"
  if (( count == total && delivered == 1 )); then put status complete
  elif (( count == 0 )); then put status none
  else put status partial; fi
}
load() {
  [[ -d "$active" && ! -L "$active" ]] || fail 'no active shell release'
  [[ $(get format) == 4 ]] || fail 'unsupported active record format; recover using its original tooling revision'
  [[ $(get branch) == refs/heads/main ]] || fail 'release branch record changed'
  [[ $(get remote) == "$remote" ]] || fail 'origin destination changed'
  phase=$(get phase)
  case "$phase" in preparing|prepared) ;; *) fail 'invalid release phase';; esac
  source=$(get source); version=$(get version); kind=$(get kind)
  [[ "$source" =~ ^[0-9a-f]{40}$ && "$version" =~ ^v[01]\.[0-9]+\.[0-9]+$ ]] || fail 'invalid source/version record'
  [[ "$kind" == patch || "$kind" == break ]] || fail 'invalid release kind'
  notice
  get modules >/dev/null
  get module-paths >/dev/null
  checkout="$active/checkout"
  [[ -d "$checkout/.git" && ! -L "$checkout" && ! -L "$checkout/.git" ]] || fail 'invalid candidate checkout'
}
validate() {
  local candidate parent changed path expected module ref allowed
  pristine
  for path in modules refs files module-paths; do get "$path" >/dev/null; done
  expected=$(sed -e 's|^\.$|github.com/skosovsky/ragy|' -e '/^github.com\//!s|^|github.com/skosovsky/ragy/|' "$active/modules")
  [[ $(get module-paths) == "$expected" ]] || fail 'module identity changed'
  [[ "$(cd "$checkout" && unset MAKEFLAGS MAKEOVERRIDES MODULES && make --no-print-directory -s modules)" == "$(cat "$active/modules")" ]] || fail 'module inventory record changed'
  candidate=$(get candidate)
  [[ "$candidate" =~ ^[0-9a-f]{40}$ && $(git -C "$checkout" rev-parse HEAD) == "$candidate" ]] || fail 'candidate identity changed'
  if [[ "$candidate" != "$source" ]]; then
    parent=$(git -C "$checkout" rev-list --parents -n 1 HEAD)
    [[ "$parent" == "$candidate $source" ]] || fail 'candidate ancestry changed'
  fi
  expected=$(while IFS= read -r module; do
    ref="refs/tags/$version"; [[ "$module" == . ]] || ref="refs/tags/$module/$version"
    printf '%s %s\n' "$ref" "$candidate"
  done < "$active/modules")
  [[ "$(cat "$active/refs")" == "$expected" ]] || fail 'ref inventory record changed'
  allowed=$(while IFS= read -r module; do
    if [[ "$module" == . ]]; then printf 'go.mod\ngo.sum\n'; else printf '%s/go.mod\n%s/go.sum\n' "$module" "$module"; fi
  done < "$active/modules")
  [[ "$(cat "$active/files")" == "$allowed" ]] || fail 'manifest allowlist record changed'
  changed=$(git -C "$checkout" diff --name-only "$source" "$candidate")
  while IFS= read -r path; do
    [[ -z "$path" ]] || grep -Fxq -- "$path" "$active/files" || fail "unexpected candidate file: $path"
  done <<< "$changed"
  while IFS=' ' read -r ref oid; do
    [[ "$oid" == "$candidate" ]] || fail 'ref record changed'
    [[ $(git -C "$checkout" rev-parse "$ref") == "$candidate" ]] || fail 'candidate tag changed'
  done < "$active/refs"
}
seal() {
  local module ref oid existing
  : > "$active/refs"
  while IFS= read -r module; do
    ref="refs/tags/$version"; [[ "$module" == . ]] || ref="refs/tags/$module/$version"
    oid=$(get candidate)
    existing=$(git -C "$checkout" show-ref --verify --hash "$ref" 2>/dev/null || true)
    [[ -z "$existing" || "$existing" == "$oid" ]] || fail "isolated tag collision: $ref"
    [[ -n "$existing" ]] || git -C "$checkout" update-ref "$ref" "$oid" "$(printf '%040d' 0)"
    printf '%s %s\n' "$ref" "$oid" >> "$active/refs"
  done < "$active/modules"
}
matrix() (
  local expected="$1" target
  export RELEASE_GATE=1
  cd "$checkout"
  for target in modules lint test test-integration test-e2e vuln cover fuzz bench; do
    make "$target"
    pristine
    [[ $(git rev-parse HEAD) == "$expected" ]] || fail 'verification checkout moved'
  done
)
prepare() {
  local module modpath dependency canonical file
  pristine
  [[ $(git -C "$checkout" rev-parse HEAD) == "$source" ]] || fail 'unexpected preparation checkout'
  matrix "$source"
  pristine
  : > "$active/files"
  while IFS= read -r module; do
    [[ "$module" == . || "$module" =~ ^[a-zA-Z0-9_-]+(/[a-zA-Z0-9_-]+)*$ ]] || fail "invalid module: $module"
    [[ "$module" != *..* ]] || fail 'invalid module traversal'
    modpath="$checkout/$module/go.mod"
    [[ -f "$modpath" && ! -L "$modpath" ]] || fail "invalid manifest: $module"
    canonical=$(cd "$checkout/$module" && go mod edit -print)
    while IFS= read -r dependency; do
      [[ -n "$dependency" ]] || continue
      if printf '%s\n' "$canonical" | awk -v p="$dependency" '$1=="require" && $2==p {found=1} $1=="require" && $2=="(" {block=1;next} block && $1==")" {block=0} block && $1==p {found=1} END {exit !found}'; then
        (cd "$checkout/$module" && go mod edit "-require=$dependency@$version")
      fi
      (cd "$checkout/$module" && go mod edit "-dropreplace=$dependency")
    done < "$active/module-paths"
    file=go.mod; [[ "$module" == . ]] || file="$module/go.mod"
    printf '%s\n' "$file" >> "$active/files"
    if [[ "$module" == . ]]; then printf 'go.sum\n' >> "$active/files"; else printf '%s/go.sum\n' "$module" >> "$active/files"; fi
  done < "$active/modules"
  graph prepare
  while IFS= read -r file; do
    [[ ! -L "$checkout/$file" ]] || fail "manifest must not be a symlink: $file"
    if [[ -f "$checkout/$file" ]]; then git -C "$checkout" add -- "$file"; fi
  done < "$active/files"
  if ! git -C "$checkout" diff --cached --quiet; then git -C "$checkout" commit --no-gpg-sign --quiet -m "chore: release $version"; fi
  put candidate "$(git -C "$checkout" rev-parse HEAD)"
  seal
  put phase prepared
}
pristine() {
  check_index "$checkout"
  local changes
  changes=$(git -C "$checkout" status --porcelain --untracked-files=all --ignored)
  [[ -z "$changes" ]] || fail 'candidate contains unexpected changes'
}
graph() (
  cd "$checkout"
  work=$(mktemp -d "$base/graph.XXXXXXXX")
  trap 'chmod -R u+w "$work" && rm -rf -- "$work"' EXIT
  export GOPATH="$work/go" GOMODCACHE="$work/cache" GONOPROXY=none GOSUMDB=sum.golang.org GOENV=off
  export GOPROXY="$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).as_uri())' "$work/proxy"),https://proxy.golang.org"
  export GONOSUMDB="$(head -1 "$active/module-paths")"
  python3 "$repo/scripts/graph.py" "$1" "$version" "$active"
  if [[ "$1" == verify ]]; then
    pristine
    if [[ $(get candidate) != "$source" ]]; then
      matrix "$(get candidate)"
    fi
  fi
)
identity() {
  for key in source candidate version kind remote modules module-paths refs; do get "$key"; done
}
gate() {
  if [[ ! -e "$active/gate" ]]; then
    local before
    before=$(identity)
    graph verify
    validate
    [[ "$before" == "$(identity)" ]] || fail 'gate inputs changed'
    put gate "$before"
  fi
  [[ $(get gate) == "$(identity)" ]] || fail 'gate mismatch'
}
require_resumable() {
  local status
  status=$(get status) || fail 'unreadable status, inspect before retry'
  case "$status" in
    none|complete) ;;
    *) fail 'run inspect before resuming an uncertain publication';;
  esac
}
operation=${1:-}
case "$operation" in
 inspect)
  load
  check_url "$checkout"
  if [[ -f "$active/refs" ]]; then
    validate
    observe || true
  elif remote_main; then
    put remote-main "$remote_oid"
  else
    put remote-main unknown
  fi
  for field in format branch remote-main source version kind phase candidate status; do [[ ! -f "$active/$field" ]] || printf '%s: %s\n' "$field" "$(get "$field")"; done
  exit 0;;
 abandon)
  load
  [[ ! -e "$active/attempted" && $(get status) == none ]] || fail 'possibly sent'
  now=$(git ls-remote --refs -- "$remote")
  [[ -n "$now" && "$now" == "$(get initial)" ]] || fail 'remote refs changed'
  mkdir -p "$base/history"
  archive=$(mktemp -d "$base/history/unsent.XXXXXXXX")
  mv "$active" "$archive/record"; exit 0;;
 finish)
  load; clean; validate; check_url "$checkout"; [[ $(get gate) == "$(identity)" ]] || fail 'missing gate'; observe || fail 'cannot confirm publication'
  [[ $(get status) == complete ]] || fail 'publication is not complete'
  mkdir -p "$base/history"; mv "$active" "$base/history/$version-$(get candidate)-shell"; exit 0;;
 resume)
  load; clean; main_source
  require_resumable;;
 patch|break)
  clean
  [[ -z ${2:-} || "$2" =~ ^[0-9a-f]{40}$ ]] || fail 'RELEASE_SOURCE must be a full commit SHA'
  requested=$(git rev-parse --verify "${2:-HEAD}^{commit}")
  source="$requested"; main_source
  if [[ -e "$active" ]]; then
    load
    [[ "$source" == "$requested" && "$kind" == "$operation" ]] || fail 'finish or resume the existing candidate first'
    require_resumable
  else
    rows=$(git ls-remote --refs -- "$remote")
    kind="$operation"
    version=$(next_version)
    notice
    preflight=$(mktemp -d "$base/preflight.XXXXXXXX")
    active="$preflight"
    put initial "$rows"
    put format 4; put branch refs/heads/main
    put source "$source"; put version "$version"; put kind "$kind"; put remote "$remote"; put phase preparing; put status none
    checkout="$active/checkout"
    git init --quiet "$checkout"
    git -C "$checkout" config core.hooksPath /dev/null
    [[ $(git -C "$checkout" ls-remote --get-url -- "$repo") == "$repo" ]] || fail 'local source rewritten'
    git -C "$checkout" fetch --quiet --no-tags -- "$repo" "$source"
    git -C "$checkout" checkout --quiet --detach "$source"
    for key in user.name user.email; do
      value=$(git config --get "$key" || true); [[ -z "$value" ]] || git -C "$checkout" config "$key" "$value"
    done
    (cd "$checkout" && unset MAKEFLAGS MAKEOVERRIDES MODULES && make --no-print-directory -s modules) > "$active/modules"
    get modules >/dev/null
    [[ $(head -n 1 "$active/modules") == . && $(sort "$active/modules" | uniq -d | wc -l | tr -d ' ') == 0 ]] || fail 'invalid release module inventory'
    : > "$active/module-paths"
    while IFS= read -r module; do
      [[ "$module" == . || "$module" =~ ^[a-zA-Z0-9_-]+(/[a-zA-Z0-9_-]+)*$ ]] || fail 'invalid module directory'
      [[ "$module" != *..* ]] || fail 'invalid module traversal'
      file=go.mod; [[ "$module" == . ]] || file="$module/go.mod"
      mode=$(git -C "$checkout" ls-tree "$source" -- "$file" | awk '{print $1}')
      [[ "$mode" == 100644 || "$mode" == 100755 ]] || fail "manifest must be a tracked regular file: $file"
      path=$(cd "$checkout/$module" && go list -m -f '{{.Path}}')
      [[ "$path" == github.com/skosovsky/ragy && "$module" == . || "$module" != . && "$path" == "github.com/skosovsky/ragy/$module" ]] || fail "unexpected module path: $path"
      printf '%s\n' "$path" >> "$active/module-paths"
      ref="refs/tags/$version"; [[ "$module" == . ]] || ref="refs/tags/$module/$version"
      [[ -z $(git show-ref --verify "$ref" 2>/dev/null || true) ]] || fail "local tag collision: $ref"
      [[ -z $(printf '%s\n' "$rows" | awk -v r="$ref" '$2==r') ]] || fail "remote tag collision: $ref"
    done < "$active/modules"
    tracked=$(git -C "$checkout" ls-files -- go.mod '**/go.mod' | sed -e 's|^go.mod$|.|' -e 's|/go.mod$||' | LC_ALL=C sort)
    [[ "$tracked" == "$(cat "$active/modules")" ]] || fail 'incomplete module inventory'
    pristine
    fast_forward
    [[ ! -L "$base/active" && ! -e "$base/active" ]] || fail 'active exists'
    mv "$active" "$base/active"
    preflight=
    active="$base/active"; checkout="$active/checkout"
  fi;;
 *) fail 'usage: release.sh patch|break [SOURCE] | inspect|resume|finish|abandon';;
esac
phase=$(get phase)
if [[ "$phase" == preparing ]]; then
  if [[ -f "$active/candidate" ]]; then
    [[ $(git -C "$checkout" rev-parse HEAD) == "$(get candidate)" ]] || fail 'interrupted candidate identity changed'
    [[ -z $(git -C "$checkout" status --porcelain --untracked-files=all --ignored) ]] || fail 'interrupted candidate is dirty'
    seal; validate; put phase prepared
  else prepare; fi
fi
validate
check_url "$checkout"
observe || fail "publication $(get status); inspect before retry"
if [[ $(get status) == complete ]]; then
  [[ $(get gate) == "$(identity)" ]] || fail 'missing or changed gate'
else
  fast_forward
  fresh
  gate
  printf 'Source: %s\nCandidate: %s\nVersion: %s\nDestination: %s\n' "$source" "$(get candidate)" "$version" "$remote"
  printf 'refs/heads/main %s\n' "$source"
  confirmed=$(get refs)
  printf '%s\n' "$confirmed"
  read -r -p 'Publish these exact refs? [y/N] ' answer
  [[ "$answer" == y || "$answer" == Y ]] || fail 'aborted; candidate retained'
  clean; main_source; validate; check_url "$checkout"
  [[ $(get gate) == "$(identity)" ]] || fail 'gate changed'
  fast_forward
  fresh
  refs=("$source:refs/heads/main")
  [[ "$confirmed" == "$(get refs)" ]] || fail 'confirmed refs changed'
  while IFS=' ' read -r ref oid; do refs+=("$oid:$ref"); done <<< "$confirmed"
  put attempted yes
  put status unknown
  git -C "$checkout" push --atomic --no-signed --no-follow-tags -- "$remote" "${refs[@]}" || true
  observe || fail 'publication unknown/collision; run inspect'
  [[ $(get status) == complete ]] || fail "publication $(get status); candidate retained"
fi
printf 'Published and verified remote refs for %s (%s). Run release.sh finish to archive the record.\n' "$version" "$(get candidate)"
