"""Run one explicitly approved diagnostic. Never echo provider output."""
from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path
import subprocess
import sys

# Name, model and exact Go entrypoint. Each probe has its own package.
probes = {
    "openai-dense": ("text-embedding-3-small", "TestLiveProviderSmoke"),
    "jina-dense": ("jina-embeddings-v3|jina-embeddings-v5-text-small|jina-embeddings-v5-text-nano",
                   "TestLiveProviderSmoke"),
    "jina-tensor": ("jina-colbert-v2", "TestLiveProviderSmoke"),
    "jina-rerank": ("jina-reranker-v3.5", "TestLiveJinaRerank"),
    "gemini-dense": ("gemini-embedding-001|gemini-embedding-2", "TestLiveGemini"),
    "gemini-multimodal": ("gemini-embedding-2", "TestLiveGeminiMultimodal"),
    "voyage-contextual": ("voyage-context-4", "TestLiveVoyageContextual"),
    "cohere-rerank": ("rerank-v5.0-fast|rerank-v5.0-pro", "TestLiveProviderSmoke"),
}
# Probes with several models need an explicit choice. There is no default.
choices = {"cohere-rerank": "COHERE_RERANK_MODEL", "jina-dense": "JINA_DENSE_MODEL",
           "gemini-dense": "GEMINI_DENSE_MODEL"}
selection = os.getenv("LIVE_PROBE", "")
listing = sys.argv[1:] == ["live-list"]


if listing and "LIVE_PROBE" not in os.environ:
    for name, (model, test) in probes.items():
        print(name, "adapters/" + name.replace("-", "/", 1), test, model)
    sys.exit(0)

# Avoid passing other providers' settings, MAKEFLAGS, proxy overrides or GOFLAGS.
env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR", "GOCACHE", "GOMODCACHE", "GOROOT", "GOMAXPROCS")
       if k in os.environ}
env.update(GOENV="off", GOWORK="off", GIT_ALLOW_PROTOCOL="https:file",
           GIT_TERMINAL_PROMPT="0")
count = int(os.getenv("GIT_CONFIG_COUNT", "0"))
for i in range(count):
    for field in ("KEY","VALUE"):
        variable = f"GIT_CONFIG_{field}_{i}"
        env[variable] = os.environ[variable]
env["GIT_CONFIG_COUNT"] = str(count + 3)
for i, name in enumerate(("commit.gpgSign", "tag.gpgSign", "push.gpgSign"), start=count):
    env[f"GIT_CONFIG_KEY_{i}"] = name
    env[f"GIT_CONFIG_VALUE_{i}"] = "false"
try:
    revision = subprocess.check_output(["git", "-c", "commit.gpgSign=false", "-c", "tag.gpgSign=false",
                                        "-c", "push.gpgSign=false", "rev-parse", "--verify", "HEAD"],
                                       env=env, stderr=subprocess.DEVNULL, timeout=10, text=True).strip()
except (OSError, subprocess.SubprocessError):
    revision = "unavailable"

model = "unknown"
started = datetime.now(timezone.utc).isoformat()


def report(status, reason, attempts=0, tokens="unknown", units="unknown"):
    label = selection if selection in probes else "unknown"
    print(started, "sha=" + revision, label, model, status, reason,
          f"probe_attempts={attempts} input_tokens={tokens} billed_units={units} cost=unknown")
    sys.exit({"PASS": 0, "FAIL": 1, "NOT_RUN": 2}[status])


def refuse(reason):
    report("NOT_RUN", reason)


if selection not in probes:
    refuse("invalid-selection")
provider, package = selection.split("-", 1)
directory = f"adapters/{provider}/{package}"
model, test = probes[selection]
if selection in choices:
    chosen = os.getenv(choices[selection])
    if chosen not in model.split("|"):
        model = "unknown"
        refuse("missing-profile")
    env[choices[selection]] = model = chosen
if listing:
    print(selection, directory, test, model)
    sys.exit(0)
if sys.argv[1:] != ["test-live"] or os.getenv("RELEASE_GATE") == "1":
    refuse("release-gate")
if os.getenv("LIVE_CONFIRM") != "approved":
    refuse("approval-required")
key = provider.upper() + "_API_KEY"
flag = {"gemini": "RAGY_LIVE_GEMINI", "cohere": "RAGY_PROVIDER_SMOKE"}.get(provider, "RAGY_LIVE_PROVIDERS")
if os.getenv(flag) != "1" or not os.getenv(key, "").strip():
    refuse("missing-profile")
env[key] = os.environ[key]
env[flag] = "1"
if selection == "gemini-multimodal":
    image = Path(os.getenv("RAGY_GEMINI_IMAGE", ""))
    try:
        if not image.is_absolute() or not image.is_file() or image.stat().st_size > 1024 * 1024:
            refuse("missing-profile")
        if not image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
            refuse("missing-profile")
    except (OSError, ValueError):
        refuse("missing-profile")
    env["RAGY_GEMINI_IMAGE"] = str(image)

usage = re.compile(r"live_test[.]go:[0-9]+: RAGY_USAGE tokens=([0-9]+) known=(true|false) units=([0-9]+) known=(true|false)$")
actions = []
tokens = units = "unknown"
reason = None
try:
    result = subprocess.run(["go", "test", "-json", "-race", "-tags=live", "-count=1",
                             "-timeout=90s", "-run=^" + test + "$", "."], cwd=directory,
                            env=env, capture_output=True, timeout=180, check=False)
    for line in result.stdout.splitlines():
        event = json.loads(line)
        action = event["Action"]
        if action in ("fail", "build-fail", "skip") and not reason:
            reason = {"fail": "test-failed", "build-fail": "build-failed", "skip": "skipped"}[action]
        if event.get("Test") != test or event.get("Package") != "github.com/skosovsky/ragy/" + directory:
            continue
        if action != "output":
            actions.append(action)
        elif match := usage.fullmatch(event.get("Output", "").strip()):
            amount, known, billed, observed = match.groups()
            tokens = amount if known == "true" else "unknown"
            units = billed if observed == "true" else "unknown"
    if not reason and actions != ["run", "pass"]:
        reason = "missing-or-incomplete-result"
    if not reason and result.returncode:
        reason = "process-failed"
except subprocess.TimeoutExpired:
    report("FAIL", "timeout", "unknown")
except OSError:
    report("FAIL", "launch-failed")
except (ValueError, KeyError, TypeError, AttributeError):
    report("FAIL", "invalid-report", "unknown")
report("FAIL" if reason else "PASS", reason or "completed", actions.count("run"), tokens, units)
