"""Run one Make profile in one module, keeping go test events and discovery separate."""
from collections import Counter
from datetime import datetime
from functools import cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

# Nested Make fixtures discover their own modules.
for key in ("MAKEFLAGS", "MAKEOVERRIDES", "MFLAGS", "MODULES", "GNUMAKEFLAGS"):
    os.environ.pop(key, None)

# Do not let inherited tags select optional provider files.
os.environ["GOFLAGS"] = "-tags="
profile = sys.argv[1]
if profile not in {"test", "test-integration", "test-e2e", "cover", "bench", "fuzz", "vuln"}:
    sys.exit("unknown required profile")
tag = profile.removeprefix("test-") if profile.startswith("test-") else ""
prefix = {"integration": "TestIntegration", "e2e": "TestE2E"}
strict = os.getenv("RELEASE_GATE") == "1"


def capture(*args):
    result = subprocess.run(args, stdout=subprocess.PIPE, text=True)
    print("discovery", *args, "exit", result.returncode, flush=True)
    if result.returncode:
        print(result.stdout)
        sys.exit(result.returncode)
    return result.stdout


def flags(group):
    if group in ("bench", "cover"):
        return []
    if group == "fuzz":
        return ["-tags=fuzz"]
    return ["-race"] + (["-tags=" + group] if group else [])


@cache
def discover(group):
    tags = flags(group)
    result = Counter()
    pending = []
    for line in capture("go", "test", *tags, "-list=.", "./...").splitlines():
        if re.match(r"^(Test|Fuzz|Example|Benchmark)\w*$", line):
            pending.append(line)
        elif re.match(r"^ok\s+", line):
            package = line.split()[1]
            result.update((package, name) for name in pending)
            pending.clear()
    if pending:
        sys.exit("incomplete discovery")
    expected = Counter((pkg, name) for pkg, name, _ in declarations(group))
    if result != expected:
        sys.exit(f"discovery mismatch: missing {expected-result}, unexpected {result-expected}")
    return result


@cache
def declarations(group):
    packages = capture("go", "list", *flags(group),
                       "-json=ImportPath,Dir,TestGoFiles,XTestGoFiles", "./...")
    helper = Path(__file__).with_name("declarations.go")
    rows = subprocess.check_output(["go", "run", str(helper)], input=packages, text=True)
    return frozenset(map(tuple, map(json.loads, rows.splitlines())))


def selects(group, name):
    if group in prefix:
        return name.startswith(prefix[group])
    if group == "bench":
        return name.startswith("Benchmark")
    if group == "fuzz":
        return name.startswith("Fuzz")
    return not name.startswith("Benchmark")


def inventory(group):
    names = discover(group)
    selected = Counter({key: n for key, n in names.items() if selects(group, key[1])})
    omitted = names - selected
    for key in sorted(omitted.elements()):
        print("unselected", *key)
    if omitted:
        missing = {row for row in declarations(group) if row[:2] in omitted}
        for other in ("", "bench", *prefix, "fuzz", "cover"):
            if other == group or not any(selects(other, n) for _, n, _ in missing):
                continue
            available = {key for key in discover(other) if selects(other, key[1])}
            missing.difference_update(row for row in declarations(other) if row[:2] in available)
        if missing:
            sys.exit("tagged test outside profile filter: " + str(sorted(missing)))
    return selected, omitted


def tests(directory):
    tags = ["-tags=" + tag] if tag else []
    selected, omitted = inventory("" if profile == "test" else tag or profile)
    args = ["go", "test", "-json", "-race", "-count=1", *tags]
    if tag:
        args += ["-timeout=30m", "-run=^" + prefix[tag]]
    if profile == "bench":
        args = ["go", "test", "-json", "-run=^$", "-bench=.", "-benchmem"]
    if profile == "cover":
        report = directory + "/coverage.out"
        args = ["go", "test", "-json", "-count=1", "-coverprofile=" + report]
    run([*args, "./..."], selected, omitted)
    if profile == "cover":
        sys.exit(subprocess.call(["go", "tool", "cover", "-func=" + report]))


def run(args, selected, omitted):
    print("profile", profile, *args, flush=True)
    done = Counter()
    skipped = Counter()
    failed = Counter()
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            event = json.loads(line)
            name = event.get("Test")
            if event["Action"] in ("fail", "build-fail"):
                failed[event.get("Package", event.get("ImportPath", "")), name or ""] += 1
            if profile == "bench" and name and event["Action"] == "run":
                done[event["Package"], name] += 1
            if name and event["Action"] in ("skip", "pass", "fail"):
                key = event["Package"], name
                if profile != "bench":
                    done[key] += 1
                if event["Action"] == "skip":
                    skipped[key] += 1
    print("exit", proc.returncode, "selected", selected.total(), "completed", (selected & done).total(),
          "skipped (including subtests)", skipped.total(), "unselected", omitted.total())
    if proc.returncode:
        sys.exit(proc.returncode)
    if failed:
        sys.exit("failed test events: " + str(sorted(failed.elements())))
    if selected - done:
        sys.exit("missing test results: " + str(sorted(selected - done)))
    # These two entries only run as child processes of the physical recovery test.
    for kind in ("dense", "tensor"):
        pkg = f"github.com/skosovsky/ragy/{kind}/persistent"
        parent = pkg, "TestActualPersistentPhysicalPhaseCrashRecovery"
        if parent in done and parent not in skipped:
            skipped.subtract([(pkg, "TestActualPhysicalCrashChild")])
    if strict and +skipped:
        sys.exit("skipped release tests: " + str(sorted(skipped.elements())))


def fuzz():
    selected, omitted = inventory("fuzz")
    if any(n != 1 for n in selected.values()):
        sys.exit("ambiguous fuzz target")
    for package, name in sorted(selected):
        run(["go", "test", "-json", "-tags=fuzz", "-run=^$", "-fuzz=^" + name + "$",
             "-fuzztime=30s", "-timeout=90s", package], Counter([(package, name)]),
            omitted + selected - Counter([(package, name)]))
    print("fuzz campaigns", selected.total(), "unselected", omitted.total(), "exit 0")


def vuln():
    version = capture("govulncheck", "-version")
    print(version, flush=True)
    if not re.search(r"^Scanner: govulncheck@v1\.11\.0$", version, re.M):
        sys.exit("expected govulncheck v1.11.0")
    dates = re.findall(r"^DB updated:(.*)$", version, re.M)
    stamp = re.fullmatch(r" (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:\.\d{1,9})? \+0000 UTC",
                         dates[0]) if len(dates) == 1 else None
    if not stamp:
        sys.exit("unknown vulnerability database status")
    try:
        updated = datetime.fromisoformat(stamp[1])
    except ValueError:
        sys.exit("unknown vulnerability database status")
    if updated == datetime.min:
        sys.exit("unknown vulnerability database status")
    code = subprocess.call(["govulncheck", "./..."])
    print("govulncheck exit", code)
    sys.exit(code)


if profile == "vuln":
    vuln()
elif profile == "fuzz":
    fuzz()
else:
    with tempfile.TemporaryDirectory() as directory:
        tests(directory)
