"""Offline Make contract using a harmless marker and a synthetic OSV entry."""
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

root = Path.cwd()
base = Path(__file__).resolve().parent
proxy = root / "proxy"
target = proxy / "example.invalid/dep/@v"
target.mkdir(parents=True)
mod = 'module example.invalid/dep\n\ngo 1.25.0\n'
(target / "v1.0.0.mod").write_text(mod)
(target / "v1.0.0.info").write_text('{"Version":"v1.0.0","Time":"2025-01-01T00:00:00Z"}')
with zipfile.ZipFile(target / "v1.0.0.zip", "w") as z:
    z.writestr("example.invalid/dep@v1.0.0/go.mod", mod)
    z.writestr("example.invalid/dep@v1.0.0/dep.go", "package dep\nfunc Marker() {}\nfunc Control() {}\n")
(root / "go.mod").write_text("module example.invalid/root\n\ngo 1.25.0\nrequire example.invalid/dep v1.0.0\n")
scanner = root / "govulncheck"
scanner.write_text('#!/bin/sh\nexec "$SCANNER" -db "$DATABASE" "$@"\n')
scanner.chmod(0o700)
os.environ.update(SCANNER=shutil.which("govulncheck"), DATABASE=base.as_uri(),
                  GOPROXY=proxy.as_uri(), GONOPROXY="none", GONOSUMDB="example.invalid/dep",
                  GOFLAGS="-modcacherw", GOMODCACHE=str(root / ".cache"), PATH=str(root) + os.pathsep + os.environ["PATH"])
subprocess.run(["go", "mod", "download", "example.invalid/dep"], check=True)
for symbol, expected in [("Control", 0), ("Marker", 3)]:
    (root / "main.go").write_text('package main\nimport "example.invalid/dep"\nfunc main(){dep.' + symbol + '()}\n')
    result = subprocess.run(["make", "vuln"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout)
    if (bool(result.returncode) != bool(expected) or f"govulncheck exit {expected}" not in result.stdout
            or (expected and "GO-2026-9999" not in result.stdout)):
        raise SystemExit("unexpected scanner result")
