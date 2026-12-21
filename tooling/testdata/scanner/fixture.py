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
mod = 'module example.invalid/dep\n\ngo 1.27.5\n'
(target / "v1.0.0.mod").write_text(mod)
(target / "v1.0.0.info").write_text('{"Version":"v1.0.0","Time":"2025-01-01T00:00:00Z"}')
with zipfile.ZipFile(target / "v1.0.0.zip", "w") as z:
    z.writestr("example.invalid/dep@v1.0.0/go.mod", mod)
    z.writestr("example.invalid/dep@v1.0.0/dep.go", "package dep\nfunc Marker() {}\nfunc Control() {}\n")
(root / "go.mod").write_text("module example.invalid/root\n\ngo 1.27.5\nrequire example.invalid/dep v1.0.0\n")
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

# Arrange a real local scanner index whose metadata omits modified.
index = root / "undated" / "index"
index.mkdir(parents=True)
(index / "modules.json").write_text("[]")
(index / "db.json").write_text("{}")
(root / "main.go").write_text("package main\nfunc main() {}\n")
# Act.
result = subprocess.run(["make", "vuln"], env=dict(os.environ, DATABASE=index.parent.as_uri()),
                        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
print(result.stdout)
# Assert that an unknown date blocks the gate before the scan starts.
if (not result.returncode or "DB updated: 0001-01-01" not in result.stdout
        or "unknown vulnerability database status" not in result.stdout or "govulncheck exit" in result.stdout):
    raise SystemExit("undated database did not block the scan")
