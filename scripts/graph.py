"""Prepare modules in dependency order, or verify immutable release bytes."""
import graphlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import zipfile

mode, version, state = sys.argv[1:]
state = Path(state)
modules = dict(zip((state / "module-paths").read_text().splitlines(),
                   map(Path, (state / "modules").read_text().splitlines()), strict=True))
root = next(iter(modules))
proxy = Path(os.environ["GOMODCACHE"]).parent / "proxy"


def go(directory, *args):
    return subprocess.check_output(["go", *args], cwd=directory, text=True)


def archive(name, directory):
    escaped = re.sub("[A-Z]", lambda m: "!" + m[0].lower(), name)
    target = proxy / escaped / "@v"
    target.mkdir(parents=True)
    (target / "list").write_text(version + "\n")
    (target / (version + ".info")).write_text(json.dumps(
        {"Version": version, "Time": "2026-01-01T00:00:00Z"}))
    (target / (version + ".mod")).write_bytes((directory / "go.mod").read_bytes())
    with zipfile.ZipFile(target / (version + ".zip"), "w", zipfile.ZIP_DEFLATED) as out:
        for base, dirs, files in os.walk(directory):
            dirs[:] = [d for d in dirs if d not in (".git", "vendor")
                       and not (Path(base, d) / "go.mod").exists()]
            for file in files:
                path = Path(base, file)
                if path.is_symlink():
                    sys.exit("unexpected symlink")
                out.write(path, f"{name}@{version}/{path.relative_to(directory)}")


graph = {}
for name, directory in modules.items():
    mod = json.loads(go(directory, "mod", "edit", "-json"))
    if mod["Module"]["Path"] != name or mod.get("Replace"):
        sys.exit(f"wrong module or replacement in {directory}")
    deps = []
    for dep in mod.get("Require") or []:
        path = dep["Path"]
        if path == root or path.startswith(root + "/"):
            if path not in modules or dep["Version"] != version:
                sys.exit(f"unexpected internal dependency {path}")
            deps.append(path)
    graph[name] = deps

for name in graphlib.TopologicalSorter(graph).static_order():
    directory = modules[name]
    if mode == "prepare":
        go(directory, "mod", "tidy")
    else:
        go(directory, "mod", "tidy", "-diff")
        go(directory, "list", "-mod=readonly", "-deps", "-test", "./...")
    archive(name, directory)

if mode == "verify":
    consumer = proxy.parent / "consumer"
    consumer.mkdir()
    go(consumer, "mod", "init", "example.invalid/consumer")
    go(consumer, "mod", "edit", *(f"-require={name}@{version}" for name in modules))
    imports = []
    for name in modules:
        go(consumer, "mod", "download", name + "@" + version)
        packages = go(consumer, "list", "-mod=mod", "-f",
                      '{{if and (ne .Name "main") (or .GoFiles .CgoFiles)}}{{.ImportPath}}{{end}}',
                      name + "/...")
        imports.extend(p for p in packages.split() if "/internal/" not in p and not p.endswith("/internal"))
    if not imports:
        sys.exit("empty consumer")
    (consumer / "consumer.go").write_text("package consumer\n" + "".join(
        f'import _ "{p}"\n' for p in sorted(set(imports))))
    go(consumer, "build", "-mod=mod", ".")
    for name in modules:
        if go(consumer, "list", "-m", "-f", "{{.Version}}", name).strip() != version:
            sys.exit(f"wrong resolved version for {name}")
