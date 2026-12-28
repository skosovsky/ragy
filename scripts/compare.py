"""Exercise the same local fixtures in disposable standalone module graphs."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

os.environ.update(GOWORK="off", GOENV="off", GOFLAGS="")
for key in list(os.environ):
    if key.startswith("OPENAI_"):
        del os.environ[key]
root = Path.cwd()


def run(module, *args):
    subprocess.run(["go", *args], cwd=module, check=True)


def change(path, old, new):
    source = path.read_text()
    if old not in source:
        raise ValueError(f"missing {old} in {path}")
    path.write_text(source.replace(old, new))


def sdk(module, mode):
    print("OpenAI", mode, flush=True)
    fixture = (root / "scripts/testdata/transport.go.in").read_text()
    (module / "compatible/transport_test.go").write_text(fixture.replace("@MODE@", mode))
    if mode != "v3":
        for src in module.rglob("*.go"):
            if "openai-go/v3" in src.read_text():
                change(src, "openai-go/v3", "openai-go/v4")
        change(module / "go.mod", "openai-go/v3 v3.111.0", "openai-go/v4 v4.16.1")
        run(module, "mod", "tidy")
    if mode == "opt":
        change(module / "compatible/client.go", "option.WithHTTPClient(&transport)",
               "option.WithHTTPClient(&transport), option.WithUnsafeAllowHTTP()")
    run(module, "test", "-count=1", "-v", "-run", "^TestSDKL13", "./compatible")
    run(module, "test", "-count=1", "-run", "TestSDKL02|TestCounterIs|TestModelIs", "./...")
    # Use local HTTPS for the official authenticated API in every graph.
    for pkg in ("dense", "structured"):
        path = module / pkg / "client_test.go"
        change(path, "httptest.NewServer(", "httptest.NewTLSServer(")
        if pkg == "dense":
            change(path, "c := testClient(t, server.URL, embedding.Limits{})",
                   'c, setupErr := New(Config{SDK:newSDK("secret",server.URL,server.Client()),Space:testSpace()}); if setupErr!=nil {t.Fatal(setupErr)}')
        else:
            change(path, "cfg := config(server.URL)",
                   'cfg := config(server.URL); cfg.SDK=newSDK("private-token",server.URL,server.Client())')
            change(path, "client, err := structured.New[payload](config(server.URL))",
                   'cfg := config(server.URL); cfg.SDK=newSDK("private-token",server.URL,server.Client()); client, err := structured.New[payload](cfg)')
    run(module, "test", "-count=1", "-v", "-run", "^TestStructuredContextTransport$|^TestIntegrationSDK|^TestResponseFailuresPreserveKnownUsageWithoutRetry$", "./dense", "./structured")


def bridge(module, version):
    name = "github.com/skosovsky/contexty"
    if version != "v0.14.2":
        run(module, "mod", "edit", "-require="+name+"@"+version)
        run(module, "mod", "tidy")
    graph = subprocess.check_output(["go", "list", "-mod=readonly", "-m", "all"], cwd=module, text=True)
    expected = [name+" "+version]
    if module.name == "context-bridge":
        expected.append("github.com/skosovsky/memy v0.5.1")
    for line in expected:
        if line not in graph.splitlines():
            raise ValueError("wrong selected version: "+line)
        print(module.name, line, flush=True)
    run(module, "test", "-mod=readonly", "-count=1", "./...")


for profile in ("v3", "direct", "opt", "v0.14.2", "v0.14.4"):
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "ragy"
        shutil.copytree(root, tree, ignore=shutil.ignore_patterns(".*", "__pycache__", "vendor"))
        if profile.startswith("v0."):
            for directory in ("integration/contexty", "examples/context-bridge"):
                bridge(tree / directory, profile)
        else:
            sdk(tree / "adapters/openai", profile)
