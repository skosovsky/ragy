"""Run the actual engine on ASCII85 streams inside a process with CPU and memory limits."""
import base64
import json
from pathlib import Path
import resource
import subprocess
import sys
import zlib

from pypdf import Configuration

ENGINE = Path(__file__).resolve().parents[1] / "engine.py"
CPU_SECONDS = 5
MEMORY_BYTES = 1 << 30
# Each "z" expands to four zero bytes, so this is one byte over the dependency limit.
SHORTHAND = Configuration().ascii85_maximum_output_length // 4 + 1
TEXT = b"BT /F 12 Tf 20 100 Td (Alpha) Tj ET"
PAGES = b"<</Type/Pages/Count 1/Kids[3 0 R]>>"


def stream(entries, data):
    return b"<<%s/Length %d>>stream\n%s\nendstream" % (entries, len(data), data)


def ascii85(data):
    return base64.a85encode(data) + b"~>"


def build(content, members=None):
    """Return a one-page PDF; members, if set, is an object stream holding the page tree."""
    objects = {
        1: b"<</Type/Catalog/Pages 2 0 R>>",
        2: PAGES,
        3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Contents 4 0 R/Resources<</Font<</F 5 0 R>>>>>>",
        4: content,
        5: b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    }
    if members is not None:
        del objects[2]
        objects[6] = members
    body, offsets = bytearray(b"%PDF-1.5\n"), {}
    for number, value in objects.items():
        offsets[number] = len(body)
        body += b"%d 0 obj\n%s\nendobj\n" % (number, value)
    start = len(body)
    offsets[7] = start
    rows = b""
    for number in range(8):
        if number in offsets:
            rows += b"\1" + offsets[number].to_bytes(4, "big") + b"\0"
        elif number == 2:
            rows += b"\2" + (6).to_bytes(4, "big") + b"\0"
        else:
            rows += bytes(6)
    entries = b"/Type/XRef/W[1 4 1]/Size 8/Root 1 0 R"
    body += b"7 0 obj\n%s\nendobj\nstartxref\n%d\n%%%%EOF" % (stream(entries, rows), start)
    return bytes(body)


def limit():
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    if sys.platform == "linux":  # macOS does not enforce an address space limit.
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))


def run(data):
    return subprocess.run([sys.executable, "-B", str(ENGINE), "10", "100", "100", "10"], input=data,
                          capture_output=True, preexec_fn=limit, timeout=60)


plain = stream(b"/Filter/ASCII85Decode", ascii85(TEXT))
bomb = zlib.compress(b"z" * SHORTHAND + b"~>", 9)
chain = b"/Filter[/FlateDecode/ASCII85Decode]"
tree = b"/Type/ObjStm/N 1/First 4"

for name, data in [
    ("content", build(plain)),
    ("object stream", build(plain, stream(tree + b"/Filter/ASCII85Decode", ascii85(b"2 0 " + PAGES)))),
]:
    # Act.
    result = run(data)
    # Assert.
    output = json.loads(result.stdout)
    assert result.returncode == 0 and output["error"] == "", (name, output["error"])
    assert output["page_count"] == 1 and output["pages"][0]["text"] == "Alpha", name

damaged = b"\x7f" * 5 + b"~>"
for name, data, expected in [
    ("expansion over the dependency limit", build(plain, stream(tree + chain, bomb)), "limit_exceeded"),
    ("object stream digits", build(plain, stream(tree + b"/Filter/ASCII85Decode", damaged)), "invalid_pdf"),
    ("page content digits", build(stream(b"/Filter/ASCII85Decode", damaged)), "invalid_pdf"),
]:
    # Act.
    result = run(data)
    # Assert.
    assert result.returncode == 0, name
    assert json.loads(result.stdout) == dict(page_count=0, diagnostics=[], pages=[], error=expected), (
        name, result.stdout[:200])

# Page content is expanded by pdfminer, which has no such limit. Only the process
# limits stop it: no document may leave the engine.
data = build(stream(chain, bomb))
result = run(data)
assert len(data) < 1 << 20
if result.returncode == 0:
    assert json.loads(result.stdout)["pages"] == [] and json.loads(result.stdout)["error"] != ""
else:
    assert result.returncode < 0 and result.stdout == b""
print("ASCII85: 2 valid, 3 rejected, 1 stopped by process limits PASS")
