"""Prepare deterministic tar or time liblzma without process startup."""
from io import BytesIO
import json
import lzma
from pathlib import Path
import sys
import tarfile
import time


def folder():
    root = Path(__file__).parent / "folder"
    out = BytesIO()
    originals = {}
    with tarfile.open(fileobj=out, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            name = path.relative_to(root).as_posix()
            data = path.read_bytes()
            originals[name] = data
            entry = tarfile.TarInfo(name)
            entry.mode = 0o644
            entry.size = len(data)
            tar.addfile(entry, BytesIO(data))
        end = tar.offset
    # Include the two terminating zero blocks without tape record padding.
    data = out.getvalue()[:end + 1024]
    with tarfile.open(fileobj=BytesIO(data)) as tar:
        assert {m.name: tar.extractfile(m).read() for m in tar} == originals
    return data


def measure(data, repeats):
    enc, dec = [], []
    for _ in range(repeats + 1):
        start = time.perf_counter_ns()
        encoded = lzma.compress(data, format=lzma.FORMAT_XZ, preset=9)
        split = time.perf_counter_ns()
        decoded = lzma.decompress(encoded, format=lzma.FORMAT_XZ)
        end = time.perf_counter_ns()
        if decoded != data:
            raise RuntimeError("xz round trip failed")
        enc.append((split-start)/1e6)
        dec.append((end-split)/1e6)
    return dict(bytes=len(encoded), encodeMs=enc[1:], decodeMs=dec[1:],
                runtime=sys.version.split()[0])


if __name__ == "__main__":
    if sys.argv[1] == "tar":
        sys.stdout.buffer.write(folder())
    elif sys.argv[1] == "xz":
        print(json.dumps(measure(sys.stdin.buffer.read(), int(sys.argv[2]))))
