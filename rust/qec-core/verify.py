"""Offline cross-language check. Reference changes require a new reviewed baseline."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import os
import subprocess
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = "d762918c20a9af472e6227ad05de3b2ed7e27bf0"
REFERENCE = {
    "src/qec/analysis/trapping_sets.py": "b141cfd9bb27b8542e26fb7b10057512745cdf6fe8ae218f3a60cd7191fe9dc7",
    "src/qec/decoder/stability_probe.py": "5863f705e0cb655ac38ceab23b7b842414eae6bbc70e1b56d12452ea283ceb4a",
}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def check_sources():
    # Identity check only. Never evaluate Python reference code in a receipt.
    for path, digest in REFERENCE.items():
        if sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"reference drift: {path}")


def cases():
    # The first 4096 inputs enumerate all binary 3x4 matrices in bit order.
    for mask in range(4096):
        h = np.array([(mask >> i) & 1 for i in range(12)]).reshape(3, 4)
        e = np.array([(mask >> i) & 1 for i in range(4)])
        yield h, e, h, 4, 3, 15, np.array([1, 0, 1]), [2, -1, 0, 1], 4

    for seed in range(1000):
        rng = np.random.RandomState(seed)
        m, n = rng.randint(1, 9), rng.randint(1, 13)
        h = (rng.random((m, n)) < 0.32).astype(int)
        z = rng.randint(0, 2, size=(seed % 5, n))
        e = rng.randint(0, 2, size=n)
        target = rng.randint(0, 2, size=m)
        llr = rng.randint(-16, 17, size=n).tolist()
        yield h, e, z, seed % 7, seed % 5, seed % 83, target, llr, seed % 11

    for m, n in [(0, 0), (0, 4), (3, 0)]:
        h = np.zeros((m, n), dtype=int)
        yield h, np.zeros(n, int), h, 6, 4, 15, np.zeros(m, int), [1] * n, 2

    for budget in (0, 1, 14, 15, 16):
        h = np.eye(4, dtype=int)
        yield h, np.ones(4, int), h, 6, 4, budget, np.ones(4, int), [2] * 4, 3

    for magnitude in (2, 1_000_000, 1_000_001):
        h = np.ones((1, 2), int)
        yield h, np.array([1, 0]), h, 2, 1, 3, np.array([1]), [magnitude] * 2, 1


def bits(xs):
    return "".join(map(str, xs.flat))


def encode(record):
    h, e, z, a, b, budget, target, llr, limit = record
    m, n = h.shape
    fields = (m, n, bits(h) or "-", bits(e) or "-", len(z), bits(z) or "-",
              a, b, budget, bits(target) or "-", ",".join(map(str, llr)) or "-", limit)
    return " ".join(map(str, fields))


BASELINE_SHA256 = "e63536aa97f8014feb0c677e55431176a62c1d4dfe5414a2ac8462df78c34563"


def read_inputs(root):
    paths = [root / name for name in ("Cargo.toml", "Cargo.lock", "verify.py", "reference.json")]
    for folder in ("src", "tests"):
        paths.extend(p for p in sorted((root / folder).rglob("*")) if p.is_file())
    for extra in ("build.rs", ".cargo", "benches", "examples"):
        if (root / extra).exists():
            raise ValueError(f"unsupported build input: {extra}")
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in paths}


@contextmanager
def snapshot():
    # Hash the very bytes written to the private build directory. Never
    # build in the checkout or derive evidence from post-build source reads.
    inputs = read_inputs(HERE)
    hashes = {name: sha256(data).hexdigest() for name, data in inputs.items()}
    if hashes["reference.json"] != BASELINE_SHA256:
        raise ValueError("reference corpus drift")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, data in inputs.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        yield root, hashes, json.loads(inputs["reference.json"])
        if read_inputs(root) != inputs or read_inputs(HERE) != inputs:
            raise ValueError("source changed during verification")


def build(root):
    subprocess.run(["cargo", "test", "--offline", "--locked", "--target-dir", "target"],
                   cwd=root, check=True, timeout=180, shell=False)
    subprocess.run(["cargo", "build", "--offline", "--locked", "--release",
                    "--target-dir", "target"], cwd=root, check=True, timeout=180, shell=False)


def execute(root, stream, timeout=90):
    # Fixed executable within the fresh build. All records travel on stdin.
    return subprocess.run(["./target/release/qec-core"], cwd=root, input=stream,
                          capture_output=True, timeout=timeout, shell=False)


def valid_output(root, stream):
    result = execute(root, stream)
    if result.returncode or result.stderr:
        raise ValueError(f"Rust execution failed: {result.stderr!r}")
    return result.stdout


def verify():
    check_sources()
    with snapshot() as (root, hashes, baseline):
        stream = "".join(encode(row) + "\n" for row in cases()).encode("ascii")
        if sha256(stream).hexdigest() != baseline["input_sha256"]:
            raise ValueError("reference input drift")
        build(root)
        output = valid_output(root, stream)
        if sha256(output).hexdigest() != baseline["output_sha256"]:
            raise ValueError("reference output mismatch")
        if valid_output(root, stream) != output:
            raise ValueError("Rust replay mismatch")
        # The valid prefix alone would have flushed several output buffers.
        prefix = b"1 2 11 10 1 11 2 1 3 1 2,2 1\n" * 1024
        invalid = [
            b"1 1 2 0 1 1 1 1 1 0 2 1", b"1 1 0 - 1 1 1 1 1 0 2 1",
            b"1 1 1 1 1 1 1 1 1 0 NaN 1", b"1 1 1 1 1 1 1 1 500001 0 2 1",
            b"65 0 - - 0 - 0 0 0 - - 0", b"bad", b"x" * 16385,
            prefix + b"bad", prefix + b"\xff", prefix + b"x" * 16385,
        ]
        for row in invalid:
            result = execute(root, row + b"\n", timeout=5)
            if (result.returncode, result.stdout, result.stderr) != (2, b"", b"INVALID_INPUT\n"):
                raise ValueError(f"unexpected rejection behaviour for {row[-80:]!r}")
    check_sources()
    proof = {"schema": "qrs.parity.v1", "reference": baseline, "replays": 2,
             "invalid_cases": len(invalid), "mismatches": 0, "files": hashes}
    return {**proof, "sha256": sha256(canonical(proof)).hexdigest()}


def publish(path, data):
    # A same-directory hard link publishes atomically without replacing
    # either an existing receipt or a concurrent writer's successful result.
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.link(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--receipt", type=Path)
    action.add_argument("--check", type=Path)
    args = parser.parse_args()
    data = canonical(verify()) + b"\n"
    if args.receipt:
        publish(args.receipt, data)
    if args.check and args.check.read_bytes() != data:
        raise SystemExit("receipt mismatch")
    print(data.decode(), end="")
