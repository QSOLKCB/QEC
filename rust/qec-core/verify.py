"""Offline cross-language check. Reference changes require a new reviewed baseline."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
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


def pinned(path):
    source = (ROOT / path).read_bytes()
    if sha256(source).hexdigest() != REFERENCE[path]:
        raise ValueError(f"reference drift: {path}")
    scope = {"__name__": "pinned_reference"}
    exec(compile(source, path, "exec", dont_inherit=True), scope)
    return scope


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


def corpus():
    detector = pinned("src/qec/analysis/trapping_sets.py")["TrappingSetDetector"]
    probe = pinned("src/qec/decoder/stability_probe.py")["BPStabilityProbe"]
    inputs, expected = [], []
    totals = Counter()
    for h, e, z, a, b, budget, target, llr, limit in cases():
        m, n = h.shape
        fields = (m, n, bits(h) or "-", bits(e) or "-", len(z), bits(z) or "-",
                  a, b, budget, bits(target) or "-", ",".join(map(str, llr)) or "-", limit)
        inputs.append(" ".join(map(str, fields)))
        ets = detector(max_a=a, max_b=b, budget=budget).detect(h)
        rows = [np.flatnonzero(row).tolist() for row in h]
        cols = [np.flatnonzero(col).tolist() for col in h.T]
        ok, iterations, osc, cutoff = probe(iterations=limit)._run_min_sum(
            h, m, n, target, np.asarray(llr, dtype=float), rows, cols,
        )
        outcome = "C" if ok else "D" if cutoff else "S"
        totals[outcome] += 1
        totals["complete" if ets["complete"] else "partial"] += 1
        bad = np.argwhere((h @ z.T) % 2)
        witness = ",".join(map(str, bad[0])) if len(bad) else "-"
        counts = ";".join(f"{i},{j},{k}" for (i, j), k in sorted(ets["counts"].items()))
        values = (bits((h @ e) % 2), witness, ets["evaluated"], int(ets["complete"]),
                  ets["min_size"], ets["total"], counts,
                  ",".join(map(str, ets["variable_participation"])),
                  outcome, iterations, struct.pack(">d", osc).hex())
        expected.append("|".join(map(str, values)))
    stream = ("\n".join(inputs) + "\n").encode("ascii")
    output = ("\n".join(expected) + "\n").encode("ascii")
    baseline = {
        "schema": "qrs.reference.v1", "upstream": UPSTREAM, "sources": REFERENCE,
        "cases": len(inputs), "outcomes": dict(totals),
        "input_sha256": sha256(stream).hexdigest(),
        "output_sha256": sha256(output).hexdigest(),
    }
    return stream, output, baseline


def check_output(actual, expected, stream):
    if actual == expected:
        return
    rows, wanted = actual.splitlines(), expected.splitlines()
    for index, (got, want) in enumerate(zip(rows, wanted)):
        if got != want:
            raise ValueError(f"case {index}: {stream.splitlines()[index]!r}\n"
                             f"expected {want!r}\nactual   {got!r}")
    raise ValueError(f"output length or framing mismatch: {len(actual)} vs {len(expected)}")


def verify():
    stream, expected, baseline = corpus()
    if canonical(baseline) + b"\n" != (HERE / "reference.json").read_bytes():
        raise ValueError("reference corpus drift")
    with tempfile.TemporaryDirectory() as tmp:
        cargo = ["cargo", "test", "--offline", "--locked", "--target-dir", tmp]
        subprocess.run(cargo, cwd=HERE, check=True, timeout=180)
        cargo[1] = "build"
        subprocess.run([*cargo, "--release"], cwd=HERE, check=True, timeout=180)
        exe = Path(tmp) / "release" / "qec-core"
        for _ in range(2):
            result = subprocess.run([exe], input=stream, capture_output=True, timeout=90)
            if result.returncode or result.stderr:
                raise ValueError(f"Rust execution failed: {result.stderr!r}")
            check_output(result.stdout, expected, stream)
        invalid = [
            b"1 1 2 0 1 1 1 1 1 0 2 1", b"1 1 0 - 1 1 1 1 1 0 2 1",
            b"1 1 1 1 1 1 1 1 1 0 NaN 1", b"1 1 1 1 1 1 1 1 500001 0 2 1",
            b"65 0 - - 0 - 0 0 0 - - 0", b"bad", b"x" * 16385,
        ]
        for row in invalid:
            result = subprocess.run([exe], input=row + b"\n", capture_output=True, timeout=5)
            if (result.returncode, result.stdout, result.stderr) != (2, b"", b"INVALID_INPUT\n"):
                raise ValueError(f"unexpected rejection behaviour for {row[:80]!r}")
    paths = [HERE / f for f in ("Cargo.toml", "Cargo.lock", "verify.py", "reference.json")]
    paths += sorted((HERE / "src").glob("*.rs")) + sorted((HERE / "tests").glob("*.rs"))
    proof = {"schema": "qrs.parity.v1", "reference": baseline, "replays": 2,
             "invalid_cases": len(invalid), "mismatches": 0,
             "files": {p.relative_to(HERE).as_posix(): sha256(p.read_bytes()).hexdigest()
                       for p in paths}}
    return {**proof, "sha256": sha256(canonical(proof)).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--receipt", type=Path)
    action.add_argument("--check", type=Path)
    args = parser.parse_args()
    data = canonical(verify()) + b"\n"
    if args.receipt:
        with args.receipt.open("xb") as handle:
            handle.write(data)
    if args.check and args.check.read_bytes() != data:
        raise SystemExit("receipt mismatch")
    print(data.decode(), end="")
