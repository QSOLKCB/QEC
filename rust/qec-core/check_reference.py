"""Independent differential test. This is the only step that runs Python probes."""
from collections import Counter
import runpy
import struct

import numpy as np

from verify import (ROOT, UPSTREAM, REFERENCE, canonical, cases, bits, encode,
                    sha256, build, valid_output, snapshot, check_sources)


def corpus(records):
    check_sources()
    detector = runpy.run_path(str(ROOT / "src/qec/analysis/trapping_sets.py"))["TrappingSetDetector"]
    probe = runpy.run_path(str(ROOT / "src/qec/decoder/stability_probe.py"))["BPStabilityProbe"]
    inputs, expected = [], []
    totals = Counter()
    for h, e, z, a, b, budget, target, llr, limit in records:
        m, n = h.shape
        inputs.append(encode((h, e, z, a, b, budget, target, llr, limit)))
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


def overflow_cases():
    for sign, m in [(1, 1), (-1, 1), (1, 2)]:
        h = np.zeros((m, 2), int)
        h[0] = 1
        yield h, np.zeros(2, int), h, 2, 1, 3, np.arange(m), [sign * 1e308] * 2, 2


def construction_oracle():
    import sys
    from construction_cases import stream
    from verify import ROOT, CONSTRUCTION_SOURCES

    check_sources()
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from qec.experiments.css_equivalence import _parameters, _syndrome
    finally:
        sys.path.pop(0)
    generator = runpy.run_path(str(ROOT / "src/qec/generation/deterministic_construction.py"))
    regular = generator["construct_deterministic_tanner_graph"]

    def matrix(m, n, data):
        return np.array([int(c) for c in data if c != "-"], dtype=int).reshape(int(m), int(n))

    def product(a, b):
        ma, na = a.shape
        mb, nb = b.shape
        hx = np.hstack((np.kron(a, np.eye(nb, dtype=int)), np.kron(np.eye(ma, dtype=int), b.T)))
        hz = np.hstack((np.kron(np.eye(na, dtype=int), b), np.kron(a.T, np.eye(mb, dtype=int))))
        return hx, hz

    def answer(line):
        kind, *args = line.split()
        if kind == "T":
            m, n, dv, dc = map(int, args)
            h = regular(dict(num_checks=m, num_variables=n, variable_degree=dv,
                             check_degree=dc)).astype(int)
            common = np.triu(h @ h.T, 1)
            return f"{bits(h)}|{(common * (common - 1) // 2).sum()}"
        *args, x, z = args
        if kind == "C":
            n, mx, a, mz, b = args
            hx, hz = matrix(mx, n, a), matrix(mz, n, b)
        elif kind == "P":
            hx, hz = product(matrix(*args[:3]), matrix(*args[3:]))
        elif kind == "R":
            eye = np.eye(int(args[0]), dtype=int)
            ring = eye + np.roll(eye, 1, axis=1)
            hx, hz = product(ring, ring)
        elif kind == "S":
            hx = hz = matrix(3, 7, "1010101" "0110011" "0001111")
        else:
            raise ValueError(kind)
        rows_x = tuple(map(tuple, hx.tolist()))
        rows_z = tuple(map(tuple, hz.tolist()))
        n = hx.shape[1]
        parameters = _parameters(rows_x, rows_z, n)
        sx = _syndrome(rows_x, tuple(map(int, z)))
        sz = _syndrome(rows_z, tuple(map(int, x)))
        return "|".join(map(str, (n, len(hx), bits(hx) or "-", len(hz), bits(hz) or "-",
                                  parameters["x_rank"], parameters["z_rank"],
                                  parameters["logical_qubits"],
                                  "".join(map(str, sx)) or "-", "".join(map(str, sz)) or "-")))

    inputs = stream()
    lines = inputs.decode("ascii").splitlines()
    expected = ("\n".join(answer(line) for line in lines) + "\n").encode("ascii")
    manifest = {
        "schema": "qrs.construction.v1", "upstream": "50e65429ec3d693375f2e114e07f914de5abf34a",
        "sources": CONSTRUCTION_SOURCES, "cases": len(lines),
        "by_kind": dict(Counter(row[0] for row in lines)),
        "input_sha256": sha256(inputs).hexdigest(), "output_sha256": sha256(expected).hexdigest(),
    }
    return inputs, expected, manifest


if __name__ == "__main__":
    from verify import construction_run
    requests, replies, manifest = construction_oracle()
    stream, output, baseline = corpus(cases())
    with np.errstate(over="ignore"):
        extra, answers, _ = corpus(overflow_cases())
    with snapshot() as (root, _, reference):
        if canonical(baseline) != canonical(reference):
            raise ValueError("Python reference drift")
        if canonical(manifest) + b"\n" != (root / "construction.json").read_bytes():
            raise ValueError("construction reference drift")
        build(root)
        actual = construction_run(root, requests)
        actual.check_returncode()
        check_output(actual.stdout, replies, requests)
        counts = {kind: manifest["by_kind"][kind] for kind in sorted(manifest["by_kind"])}
        print(f"QRS-002 matched {manifest['cases']} construction records {counts}")
        check_output(valid_output(root, stream), output, stream)
        check_output(valid_output(root, extra), answers, extra)
    print("Python and Rust matched all 5107 reference records and 3 overflow cases")
