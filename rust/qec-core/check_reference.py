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


if __name__ == "__main__":
    stream, output, baseline = corpus(cases())
    with np.errstate(over="ignore"):
        extra, answers, _ = corpus(overflow_cases())
    with snapshot() as (root, _, reference):
        if canonical(baseline) != canonical(reference):
            raise ValueError("Python reference drift")
        build(root)
        check_output(valid_output(root, stream), output, stream)
        check_output(valid_output(root, extra), answers, extra)
    print("Python and Rust matched all 5107 reference records and 3 overflow cases")
