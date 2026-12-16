# SPDX-License-Identifier: MPL-2.0
"""QRS-002 records. Pure input generation, independent of Python reference modules."""
from itertools import product


def records():
    for m in range(1, 10):
        for n in range(1, 13):
            for dv in range(m + 1):
                if n * dv % m == 0:
                    yield f"T {m} {n} {dv} {n * dv // m}"
    # All commuting 2x3 sector pairs. Rejections are exhaustive in Rust.
    for a, b, c, d in product(range(8), repeat=4):
        if all((u & v).bit_count() % 2 == 0 for u in (a, b) for v in (c, d)):
            yield f"C 3 2 {a:03b}{b:03b} 2 {c:03b}{d:03b} {a:03b} {d:03b}"
    yield "C 1 0 - 0 - 1 0"
    yield "C 3 0 - 2 011011 010 111"
    yield "C 3 2 001001 0 - 110 011"
    yield f"C 256 128 {'0' * 32768} 128 {'0' * 32768} {'1' * 256} {'0' * 256}"
    # Rectangular left factor, arbitrary right factor including singular cases.
    for a, b in product(range(64), range(16)):
        yield f"P 2 3 {a:06b} 2 2 {b:04b} {a:06b}{b:04b} {b:04b}{a:06b}"
    for side in range(2, 12):
        n = side ** 2
        yield f"R {side} {'01' * n} {'10' * n}"
    for x, z in product(range(128), repeat=2):
        yield f"S {x:07b} {z:07b}"


def stream():
    return ("\n".join(records()) + "\n").encode("ascii")


INVALID = (
    b"T 2 3 1 1", b"T 2 2 3 3", b"T 0 1 0 0", b"T 1 257 0 0",
    b"C 1 1 1 1 1 0 0", b"C 2 1 11 1 0 00 00", b"C 2 1 12 0 - 00 00",
    b"C 1 129 0 0 - 0 0", b"P 1 1 0 0 1 - 0 0", b"R 0 - -", b"R 12 - -",
    b"S 0000000 0000002", b"S 0000000 -", b"S 0000000 0000000 extra",
    b"S 0000000 0000000\nC 1 1 1 1 1 0 0", b"x" * 131073,
)
