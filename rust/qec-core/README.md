# QEC Across Languages — The Rust Reformation

This experimental crate implements a first independent slice of the Python
research framework. The crate needs Rust 1.74 or newer, has no third-party
dependencies and does not link to Python. The existing Rust TUI and the
production decoder are unchanged.

## Run from the repository root

```sh
cargo test --manifest-path rust/qec-core/Cargo.toml --offline --locked
uv run --offline --no-project --with numpy==2.3.5 python rust/qec-core/verify.py --receipt parity.json
uv run --offline --no-project --with numpy==2.3.5 python rust/qec-core/verify.py --check parity.json
```

The uv commands require a locally cached Python and NumPy wheel. With NumPy
already installed, use `python rust/qec-core/verify.py` directly. The verifier
builds in a temporary directory. A receipt path must be new. Checking regenerates
the evidence and compares every byte, including the final newline. A changed
reference fails closed. Investigate the change before introducing a new
version of the reference. Never regenerate evidence simply to silence drift.

## What is measured

- **QRS-000** pins fusion-qec commit
  `d762918c20a9af472e6227ad05de3b2ed7e27bf0` and SHA-256 digests of its
  trapping-set and probe modules. Both reference functions run locally on
  their pinned source bytes. NumPy supplies independent GF(2) products.
- **QRS-001** constructs stable Tanner adjacency from strict binary dense
  inputs or strictly ordered, unique sparse edges. The same edge ID is used
  at either endpoint. Native tests compare all 65,536 three-by-four syndrome
  cases against masked population counts.
- **Further kernels** return the first CSS commutation violation, enumerate
  elementary trapping sets in size and lexicographic order, and run one
  min-sum diagnostic trial on supplied syndrome and channel values. Degree-one
  checks send zero. Convergence precedes the strict magnitude cutoff. A
  truncated enumeration is explicitly incomplete. Its participation counts
  must not drive selection.

The 5,107-case corpus includes all 4,096 binary 3×4 matrices, 1,000 seeded
rectangular fixtures, three empty shapes, five budget boundaries and three
cutoff cases. The runner compares two fresh Rust processes against Python
byte for byte. It compares the oscillation ratio by its binary64 bits.
It also checks seven malformed requests. The receipt binds the files, cases
and outputs using sorted compact UTF-8 JSON, excluding its own digest field.
Hashes give reproducible identity, not authentication. Timings and host names
are deliberately outside this deterministic record.

## One batch record

```sh
printf '%s\n' '1 2 11 10 1 11 2 1 3 1 2,2 1' | cargo run -q --offline --locked --manifest-path rust/qec-core/Cargo.toml
```

Input fields are whitespace-separated in this order.

```text
rows columns H error Z_rows Z max_a max_b budget target_syndrome channel_llrs iteration_limit
```

Matrices are row-major bit strings. The error and target are independent.
Use commas for finite LLRs and a dash for any empty vector. The executable
accepts up to 64 rows and columns per matrix, 64 for each subset parameter,
500,000 candidates, 128 iterations and 16,384 bytes per text line. A malformed
record fails the batch. Discard all output on failure.

Output fields are separated by pipes. The example gives
`1|-|3|1|1|3|1,1,2;2,0,1|2,2|S|1|0000000000000000`.
In order these are the GF(2) syndrome, first conflicting X/Z row pair
(or a dash), evaluated count, completeness flag, minimum subset size,
total, sorted (a,b,count) triples, participation vector, trial outcome
(C converged, D cutoff, S stalled), iterations and oscillation bits.

## Scope

The CSS check tests commutation only. The BP trial consumes explicit LLRs
and a syndrome, without porting the Python RNG or its aggregate scoring.
The discovery engine, production BP decoder, QEC-ADA comparison and performance
qualification remain separate work. Results do not establish physical fault
tolerance or authorize changing the active Python backend.
