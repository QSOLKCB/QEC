# QEC Across Languages — The Rust Reformation

This experimental crate implements a first independent slice of the Python
research framework. The crate needs Rust 1.74 or newer, has no third-party
dependencies and does not link to Python. The existing Rust TUI and the
production decoder are unchanged.

## Run from the repository root

```sh
cargo test --manifest-path rust/qec-core/Cargo.toml --offline --locked
uv run --offline --no-project --with numpy==2.3.5 python rust/qec-core/check_reference.py
uv run --offline --no-project --with numpy==2.3.5 python rust/qec-core/verify_tests.py
uv run --offline --no-project --with numpy==2.3.5 python rust/qec-core/verify.py --receipt parity.json
uv run --offline --no-project --with numpy==2.3.5 python rust/qec-core/verify.py --check parity.json
```

The uv commands require a locally cached Python and NumPy wheel. With NumPy
already installed, use `python rust/qec-core/verify.py` directly. The verifier
builds only the bytes it hashes in a private temporary directory. Changes to
the snapshot or checkout detected during the run invalidate the result.
Receipt publication uses an atomic hard link to a flushed same-directory
temporary file. The filesystem must support hard links and the destination
must be new. Checking regenerates
the evidence and compares every byte, including the final newline. A changed
reference fails closed. Investigate the change before introducing a new
version of the reference. Never regenerate evidence simply to silence drift.

## What is measured

- **QRS-000** pins fusion-qec commit
  `d762918c20a9af472e6227ad05de3b2ed7e27bf0` and SHA-256 digests of its
  trapping-set and probe modules. Only the separate `check_reference.py`
  differential test executes these modules. NumPy supplies independent GF(2)
  products. Receipt operations hash the reference files as data, regenerate
  inputs and verify Rust output against the frozen transcript SHA-256 in
  `reference.json`. They never import or execute the Python decoder.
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
cutoff cases. The differential test compares Rust against Python byte for
byte, including the binary64 oscillation ratio. It separately checks three
overflow cases. Finite channel values may produce infinite intermediate
sums. The trial checks hard-decision convergence before magnitude cutoff.
The verifier compares two fresh Rust processes and rejects ten malformed
batches, including failures after 1,024 valid rows. The receipt binds the files, cases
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
500,000 candidates, 128 iterations and 16,384 bytes per text line. The CLI
buffers up to 16 MiB of results including newlines before writing to stdout
at EOF. A malformed record or exceeding this limit rejects the entire batch
with exit code 2 and empty stdout.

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
