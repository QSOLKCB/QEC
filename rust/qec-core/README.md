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

The original batch CSS check tests commutation only. The BP trial consumes explicit LLRs
and a syndrome, without porting the Python RNG or its aggregate scoring.
The discovery engine, production BP decoder, QEC-ADA comparison and performance
qualification remain separate work. Results do not establish physical fault
tolerance or authorize changing the active Python backend.

## QRS-002 — Tanner graph and CSS construction

The original no-argument protocol is unchanged. Use the same offline commands
above for the combined suite. To run construction from the repository root:

```sh
printf '%s\n' 'T 4 6 2 3' 'S 0000000 0000000' | cargo run -q --offline --locked --manifest-path rust/qec-core/Cargo.toml -- construct
```

Expected stdout:

```text
101010100101011001010110|0
7|3|101010101100110001111|3|101010101100110001111|3|3|1|000|000
```

| Record | Meaning |
| --- | --- |
| `T m n dv dc` | Regular graph, m checks and n variables with variable degree dv and check degree dc |
| `C n mx Hx mz Hz x z` | Validate supplied binary CSS checks with n columns |
| `P ma na A mb nb B x z` | Hypergraph product of two nonempty binary check matrices |
| `R side x z` | Periodic square toric code, side 2 through 11 |
| `S x z` | Seven-qubit Steane code, Hamming columns 1 through 7, low bit first |

Matrices use row-major binary digits. A dash denotes an empty sector or
syndrome. Supply separate binary Pauli components x and z, each of length n
for the resulting code. A simultaneous 1 on a site represents Y up to phase.
Construction accepts up to 131,072 bytes per line, including the newline,
with the same 16 MiB output bound and whole-batch rejection as the base CLI.

T returns the matrix and undirected four-cycle count, separated by a pipe.
Other records return `n|mx|Hx|mz|Hz|rank_x|rank_z|k|Hx*z|Hz*x`.
The bounded domain is 1–256 qubits and 0–128 rows per check sector.
Regular graphs require at least one check. Zero degrees are permitted together.
Both product factors must have positive dimensions. For A of size ma × na
and B of size mb × nb the result has na·nb + ma·mb qubits, ma·nb X checks
and na·mb Z checks. The bounds apply before allocating the product.

### Library contracts

- `TannerSpec::build` follows QEC's natural-order greedy score and lowest-ID
  tie break. `build_ordered` accepts a variable permutation. Degree violations
  and incomplete placement return errors. `check` validates an existing graph.
  `Matrix::tanner_profile` reports both degree vectors and four-cycles.
- `CssCode::new` checks dimensions and returns the first noncommuting row pair
  in lexicographic order. Repeated generators, empty sectors and k=0 are
  valid. Exact packed GF(2) elimination computes k = n − rank(Hx) − rank(Hz).
  A zero syndrome alone does not establish that an error is a stabilizer.
- `CssCode::logicals` returns k paired logical representatives. Choose disjoint
  pivot columns for the X and Z row spaces. For each unused column, set that
  bit in both representatives and use opposite-sector pivots to clear their
  syndromes. Only the free columns overlap across sectors, giving the identity
  matrix of X/Z pairings. The representatives need not be minimum weight.
- `hypergraph_product`, `toric` and `steane` all call the same validator.
  This implementation covers unsigned binary CSS. Nonbinary protograph lifts,
  distance certification, error recovery and physical control remain separate.

### Evidence

The live Python check uses the pinned QEC deterministic constructor, CSS
parameter and syndrome functions, and independent NumPy Kronecker products.
The QRS-002 transcript covers 304 regular graphs, 572 supplied CSS pairs,
1,024 rectangular products, 10 tori and all 16,384 Steane Pauli inputs.
Native tests check 4,096 small sector pairs including every commutation
failure, cross-word pivots, paired logicals and degree constraints.
Sixteen invalid construction batches must fail without output.

The combined `qrs.parity.v2` receipt retains the original `reference.json`
and binds the new `construction.json`, generator and crate sources. Replay
each historical v1 receipt at its original commit. Use a fresh output path
for v2. Neither receipt operation executes the Python reference algorithms.
