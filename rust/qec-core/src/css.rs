// SPDX-License-Identifier: MPL-2.0
//! Unsigned binary CSS stabilizers and deterministic logical representatives.
use crate::{ConstructionError, Error, Matrix, MAX_CHECKS, MAX_QUBITS};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogicalPair {
    pub x: Vec<u8>,
    pub z: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct CssSyndrome {
    /// Hx times the Z component of the error.
    pub x_checks: Vec<u8>,
    /// Hz times the X component of the error.
    pub z_checks: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct CssCode {
    hx: Matrix,
    hz: Matrix,
    ranks: (usize, usize),
    logicals: Vec<LogicalPair>,
}

fn dimensions(mx: usize, mz: usize, n: usize) -> Result<(), ConstructionError> {
    if mx > MAX_CHECKS || mz > MAX_CHECKS || !(1..=MAX_QUBITS).contains(&n) {
        return Err(ConstructionError::Dimensions);
    }
    Ok(())
}

type Row = [u64; MAX_QUBITS / 64];

fn bit(row: &Row, col: usize) -> bool {
    row[col / 64] & (1u64 << (col % 64)) != 0
}

// Retain the row operations on all columns, including excluded pivot sites.
fn reduce(h: &Matrix, used: &mut [bool]) -> Result<Vec<(usize, Row)>, ConstructionError> {
    let mut rows = Vec::new();
    for check in &h.checks {
        let mut row = [0; MAX_QUBITS / 64];
        for &(j, _) in check {
            row[j / 64] |= 1u64 << (j % 64);
        }
        rows.push(row);
    }
    let mut pivots = Vec::new();
    for (col, taken) in used.iter_mut().enumerate() {
        if *taken {
            continue;
        }
        let k = pivots.len();
        let Some(p) = (k..rows.len()).find(|&i| bit(&rows[i], col)) else {
            continue;
        };
        rows.swap(k, p);
        let pivot = rows[k];
        for (i, row) in rows.iter_mut().enumerate() {
            if i != k && bit(row, col) {
                for (word, mask) in row.iter_mut().zip(pivot) {
                    *word ^= mask;
                }
            }
        }
        pivots.push(col);
        *taken = true;
    }
    if rows[pivots.len()..].iter().flatten().any(|&word| word != 0) {
        return Err(ConstructionError::Rank);
    }
    Ok(pivots.into_iter().zip(rows).collect())
}

fn representative(n: usize, free: usize, opposite: &[(usize, Row)]) -> Vec<u8> {
    let mut out = vec![0; n];
    out[free] = 1;
    for &(p, ref row) in opposite {
        out[p] = u8::from(bit(row, free));
    }
    out
}

impl CssCode {
    /// Accept dependent and empty check sectors. A code with k=0 is valid.
    pub fn new(hx: Matrix, hz: Matrix) -> Result<Self, ConstructionError> {
        let (mx, n) = hx.shape();
        let (mz, nz) = hz.shape();
        dimensions(mx, mz, n)?;
        if n != nz {
            return Err(ConstructionError::Dimensions);
        }
        if let Some((x_row, z_row)) = hx.css_violation(&hz)? {
            return Err(ConstructionError::NonCommuting { x_row, z_row });
        }
        // A Z row supported solely on X pivots and orthogonal to all
        // reduced X rows is zero. Z pivots can therefore be chosen disjointly.
        let mut used = vec![false; n];
        let x = reduce(&hx, &mut used)?;
        let z = reduce(&hz, &mut used)?;
        let logicals = (0..n).filter(|&j| !used[j]).map(|j| LogicalPair {
            x: representative(n, j, &z),
            z: representative(n, j, &x),
        }).collect();
        Ok(Self { hx, hz, ranks: (x.len(), z.len()), logicals })
    }

    pub fn hx(&self) -> &Matrix { &self.hx }
    pub fn hz(&self) -> &Matrix { &self.hz }
    pub fn n(&self) -> usize { self.hx.shape().1 }
    pub fn k(&self) -> usize { self.logicals.len() }
    pub fn ranks(&self) -> (usize, usize) { self.ranks }
    pub fn logicals(&self) -> &[LogicalPair] { &self.logicals }

    pub fn syndrome(&self, x: &[u8], z: &[u8]) -> Result<CssSyndrome, Error> {
        Ok(CssSyndrome {
            x_checks: self.hx.syndrome(z)?,
            z_checks: self.hz.syndrome(x)?,
        })
    }

    /// Hx = [A ⊗ I_nb | I_ma ⊗ B^T], Hz = [I_na ⊗ B | A^T ⊗ I_mb].
    pub fn hypergraph_product(a: &Matrix, b: &Matrix) -> Result<Self, ConstructionError> {
        let (ma, na) = a.shape();
        let (mb, nb) = b.shape();
        if [ma, na, mb, nb].iter().any(|&v| v == 0 || v > MAX_QUBITS) {
            return Err(ConstructionError::Dimensions);
        }
        let offset = na * nb;
        let n = offset + ma * mb;
        let (mx, mz) = (ma * nb, na * mb);
        dimensions(mx, mz, n)?;
        let mut x = Vec::new();
        let mut z = Vec::new();
        for i in 0..ma {
            for j in 0..nb {
                let row = i * nb + j;
                for &(v, _) in &a.checks[i] {
                    x.push((row, v * nb + j));
                }
                for &(c, _) in &b.variables[j] {
                    x.push((row, offset + i * mb + c));
                }
            }
        }
        for i in 0..na {
            for j in 0..mb {
                let row = i * mb + j;
                for &(v, _) in &b.checks[j] {
                    z.push((row, i * nb + v));
                }
                for &(c, _) in &a.variables[i] {
                    z.push((row, offset + c * mb + j));
                }
            }
        }
        Self::new(Matrix::sparse(mx, n, x)?, Matrix::sparse(mz, n, z)?)
    }

    /// Square periodic lattice from two cyclic repetition checks.
    pub fn toric(side: usize) -> Result<Self, ConstructionError> {
        if side < 2 || side > MAX_CHECKS / side {
            return Err(ConstructionError::Dimensions);
        }
        let mut bits = vec![0; side * side];
        for i in 0..side {
            bits[i * side + i] = 1;
            bits[i * side + (i + 1) % side] = 1;
        }
        let cycle = Matrix::dense(side, side, &bits)?;
        Self::hypergraph_product(&cycle, &cycle)
    }

    /// Hamming parity columns 1..=7, low bit first.
    pub fn steane() -> Result<Self, ConstructionError> {
        let bits: Vec<u8> = (0..3).flat_map(|i| (1u8..=7).map(move |j| (j >> i) & 1)).collect();
        let h = Matrix::dense(3, 7, &bits)?;
        Self::new(h.clone(), h)
    }
}
