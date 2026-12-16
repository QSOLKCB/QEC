// SPDX-License-Identifier: MPL-2.0
//! Sparse binary parity checks with stable, row-major Tanner edge IDs.
#![forbid(unsafe_code)]

mod probe;
mod trapping;

pub use probe::{Outcome, Trial};
pub use trapping::Search;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    NonBinary,
    InvalidEdge,
    NonFinite,
    Overflow,
}

#[derive(Debug, Clone)]
pub struct Matrix {
    // Each adjacency entry is (neighbour, edge ID). Both sides are sorted.
    checks: Vec<Vec<(usize, usize)>>,
    variables: Vec<Vec<(usize, usize)>>,
    edges: usize,
}

impl Matrix {
    /// Construct from strictly increasing (check, variable) coordinates.
    /// Duplicate entries are errors, never implicit mod-two cancellation.
    pub fn sparse(
        rows: usize,
        cols: usize,
        edges: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<Self, Error> {
        let mut checks = Vec::new();
        let mut variables = Vec::new();
        checks.try_reserve_exact(rows).map_err(|_| Error::Shape)?;
        variables.try_reserve_exact(cols).map_err(|_| Error::Shape)?;
        checks.resize_with(rows, Vec::new);
        variables.resize_with(cols, Vec::new);
        let mut previous = None;
        let mut count = 0;
        for (i, j) in edges {
            if i >= rows || j >= cols || previous.is_some_and(|p| p >= (i, j)) {
                return Err(Error::InvalidEdge);
            }
            checks[i].push((j, count));
            variables[j].push((i, count));
            count += 1;
            previous = Some((i, j));
        }
        Ok(Self { checks, variables, edges: count })
    }

    pub fn dense(rows: usize, cols: usize, bits: &[u8]) -> Result<Self, Error> {
        if rows.checked_mul(cols) != Some(bits.len()) {
            return Err(Error::Shape);
        }
        if bits.iter().any(|&b| b > 1) {
            return Err(Error::NonBinary);
        }
        // A zero-width input has no entries, so division is never evaluated.
        let ones = bits.iter().enumerate().filter(|(_, b)| **b == 1);
        Self::sparse(rows, cols, ones.map(|(k, _)| (k / cols, k % cols)))
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.checks.len(), self.variables.len())
    }

    pub fn edges(&self) -> usize {
        self.edges
    }

    pub fn check(&self, i: usize) -> Option<&[(usize, usize)]> {
        self.checks.get(i).map(Vec::as_slice)
    }

    pub fn variable(&self, j: usize) -> Option<&[(usize, usize)]> {
        self.variables.get(j).map(Vec::as_slice)
    }

    /// Compute H e over GF(2).
    pub fn syndrome(&self, error: &[u8]) -> Result<Vec<u8>, Error> {
        if error.len() != self.variables.len() {
            return Err(Error::Shape);
        }
        if error.iter().any(|&b| b > 1) {
            return Err(Error::NonBinary);
        }
        Ok(self.checks.iter().map(|row| {
            row.iter().fold(0, |bit, &(j, _)| bit ^ error[j])
        }).collect())
    }

    /// Return the lexicographically first noncommuting row pair of X Z^T.
    pub fn css_violation(&self, z: &Self) -> Result<Option<(usize, usize)>, Error> {
        if self.variables.len() != z.variables.len() {
            return Err(Error::Shape);
        }
        for (i, row) in self.checks.iter().enumerate() {
            for (j, other) in z.checks.iter().enumerate() {
                let mut odd = false;
                let mut k = 0;
                for &(col, _) in row {
                    while k < other.len() && other[k].0 < col {
                        k += 1;
                    }
                    if k < other.len() && other[k].0 == col {
                        odd = !odd;
                    }
                }
                if odd {
                    return Ok(Some((i, j)));
                }
            }
        }
        Ok(None)
    }
}

mod css;
mod tanner;
pub use css::{CssCode, CssSyndrome, LogicalPair};
pub use tanner::{TannerProfile, TannerSpec};

/// Bounds shared with the binary CSS presentation experiment.
pub const MAX_QUBITS: usize = 256;
pub const MAX_CHECKS: usize = 128;

#[derive(Debug, PartialEq, Eq)]
pub enum ConstructionError {
    Matrix(Error),
    Dimensions,
    Degrees,
    Order,
    Placement { variable: usize },
    NonCommuting { x_row: usize, z_row: usize },
    Rank,
}

impl From<Error> for ConstructionError {
    fn from(err: Error) -> Self {
        Self::Matrix(err)
    }
}
