// SPDX-License-Identifier: MPL-2.0
//! Deterministic construction on the bounded binary graph domain.
use crate::{ConstructionError, Matrix, MAX_CHECKS, MAX_QUBITS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TannerSpec {
    pub checks: usize,
    pub variables: usize,
    pub variable_degree: usize,
    pub check_degree: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TannerProfile {
    pub check_degrees: Vec<usize>,
    pub variable_degrees: Vec<usize>,
    pub four_cycles: usize,
}

impl TannerSpec {
    fn validate(self) -> Result<(), ConstructionError> {
        let Self { checks: m, variables: n, variable_degree: dv, check_degree: dc } = self;
        if !(1..=MAX_CHECKS).contains(&m) || !(1..=MAX_QUBITS).contains(&n) {
            return Err(ConstructionError::Dimensions);
        }
        if dv > m || dc > n || n * dv != m * dc {
            return Err(ConstructionError::Degrees);
        }
        Ok(())
    }

    /// Natural variable order, breaking score ties by the lowest check ID.
    pub fn build(self) -> Result<Matrix, ConstructionError> {
        self.validate()?;
        self.build_ordered(&(0..self.variables).collect::<Vec<_>>())
    }

    /// As in the Python reference, fail if greedy placement gets stuck.
    /// Never substitute a different graph or return a partial placement.
    pub fn build_ordered(self, order: &[usize]) -> Result<Matrix, ConstructionError> {
        self.validate()?;
        let Self { checks: m, variables: n, variable_degree: dv, check_degree: dc } = self;
        let mut seen = vec![false; n];
        if order.len() != n || order.iter().any(|&v| v >= n || std::mem::replace(&mut seen[v], true)) {
            return Err(ConstructionError::Order);
        }
        let mut bits = vec![0; m * n];
        let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); m];
        let mut shared = vec![0usize; n];
        for &v in order {
            shared.fill(0);
            for _ in 0..dv {
                // shared[u] counts checks already joining u and v. Each prior
                // neighbour is a completed variable of degree dv, so the
                // reference curvature term is exactly dv * current load.
                let selected = (0..m)
                    .filter(|&c| bits[c * n + v] == 0 && neighbours[c].len() < dc)
                    .min_by_key(|&c| {
                        let row = &neighbours[c];
                        let cycles: usize = row.iter().map(|&u| shared[u]).sum();
                        let overlap = row.iter().filter(|&&u| shared[u] != 0).count();
                        (12 * cycles + 4 * overlap + (2 + dv) * row.len(), c)
                    })
                    .ok_or(ConstructionError::Placement { variable: v })?;
                for &u in &neighbours[selected] {
                    shared[u] += 1;
                }
                bits[selected * n + v] = 1;
                neighbours[selected].push(v);
            }
        }
        let graph = Matrix::dense(m, n, &bits)?;
        self.check(&graph)?;
        Ok(graph)
    }

    pub fn check(self, graph: &Matrix) -> Result<(), ConstructionError> {
        self.validate()?;
        if graph.shape() != (self.checks, self.variables) {
            return Err(ConstructionError::Dimensions);
        }
        if graph.checks.iter().any(|row| row.len() != self.check_degree)
            || graph.variables.iter().any(|col| col.len() != self.variable_degree)
        {
            return Err(ConstructionError::Degrees);
        }
        Ok(())
    }
}

impl Matrix {
    /// Isolated nodes have degree zero. A pair of checks with t common
    /// variables contributes t*(t-1)/2 distinct undirected four-cycles.
    pub fn tanner_profile(&self) -> Result<TannerProfile, ConstructionError> {
        let (m, n) = self.shape();
        if m > MAX_CHECKS || n > MAX_QUBITS {
            return Err(ConstructionError::Dimensions);
        }
        let mut pairs = vec![0usize; m * m];
        let mut four_cycles = 0;
        for col in &self.variables {
            for (k, &(i, _)) in col.iter().enumerate() {
                for &(j, _) in &col[..k] {
                    let count = &mut pairs[i * m + j];
                    four_cycles += *count;
                    *count += 1;
                }
            }
        }
        Ok(TannerProfile {
            check_degrees: self.checks.iter().map(Vec::len).collect(),
            variable_degrees: self.variables.iter().map(Vec::len).collect(),
            four_cycles,
        })
    }
}
