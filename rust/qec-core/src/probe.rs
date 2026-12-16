// SPDX-License-Identifier: MPL-2.0
use crate::{Error, Matrix};

#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Converged,
    Cutoff,
    Stalled,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Trial {
    pub outcome: Outcome,
    pub iterations: usize,
    pub flips: usize,
    pub comparisons: usize,
}

impl Trial {
    pub fn oscillation(&self) -> f64 {
        self.flips as f64 / self.comparisons.max(1) as f64
    }
}

impl Matrix {
    /// One supplied-input min-sum diagnostic. No RNG or production decoder state.
    pub fn trial(&self, syndrome: &[u8], llr: &[f64], limit: usize) -> Result<Trial, Error> {
        let (m, n) = self.shape();
        if syndrome.len() != m || llr.len() != n {
            return Err(Error::Shape);
        }
        if syndrome.iter().any(|&x| x > 1) {
            return Err(Error::NonBinary);
        }
        if !llr.iter().all(|x| x.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut result = Trial {
            outcome: Outcome::Stalled,
            iterations: 0,
            flips: 0,
            comparisons: 0,
        };
        let mut incoming = vec![0.0; self.edges];
        let mut outgoing = vec![0.0; self.edges];
        let mut last = vec![0; n];
        let mut hard = vec![0; n];
        for iteration in 1..=limit {
            result.iterations = iteration;
            for (j, neighbours) in self.variables.iter().enumerate() {
                for &(_, edge) in neighbours {
                    // Sum in reference order. Subtracting from a cached total
                    // can change rounding at the decision boundary.
                    let mut total = llr[j];
                    for &(_, other) in neighbours {
                        if edge != other {
                            total += incoming[other];
                        }
                    }
                    if !total.is_finite() {
                        return Err(Error::NonFinite);
                    }
                    outgoing[edge] = total;
                }
            }
            for (i, row) in self.checks.iter().enumerate() {
                for &(_, edge) in row {
                    let mut negative = syndrome[i] == 1;
                    let mut magnitude = if row.len() == 1 { 0.0 } else { f64::INFINITY };
                    for &(_, other) in row {
                        if other != edge {
                            negative ^= outgoing[other] < 0.0;
                            magnitude = magnitude.min(outgoing[other].abs());
                        }
                    }
                    incoming[edge] = if negative { -magnitude } else { magnitude };
                }
            }
            for (j, neighbours) in self.variables.iter().enumerate() {
                let mut total = llr[j];
                for &(_, edge) in neighbours {
                    total += incoming[edge];
                }
                if !total.is_finite() {
                    return Err(Error::NonFinite);
                }
                hard[j] = u8::from(total < 0.0);
            }
            if self.syndrome(&hard)? == syndrome {
                result.outcome = Outcome::Converged;
                break;
            }
            if iteration > 1 {
                result.comparisons = result.comparisons.checked_add(n).ok_or(Error::Overflow)?;
                result.flips += hard.iter().zip(&last).filter(|(a, b)| a != b).count();
            }
            std::mem::swap(&mut hard, &mut last);
            if incoming.iter().any(|x| x.abs() > 1e6) {
                result.outcome = Outcome::Cutoff;
                break;
            }
        }
        Ok(result)
    }
}
