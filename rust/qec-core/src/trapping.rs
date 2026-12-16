// SPDX-License-Identifier: MPL-2.0
use crate::Matrix;
use std::collections::BTreeMap;

/// When incomplete, counts are lower bounds. Do not rank by participation.
#[derive(Debug, PartialEq, Eq)]
pub struct Search {
    pub evaluated: usize,
    pub complete: bool,
    pub counts: BTreeMap<(usize, usize), usize>,
    pub participation: Vec<usize>,
}

impl Search {
    pub fn total(&self) -> usize {
        self.counts.values().sum()
    }

    pub fn min_size(&self) -> usize {
        self.counts.keys().next().map_or(0, |&(a, _)| a)
    }
}

impl Matrix {
    /// Match the Python detector's cardinality/lexicographic order, including
    /// disconnected subsets. No binomial coefficient or subset history needed.
    pub fn trapping_sets(&self, max_a: usize, max_b: usize, budget: usize) -> Search {
        let (m, n) = self.shape();
        let mut out = Search {
            evaluated: 0,
            complete: true,
            counts: BTreeMap::new(),
            participation: vec![0; n],
        };
        let mut degree = vec![0u8; m];
        let mut touched = Vec::new();
        for a in 1..=max_a.min(n) {
            let mut subset: Vec<_> = (0..a).collect();
            loop {
                // Only an actual next candidate proves truncation.
                if out.evaluated == budget {
                    out.complete = false;
                    return out;
                }
                out.evaluated += 1;
                let mut elementary = true;
                let mut odd = 0;
                'nodes: for &j in &subset {
                    for &(i, _) in &self.variables[j] {
                        match degree[i] {
                            0 => {
                                touched.push(i);
                                odd += 1;
                            }
                            1 => odd -= 1,
                            _ => {
                                elementary = false;
                                break 'nodes;
                            }
                        }
                        degree[i] += 1;
                    }
                }
                for i in touched.drain(..) {
                    degree[i] = 0;
                }
                if elementary && odd <= max_b {
                    *out.counts.entry((a, odd)).or_default() += 1;
                    for &j in &subset {
                        out.participation[j] += 1;
                    }
                }

                let Some(k) = (0..a).rev().find(|&i| subset[i] < n - a + i) else {
                    break;
                };
                subset[k] += 1;
                for i in k + 1..a {
                    subset[i] = subset[i - 1] + 1;
                }
            }
        }
        out
    }
}
