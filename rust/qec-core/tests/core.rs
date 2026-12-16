// SPDX-License-Identifier: MPL-2.0
use qec_core::{Error, Matrix, Outcome};

#[test]
fn construction_rejects_bad_shapes_values_and_edges() {
    assert_eq!(Matrix::dense(usize::MAX, 2, &[]).unwrap_err(), Error::Shape);
    assert_eq!(Matrix::dense(1, 1, &[2]).unwrap_err(), Error::NonBinary);
    for edges in [[(0, 0), (0, 0)], [(0, 1), (0, 0)], [(0, 0), (0, 2)]] {
        assert_eq!(Matrix::sparse(1, 2, edges).unwrap_err(), Error::InvalidEdge);
    }
    let h = Matrix::dense(1, 1, &[1]).unwrap();
    assert_eq!(h.syndrome(&[]), Err(Error::Shape));
    assert_eq!(h.syndrome(&[2]), Err(Error::NonBinary));
    assert_eq!(h.css_violation(&Matrix::dense(0, 2, &[]).unwrap()), Err(Error::Shape));
}

#[test]
fn sparse_and_dense_preserve_bidirectional_edge_order() {
    let h = Matrix::sparse(2, 3, [(0, 0), (0, 2), (1, 2)]).unwrap();
    assert_eq!(h.shape(), (2, 3));
    assert_eq!(h.edges(), 3);
    assert_eq!(h.check(0).unwrap(), &[(0, 0), (2, 1)]);
    assert_eq!(h.variable(2).unwrap(), &[(0, 1), (1, 2)]);
    assert!(h.variable(1).unwrap().is_empty());
    assert!(h.check(2).is_none());
    assert_eq!(h.syndrome(&[1, 0, 1]).unwrap(), [0, 1]);
}

#[test]
fn every_three_by_four_syndrome() {
    for mask in 0u32..4096 {
        let bits: Vec<_> = (0..12).map(|i| ((mask >> i) & 1) as u8).collect();
        let h = Matrix::dense(3, 4, &bits).unwrap();
        for pattern in 0u32..16 {
            let error: Vec<_> = (0..4).map(|j| ((pattern >> j) & 1) as u8).collect();
            let expected: Vec<_> = (0..3).map(|i| {
                (((mask >> (4 * i)) & pattern).count_ones() % 2) as u8
            }).collect();
            assert_eq!(h.syndrome(&error).unwrap(), expected);
        }
    }
}

#[test]
fn css_witness_and_commuting_pair() {
    let x = Matrix::dense(2, 3, &[1, 1, 0, 0, 1, 1]).unwrap();
    let z = Matrix::dense(1, 3, &[1, 1, 1]).unwrap();
    assert_eq!(x.css_violation(&z), Ok(None));
    assert_eq!(x.css_violation(&x), Ok(Some((0, 1))));
}

#[test]
fn exact_budget_is_complete_and_partial_results_are_explicit() {
    let h = Matrix::sparse(4, 4, (0..4).map(|i| (i, i))).unwrap();
    for budget in 0..=16 {
        let r = h.trapping_sets(6, 4, budget);
        assert_eq!(r.evaluated, budget.min(15));
        assert_eq!(r.total(), r.evaluated);
        assert_eq!(r.complete, budget >= 15);
    }
    let all = h.trapping_sets(6, 4, 15);
    assert_eq!(all.participation, [8; 4]);
    assert_eq!(all.counts[&(2, 2)], 6);
    let empty = Matrix::dense(3, 0, &[]).unwrap();
    assert!(empty.trapping_sets(6, 4, 0).complete);
    assert_eq!(empty.syndrome(&[]).unwrap(), [0; 3]);
}

#[test]
fn bounded_prefix_never_needs_the_full_binomial_sum() {
    let h = Matrix::sparse(0, 1000, []).unwrap();
    let result = h.trapping_sets(1000, 0, 1001);
    assert_eq!(result.counts[&(2, 0)], 1);
    assert_eq!(result.evaluated, 1001);
    assert!(!result.complete);
}

#[test]
fn cutoff_degree_one_and_last_iteration() {
    let h = Matrix::dense(1, 2, &[1, 1]).unwrap();
    assert_eq!(h.trial(&[1], &[2.0; 2], 1).unwrap().outcome, Outcome::Stalled);
    assert_eq!(h.trial(&[1], &[1e6; 2], 1).unwrap().outcome, Outcome::Stalled);
    assert_eq!(h.trial(&[1], &[2e6; 2], 1).unwrap().outcome, Outcome::Cutoff);
    assert_eq!(h.trial(&[0], &[2e6; 2], 1).unwrap().outcome, Outcome::Converged);
    let one = Matrix::dense(1, 1, &[1]).unwrap();
    let trial = one.trial(&[1], &[2.0], 3).unwrap();
    assert_eq!(trial.outcome, Outcome::Stalled);
    assert_eq!(trial.iterations, 3);
    assert_eq!(trial.comparisons, 2);
    assert_eq!(one.trial(&[1], &[f64::NAN], 3), Err(Error::NonFinite));
    assert_eq!(one.trial(&[2], &[0.0], 3), Err(Error::NonBinary));
    assert_eq!(one.trial(&[], &[0.0], 3), Err(Error::Shape));
}

#[test]
fn finite_llrs_can_overflow_before_convergence_or_cutoff() {
    let h = Matrix::dense(1, 2, &[1, 1]).unwrap();
    for llr in [[1e308, 1e308], [-1e308, -1e308]] {
        let trial = h.trial(&[0], &llr, 2).unwrap();
        assert_eq!((trial.outcome, trial.iterations), (Outcome::Converged, 1));
    }
    // The first row still overflows, but the empty second check cannot be met.
    let g = Matrix::dense(2, 2, &[1, 1, 0, 0]).unwrap();
    let trial = g.trial(&[0, 1], &[1e308, 1e308], 2).unwrap();
    assert_eq!((trial.outcome, trial.iterations), (Outcome::Cutoff, 1));
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(h.trial(&[0], &[bad, 1.0], 2), Err(Error::NonFinite));
    }
}
