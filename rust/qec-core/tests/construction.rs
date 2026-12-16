// SPDX-License-Identifier: MPL-2.0
use qec_core::{ConstructionError as Fail, CssCode, Error, Matrix, TannerSpec};

fn check_pairs(code: &CssCode) {
    let (rx, rz) = code.ranks();
    assert_eq!(code.k() + rx + rz, code.n());
    assert_eq!(code.hx().css_violation(code.hz()), Ok(None));
    for (i, p) in code.logicals().iter().enumerate() {
        let s = code.syndrome(&p.x, &p.z).unwrap();
        assert!(s.x_checks.iter().chain(&s.z_checks).all(|&b| b == 0));
        for (j, q) in code.logicals().iter().enumerate() {
            let dot = p.x.iter().zip(&q.z).fold(0, |v, (&x, &z)| v ^ (x & z));
            assert_eq!(dot, u8::from(i == j));
        }
    }
}

fn spec(m: usize, n: usize, dv: usize, dc: usize) -> TannerSpec {
    TannerSpec { checks: m, variables: n, variable_degree: dv, check_degree: dc }
}

#[test]
fn regular_order_degrees_and_reciprocal_edges() {
    let s = spec(4, 6, 2, 3);
    let g = s.build().unwrap();
    let reverse = s.build_ordered(&[5, 4, 3, 2, 1, 0]).unwrap();
    s.check(&g).unwrap();
    assert_eq!(g.edges(), 12);
    for v in 0..6 {
        let checks = |h: &Matrix, j| h.variable(j).unwrap().iter().map(|p| p.0).collect::<Vec<_>>();
        assert_eq!(checks(&g, v), checks(&reverse, 5 - v));
        for &(c, id) in g.variable(v).unwrap() {
            assert!(g.check(c).unwrap().contains(&(v, id)));
        }
    }
    let report = g.tanner_profile().unwrap();
    assert_eq!(report.variable_degrees, vec![2; 6]);
    assert_eq!(report.check_degrees, vec![3; 4]);
    assert_eq!(report.four_cycles, 0);
    let full = spec(3, 4, 3, 4).build().unwrap();
    assert_eq!(full.tanner_profile().unwrap().four_cycles, 18);
    assert_eq!(spec(2, 3, 0, 0).build().unwrap().edges(), 0);
}

#[test]
fn invalid_constructions_fail_closed() {
    for s in [spec(2, 3, 1, 1), spec(2, 2, 3, 3)] {
        assert_eq!(s.build().unwrap_err(), Fail::Degrees);
    }
    assert_eq!(spec(usize::MAX, 1, 0, 0).build().unwrap_err(), Fail::Dimensions);
    let s = spec(2, 2, 1, 1);
    for bad in [&[0][..], &[1, 1], &[2, 0]] {
        assert_eq!(s.build_ordered(bad).unwrap_err(), Fail::Order);
    }
    assert_eq!(s.check(&Matrix::dense(2, 2, &[0; 4]).unwrap()), Err(Fail::Degrees));
    let empty = |n| Matrix::sparse(0, n, []).unwrap();
    for (m, n) in [(0, 0), (2, 3), (257, 257)] {
        assert_eq!(CssCode::new(empty(m), empty(n)).unwrap_err(), Fail::Dimensions);
    }
    let tall = Matrix::sparse(129, 1, []).unwrap();
    assert_eq!(CssCode::new(tall, empty(1)).unwrap_err(), Fail::Dimensions);
    for side in [0, 1, 12, usize::MAX] {
        assert_eq!(CssCode::toric(side).unwrap_err(), Fail::Dimensions);
    }
    let large = Matrix::sparse(1, 256, []).unwrap();
    assert_eq!(CssCode::hypergraph_product(&large, &large).unwrap_err(), Fail::Dimensions);
    assert_eq!(CssCode::hypergraph_product(&large, &empty(1)).unwrap_err(), Fail::Dimensions);
}

#[test]
fn every_pair_of_two_by_three_checks() {
    // Independent rank oracle by enumerating the two-row span.
    let rows = |mask: u8| [mask & 7, mask >> 3];
    let rank = |[a,b]: [u8; 2]| {
        let mut span = vec![0, a, b, a ^ b];
        span.sort_unstable();
        span.dedup();
        span.len().trailing_zeros() as usize
    };
    let h = |mask: u8| Matrix::dense(2, 3,
        &(0..6).map(|i| (mask >> i) & 1).collect::<Vec<_>>()).unwrap();
    for x in 0u8..64 {
        for z in 0u8..64 {
            let first = (0..4).find(|&i| (rows(x)[i/2] & rows(z)[i%2]).count_ones() % 2 == 1);
            let result = CssCode::new(h(x), h(z));
            if let Some(i) = first {
                assert_eq!(result.unwrap_err(), Fail::NonCommuting { x_row: i/2, z_row: i%2 });
            } else {
                let code = result.unwrap();
                assert_eq!(code.ranks(), (rank(rows(x)), rank(rows(z))));
                check_pairs(&code);
            }
        }
    }
}

#[test]
fn empty_dependent_and_cross_word_pivots() {
    let hx = Matrix::sparse(3, 256, [(0, 63), (0, 64), (1, 63), (1, 64), (2, 255)]).unwrap();
    let hz = Matrix::sparse(1, 256, [(0, 63), (0, 64), (0, 128)]).unwrap();
    let code = CssCode::new(hx, hz).unwrap();
    assert_eq!((code.ranks(), code.k()), ((2, 1), 253));
    check_pairs(&code);
    let empty = Matrix::sparse(0, 3, []).unwrap();
    let free = CssCode::new(empty.clone(), empty).unwrap();
    assert_eq!(free.k(), 3);
    check_pairs(&free);
    let id = Matrix::sparse(3, 3, (0..3).map(|i| (i, i))).unwrap();
    let fixed = CssCode::new(id, Matrix::sparse(0, 3, []).unwrap()).unwrap();
    assert_eq!(fixed.k(), 0);
    check_pairs(&fixed);
}

#[test]
fn steane_single_qubit_syndromes_are_distinct() {
    let code = CssCode::steane().unwrap();
    assert_eq!((code.n(), code.ranks(), code.k()), (7, (3, 3), 1));
    check_pairs(&code);
    let mut seen = std::collections::BTreeSet::new();
    for i in 0..7 {
        for (a, b) in [(1, 0), (0, 1), (1, 1)] {
            let (mut x, mut z) = ([0; 7], [0; 7]);
            x[i] = a;
            z[i] = b;
            let s = code.syndrome(&x, &z).unwrap();
            assert_eq!(s.x_checks, (0..3).map(|j| b & ((i+1) >> j) as u8).collect::<Vec<_>>());
            assert!(seen.insert((s.x_checks, s.z_checks)));
        }
    }
    assert_eq!(seen.len(), 21);
    assert_eq!(code.syndrome(&[2; 7], &[0; 7]), Err(Error::NonBinary));
    assert_eq!(code.syndrome(&[0; 7], &[]), Err(Error::Shape));
}

#[test]
fn rectangular_product_and_periodic_lattices() {
    let a = Matrix::dense(2, 3, &[1, 1, 0, 0, 1, 1]).unwrap();
    let b = Matrix::dense(1, 2, &[1, 1]).unwrap();
    let product = CssCode::hypergraph_product(&a, &b).unwrap();
    assert_eq!((product.n(), product.ranks(), product.k()), (8, (4, 3), 1));
    check_pairs(&product);
    for d in 2..=11 {
        let code = CssCode::toric(d).unwrap();
        assert_eq!((code.n(), code.ranks(), code.k()), (2*d*d, (d*d-1, d*d-1), 2));
        for h in [code.hx(), code.hz()] {
            spec(d*d, 2*d*d, 2, 4).check(h).unwrap();
        }
        check_pairs(&code);
    }
}
