// SPDX-License-Identifier: MPL-2.0
//! Bounded text interface for graph and CSS construction.
use super::{bits, number};
use qec_core::{CssCode, Matrix, TannerSpec, MAX_CHECKS, MAX_QUBITS};

fn matrix(rows: &str, cols: &str, data: &str) -> Option<Matrix> {
    Matrix::dense(number(rows, MAX_CHECKS)?, number(cols, MAX_QUBITS)?, &bits(data)?).ok()
}

fn vector(bits: &[u8]) -> String {
    if bits.is_empty() {
        return "-".to_owned();
    }
    bits.iter().map(|&v| char::from(b'0' + v)).collect()
}

fn dense(h: &Matrix) -> String {
    let (m, n) = h.shape();
    let mut out = vec![0; m * n];
    for i in 0..m {
        for &(j, _) in h.check(i).unwrap() {
            out[i * n + j] = 1;
        }
    }
    vector(&out)
}

pub fn run(line: &str) -> Option<String> {
    let fields: Vec<_> = line.split_ascii_whitespace().collect();
    let (code, x, z) = match fields.as_slice() {
        ["T", m, n, dv, dc] => {
            let h = TannerSpec {
                checks: number(m, MAX_CHECKS)?,
                variables: number(n, MAX_QUBITS)?,
                variable_degree: number(dv, MAX_CHECKS)?,
                check_degree: number(dc, MAX_QUBITS)?,
            }.build().ok()?;
            return Some(format!("{}|{}", dense(&h), h.tanner_profile().ok()?.four_cycles));
        }
        ["C", n, mx, hx, mz, hz, x, z] => {
            (CssCode::new(matrix(mx, n, hx)?, matrix(mz, n, hz)?).ok()?, x, z)
        }
        ["P", ma, na, a, mb, nb, b, x, z] => {
            (CssCode::hypergraph_product(&matrix(ma, na, a)?, &matrix(mb, nb, b)?).ok()?, x, z)
        }
        ["R", side, x, z] => (CssCode::toric(number(side, MAX_CHECKS)?).ok()?, x, z),
        ["S", x, z] => (CssCode::steane().ok()?, x, z),
        _ => return None,
    };
    let s = code.syndrome(&bits(x)?, &bits(z)?).ok()?;
    let (rx, rz) = code.ranks();
    Some(format!("{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        code.n(), code.hx().shape().0, dense(code.hx()), code.hz().shape().0, dense(code.hz()),
        rx, rz, code.k(), vector(&s.x_checks), vector(&s.z_checks)))
}
