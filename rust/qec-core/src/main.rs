// SPDX-License-Identifier: MPL-2.0
//! Bounded line protocol for the differential runner. See README.md.
#![forbid(unsafe_code)]

use qec_core::{Matrix, Outcome};
use std::io::{self, BufRead, Read, Write};

fn number(token: &str, max: usize) -> Option<usize> {
    if !token.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    token.parse().ok().filter(|&x| x <= max)
}

fn bits(token: &str) -> Option<Vec<u8>> {
    if token == "-" {
        return Some(Vec::new());
    }
    token.bytes().map(|b| match b {
        b'0' | b'1' => Some(b - b'0'),
        _ => None,
    }).collect()
}

fn run(line: &str) -> Option<String> {
    let fields: Vec<_> = line.split_ascii_whitespace().collect();
    let [m, n, h, e, r, z, a, b, budget, target, values, limit] = fields.as_slice() else {
        return None;
    };
    let rows = number(m, 64)?;
    let cols = number(n, 64)?;
    let h = Matrix::dense(rows, cols, &bits(h)?).ok()?;
    let z = Matrix::dense(number(r, 64)?, cols, &bits(z)?).ok()?;
    let syndrome = h.syndrome(&bits(e)?).ok()?;
    let witness = match h.css_violation(&z).ok()? {
        Some((i, j)) => format!("{i},{j}"),
        None => "-".to_owned(),
    };
    let llr = if *values == "-" {
        Vec::new()
    } else {
        values.split(',').map(str::parse::<f64>).collect::<Result<Vec<_>, _>>().ok()?
    };
    let trial = h.trial(&bits(target)?, &llr, number(limit, 128)?).ok()?;
    let outcome = match trial.outcome {
        Outcome::Converged => "C",
        Outcome::Cutoff => "D",
        Outcome::Stalled => "S",
    };
    let search = h.trapping_sets(number(a, 64)?, number(b, 64)?, number(budget, 500_000)?);
    let syn: String = syndrome.iter().map(|&bit| char::from(b'0' + bit)).collect();
    let counts = search.counts.iter().map(|(&(a, b), count)| {
        format!("{a},{b},{count}")
    }).collect::<Vec<_>>().join(";");
    let participation = search.participation.iter().map(usize::to_string)
        .collect::<Vec<_>>().join(",");
    Some(format!(
        "{syn}|{witness}|{}|{}|{}|{}|{counts}|{participation}|{outcome}|{}|{:016x}",
        search.evaluated, u8::from(search.complete), search.min_size(),
        search.total(), trial.iterations, trial.oscillation().to_bits()
    ))
}

fn main() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut line = String::new();
    loop {
        line.clear();
        let size = input.by_ref().take(16385).read_line(&mut line)?;
        if size == 0 {
            break;
        }
        if let Some(answer) = (size <= 16384).then(|| run(&line)).flatten() {
            writeln!(output, "{answer}")?;
        } else {
            eprintln!("INVALID_INPUT");
            std::process::exit(2);
        }
    }
    output.flush()
}
