use crate::{Error, Result};

const UNASSIGNED: usize = usize::MAX;

#[derive(Debug, Default, Clone)]
pub struct Workspace {
    u: Vec<f64>,
    v: Vec<f64>,
    shortest: Vec<f64>,
    path: Vec<usize>,
    row_of_col: Vec<usize>,
    col_of_row: Vec<usize>,
    /// Columns reached by the current path search: the column, its path length and its dual.
    visited: Vec<(usize, f64, f64)>,
    pub(crate) cost: Vec<f64>,
    group_v: Vec<Vec<f64>>,
    pub(crate) chosen: Vec<u32>,
}

impl Workspace {
    pub(crate) fn swap_duals(&mut self, group: usize) {
        std::mem::swap(&mut self.v, &mut self.group_v[group]);
    }

    pub(crate) fn ensure_groups(&mut self, n: usize) {
        self.group_v.resize_with(n, Vec::new);
    }

    fn reset(&mut self, n_rows: usize, n_cols: usize, keep_v: bool) {
        self.u.clear();
        self.u.resize(n_rows, 0.0);
        if !keep_v {
            self.v.clear();
            self.v.resize(n_cols, 0.0);
        }
        self.shortest.resize(n_cols, f64::INFINITY);
        self.path.clear();
        self.path.resize(n_cols, UNASSIGNED);
        self.row_of_col.clear();
        self.row_of_col.resize(n_cols, UNASSIGNED);
        self.col_of_row.clear();
        self.col_of_row.resize(n_rows, UNASSIGNED);
    }
}

/// Minimum-cost assignment of every row to a distinct column. `cost` is row-major with `n_rows * n_cols` entries and `n_rows <= n_cols`. Returns the column chosen for each row and the total cost. Fails on a wrong length, more rows than columns, or entries that are not finite or too large.
pub fn solve(cost: &[f64], n_rows: usize, n_cols: usize) -> Result<(Vec<u32>, f64)> {
    solve_with(&mut Workspace::default(), cost, n_rows, n_cols)
}

pub fn solve_with(
    ws: &mut Workspace,
    cost: &[f64],
    n_rows: usize,
    n_cols: usize,
) -> Result<(Vec<u32>, f64)> {
    solve_warm(ws, cost, n_rows, n_cols, false)
}

/// With `warm`, square problems reuse the column duals left in `ws.v` by the previous solve of the same size; rectangular ones always start cold because stale duals on free columns break optimality.
pub fn solve_warm(
    ws: &mut Workspace,
    cost: &[f64],
    n_rows: usize,
    n_cols: usize,
    warm: bool,
) -> Result<(Vec<u32>, f64)> {
    let mut cols = Vec::new();
    let total = solve_warm_into(ws, cost, n_rows, n_cols, warm, &mut cols, false)?;
    Ok((cols, total))
}

/// As `solve_warm`; with `prechecked` the caller has already checked that every entry satisfies `|c| <= cost_bound(n_rows, n_cols)`.
pub(crate) fn solve_warm_into(
    ws: &mut Workspace,
    cost: &[f64],
    n_rows: usize,
    n_cols: usize,
    warm: bool,
    cols: &mut Vec<u32>,
    prechecked: bool,
) -> Result<f64> {
    if n_rows > n_cols {
        return Err(Error::InvalidCost(format!(
            "{n_rows} rows exceed {n_cols} columns"
        )));
    }
    let expected = n_rows
        .checked_mul(n_cols)
        .ok_or_else(|| Error::InvalidCost(format!("{n_rows} x {n_cols} matrix is too large")))?;
    if cost.len() != expected {
        return Err(Error::InvalidCost(format!(
            "expected {expected} entries, found {}",
            cost.len()
        )));
    }
    let bound = cost_bound(n_rows, n_cols);
    if !prechecked && !cost.iter().all(|c| c.abs() <= bound) {
        return Err(if cost.iter().any(|c| !c.is_finite()) {
            Error::InvalidCost("cost contains NaN or infinity".into())
        } else {
            Error::InvalidCost("cost entries are too large for the dual variables".into())
        });
    }

    let keep_v = warm && n_rows == n_cols && ws.v.len() == n_cols;
    ws.reset(n_rows, n_cols, keep_v);
    if keep_v {
        for (i, u) in ws.u.iter_mut().enumerate() {
            let row = &cost[i * n_cols..(i + 1) * n_cols];
            *u = row
                .iter()
                .zip(&ws.v)
                .map(|(c, v)| c - v)
                .fold(f64::INFINITY, f64::min);
        }
    }
    for start in 0..n_rows {
        let sink = shortest_augmenting_path(ws, cost, n_cols, start)?;
        augment(ws, sink, start);
    }

    let mut total = 0.0;
    cols.clear();
    cols.extend(ws.col_of_row.iter().enumerate().map(|(i, &j)| {
        total += cost[i * n_cols + j];
        j as u32
    }));
    if !total.is_finite() {
        return Err(Error::InvalidCost("total cost is not finite".into()));
    }
    Ok(total)
}

/// Largest absolute cost entry the dual variables can hold.
pub(crate) fn cost_bound(n_rows: usize, n_cols: usize) -> f64 {
    f64::MAX / (2.0 * (n_rows as f64 + n_cols as f64))
}

/// Smallest entry and its first position, or `None` when none is below infinity.
fn first_min(values: &[f64]) -> Option<(usize, f64)> {
    let smaller = |a: f64, b: f64| if b < a { b } else { a };
    let (chunks, rest) = values.as_chunks::<4>();
    let lanes = chunks.iter().fold([f64::INFINITY; 4], |m, c| {
        std::array::from_fn(|k| smaller(m[k], c[k]))
    });
    let min = lanes
        .iter()
        .chain(rest)
        .fold(f64::INFINITY, |m, &x| smaller(m, x));
    if min == f64::INFINITY {
        return None;
    }
    let at = values.iter().position(|&x| x == min)?;
    Some((at, values[at]))
}

/// Dijkstra step of the assignment: the cheapest alternating path from row `start` to a free column. Every pass runs over all columns so that it vectorizes; a visited column gets the dual -infinity, which keeps it from being improved, and an infinite distance, which keeps it from being chosen, until the end.
fn shortest_augmenting_path(
    ws: &mut Workspace,
    cost: &[f64],
    n_cols: usize,
    start: usize,
) -> Result<usize> {
    let Workspace {
        u,
        v,
        shortest,
        path,
        row_of_col,
        visited,
        ..
    } = ws;
    visited.clear();
    let (v, shortest, path) = (
        &mut v[..n_cols],
        &mut shortest[..n_cols],
        &mut path[..n_cols],
    );
    let offset = 0.0 - u[start];
    let row_cost = &cost[start * n_cols..(start + 1) * n_cols];
    for ((s, c), v) in shortest.iter_mut().zip(row_cost).zip(v.iter()) {
        *s = offset + c - v;
    }
    path.fill(start);
    let sink = loop {
        let Some((col, min_val)) = first_min(shortest) else {
            break None;
        };
        visited.push((col, min_val, v[col]));
        let row = row_of_col[col];
        if row == UNASSIGNED {
            break Some((col, min_val));
        }
        v[col] = f64::NEG_INFINITY;
        shortest[col] = f64::INFINITY;
        let offset = min_val - u[row];
        let row_cost = &cost[row * n_cols..(row + 1) * n_cols];
        for (((s, p), c), v) in shortest
            .iter_mut()
            .zip(path.iter_mut())
            .zip(row_cost)
            .zip(v.iter())
        {
            let reduced = offset + c - v;
            let better = reduced < *s;
            *s = if better { reduced } else { *s };
            *p = if better { row } else { *p };
        }
    };
    let Some((sink, min_val)) = sink else {
        for &(j, _, dual) in visited.iter() {
            v[j] = dual;
        }
        return Err(Error::InvalidCost("no free column is reachable".into()));
    };
    u[start] += min_val;
    for &(j, reached, dual) in visited.iter() {
        let delta = min_val - reached;
        if j != sink {
            u[row_of_col[j]] += delta;
        }
        v[j] = dual - delta;
    }
    Ok(sink)
}

fn augment(ws: &mut Workspace, sink: usize, start: usize) {
    let mut col = sink;
    loop {
        let row = ws.path[col];
        ws.row_of_col[col] = row;
        std::mem::swap(&mut ws.col_of_row[row], &mut col);
        if row == start {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn brute(cost: &[f64], nr: usize, nc: usize, row: usize, used: &mut Vec<bool>) -> f64 {
        if row == nr {
            return 0.0;
        }
        let mut best = f64::INFINITY;
        for j in 0..nc {
            if !used[j] {
                used[j] = true;
                best = best.min(cost[row * nc + j] + brute(cost, nr, nc, row + 1, used));
                used[j] = false;
            }
        }
        best
    }

    fn random_cost(rng: &mut rand_chacha::ChaCha8Rng, n: usize) -> Vec<f64> {
        (0..n).map(|_| rng.gen_range(-10.0..10.0)).collect()
    }

    fn check(cost: &[f64], nr: usize, nc: usize) {
        let (cols, total) = solve(cost, nr, nc).unwrap();
        let mut seen = vec![false; nc];
        let mut sum = 0.0;
        for (i, &c) in cols.iter().enumerate() {
            assert!(!seen[c as usize]);
            seen[c as usize] = true;
            sum += cost[i * nc + c as usize];
        }
        let expected = brute(cost, nr, nc, 0, &mut vec![false; nc]);
        assert!((total - expected).abs() < 1e-9, "{total} vs {expected}");
        assert!((sum - total).abs() < 1e-9);
    }

    #[test]
    fn matches_brute_force_square() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        for t in 0..200 {
            let n = t % 7 + 1;
            let cost = random_cost(&mut rng, n * n);
            check(&cost, n, n);
        }
    }

    #[test]
    fn matches_brute_force_rectangular() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(2);
        for &(nr, nc) in &[(2, 5), (3, 4), (4, 7)] {
            for _ in 0..20 {
                let cost = random_cost(&mut rng, nr * nc);
                check(&cost, nr, nc);
            }
        }
    }

    #[test]
    fn warm_solve_is_optimal() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        let mut ws = Workspace::default();
        let mut cold_ws = Workspace::default();
        for n in 1..=7usize {
            let mut cost = random_cost(&mut rng, n * n);
            for step in 0..300 {
                let scale = if step % 25 == 0 { 10.0 } else { 0.3 };
                for c in cost.iter_mut() {
                    *c += rng.gen_range(-scale..scale);
                }
                let (cols, total) = solve_warm(&mut ws, &cost, n, n, step > 0).unwrap();
                let (_, cold) = solve_with(&mut cold_ws, &cost, n, n).unwrap();
                let mut seen = vec![false; n];
                for &c in &cols {
                    assert!(!seen[c as usize]);
                    seen[c as usize] = true;
                }
                assert!((total - cold).abs() < 1e-9, "{total} vs {cold}");
                let expected = brute(&cost, n, n, 0, &mut vec![false; n]);
                assert!((total - expected).abs() < 1e-9, "{total} vs {expected}");
            }
        }
    }

    #[test]
    fn warm_flag_is_ignored_for_rectangular_costs() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(4);
        let mut ws = Workspace::default();
        for _ in 0..200 {
            let cost = random_cost(&mut rng, 3 * 5);
            let (_, total) = solve_warm(&mut ws, &cost, 3, 5, true).unwrap();
            let expected = brute(&cost, 3, 5, 0, &mut vec![false; 5]);
            assert!((total - expected).abs() < 1e-9, "{total} vs {expected}");
        }
    }

    #[test]
    fn ties_are_deterministic() {
        let cost = vec![0.0; 36];
        let first = solve(&cost, 6, 6).unwrap();
        for _ in 0..100 {
            assert_eq!(solve(&cost, 6, 6).unwrap(), first);
        }
    }

    #[test]
    fn rejects_costs_that_overflow_the_duals() {
        assert!(matches!(
            solve(&[1e308; 4], 2, 2),
            Err(Error::InvalidCost(_))
        ));
    }

    #[test]
    fn rejects_nan_cost() {
        let cost = [1.0, f64::NAN, 2.0, 3.0];
        assert!(matches!(solve(&cost, 2, 2), Err(Error::InvalidCost(_))));
    }

    #[test]
    fn rejects_more_rows_than_cols() {
        assert!(matches!(solve(&[0.0; 6], 3, 2), Err(Error::InvalidCost(_))));
    }
}
