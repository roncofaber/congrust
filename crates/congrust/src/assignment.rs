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
    col_done: Vec<bool>,
    row_done: Vec<bool>,
    visited_cols: Vec<usize>,
    pub(crate) cost: Vec<f64>,
}

impl Workspace {
    fn reset(&mut self, n_rows: usize, n_cols: usize) {
        self.u.clear();
        self.u.resize(n_rows, 0.0);
        self.v.clear();
        self.v.resize(n_cols, 0.0);
        self.shortest.clear();
        self.shortest.resize(n_cols, f64::INFINITY);
        self.path.clear();
        self.path.resize(n_cols, UNASSIGNED);
        self.row_of_col.clear();
        self.row_of_col.resize(n_cols, UNASSIGNED);
        self.col_of_row.clear();
        self.col_of_row.resize(n_rows, UNASSIGNED);
        self.col_done.clear();
        self.col_done.resize(n_cols, false);
        self.row_done.clear();
        self.row_done.resize(n_rows, false);
        self.visited_cols.clear();
    }
}

pub fn solve(cost: &[f64], n_rows: usize, n_cols: usize) -> Result<(Vec<u32>, f64)> {
    solve_with(&mut Workspace::default(), cost, n_rows, n_cols)
}

pub fn solve_with(
    ws: &mut Workspace,
    cost: &[f64],
    n_rows: usize,
    n_cols: usize,
) -> Result<(Vec<u32>, f64)> {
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
    if cost.iter().any(|c| !c.is_finite()) {
        return Err(Error::InvalidCost("cost contains NaN or infinity".into()));
    }

    ws.reset(n_rows, n_cols);
    for start in 0..n_rows {
        let sink = shortest_augmenting_path(ws, cost, n_cols, start)?;
        augment(ws, sink, start);
    }

    let mut total = 0.0;
    let cols = ws
        .col_of_row
        .iter()
        .enumerate()
        .map(|(i, &j)| {
            total += cost[i * n_cols + j];
            j as u32
        })
        .collect();
    Ok((cols, total))
}

fn shortest_augmenting_path(
    ws: &mut Workspace,
    cost: &[f64],
    n_cols: usize,
    start: usize,
) -> Result<usize> {
    ws.shortest.fill(f64::INFINITY);
    ws.col_done.fill(false);
    ws.row_done.fill(false);
    ws.visited_cols.clear();

    let mut min_val = 0.0;
    let mut row = start;
    loop {
        ws.row_done[row] = true;
        let base = row * n_cols;
        let offset = min_val - ws.u[row];
        let mut best_col = UNASSIGNED;
        let mut best_val = f64::INFINITY;
        for j in 0..n_cols {
            if ws.col_done[j] {
                continue;
            }
            let reduced = offset + cost[base + j] - ws.v[j];
            if reduced < ws.shortest[j] {
                ws.shortest[j] = reduced;
                ws.path[j] = row;
            }
            if ws.shortest[j] < best_val {
                best_val = ws.shortest[j];
                best_col = j;
            }
        }
        if best_col == UNASSIGNED {
            return Err(Error::InvalidCost("no free column is reachable".into()));
        }
        min_val = best_val;
        ws.col_done[best_col] = true;
        ws.visited_cols.push(best_col);
        if ws.row_of_col[best_col] == UNASSIGNED {
            ws.u[start] += min_val;
            for &j in &ws.visited_cols {
                let delta = min_val - ws.shortest[j];
                if j != best_col {
                    ws.u[ws.row_of_col[j]] += delta;
                }
                ws.v[j] -= delta;
            }
            return Ok(best_col);
        }
        row = ws.row_of_col[best_col];
    }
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
    fn ties_are_deterministic() {
        let cost = vec![0.0; 36];
        let first = solve(&cost, 6, 6).unwrap();
        for _ in 0..100 {
            assert_eq!(solve(&cost, 6, 6).unwrap(), first);
        }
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
