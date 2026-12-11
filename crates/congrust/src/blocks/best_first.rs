use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::Result;

/// A search space for [`search`]. Bounds are on the squared distance; the incumbent is a distance.
///
/// Call order: `enter` always comes first for a cell. A root gets `evaluate_upper` and then `lower_bound`, so its upper bound is already in the incumbent when the bound prunes. A child gets `lower_bound` and then `evaluate_upper` only when the bound survives, so the incumbent a bound is compared with is the one before that cell's own evaluation.
pub trait Space {
    type Cell: Copy;

    /// The root cells with their domain index; domains order ties.
    fn roots(&self) -> Vec<(u8, Self::Cell)>;

    /// The child cells of `cell` worth visiting, in a deterministic order.
    fn children(&self, cell: &Self::Cell) -> Vec<Self::Cell>;

    /// Prepares any per-cell state that `lower_bound` and `evaluate_upper` read.
    fn enter(&mut self, domain: u8, cell: &Self::Cell);

    /// Lower bound of `cell`, or `None` when it cannot hold anything better than the incumbent.
    fn lower_bound(&mut self, cell: &Self::Cell) -> Result<Option<f64>>;

    /// Evaluates a feasible point of `cell` and keeps it when it beats the incumbent.
    fn evaluate_upper(&mut self, domain: u8, cell: &Self::Cell) -> Result<()>;

    /// Distance of the incumbent, infinite while there is none.
    fn incumbent_distance(&self) -> f64;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    /// Cell bounds computed, roots included.
    pub computed: usize,
    /// Smallest bound among the open cells, if any remain; zero when the budget ran out before every root was bounded.
    pub open_bound: Option<f64>,
    /// False when the search stopped on `max_cells` with cells left to examine.
    pub completed: bool,
}

/// The proven lower bound on the distance and whether it is within `tolerance` of `distance`; with `strict` an uncertified search is `Error::Incomplete`.
pub fn certify(
    outcome: &Outcome,
    distance: f64,
    tolerance: f64,
    strict: bool,
) -> Result<(f64, bool)> {
    let open = outcome.open_bound.map_or(distance, |lb| lb.max(0.0).sqrt());
    let lower = open.min(distance);
    let gap = distance - lower;
    let certified = gap <= tolerance;
    if !certified && strict {
        return Err(crate::Error::Incomplete(format!(
            "branch and bound stopped after {} cube bounds with distance {distance:.6e} and lower bound {lower:.6e}; the gap {gap:.3e} exceeds the tolerance {tolerance:.3e}, raise max_cubes or relax abs_tol and rel_tol",
            outcome.computed
        )));
    }
    Ok((lower, certified))
}

#[derive(Debug, Clone, Copy)]
struct Open<C> {
    lb: f64,
    domain: u8,
    depth: u32,
    seq: u64,
    cell: C,
}

impl<C> Open<C> {
    fn key(&self) -> (u8, u32, u64) {
        (self.domain, self.depth, self.seq)
    }
}

impl<C> PartialEq for Open<C> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<C> Eq for Open<C> {}

impl<C> PartialOrd for Open<C> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<C> Ord for Open<C> {
    /// Reversed, so that the max-heap pops the smallest bound; ties by domain, depth, then insertion order.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .lb
            .total_cmp(&self.lb)
            .then_with(|| other.key().cmp(&self.key()))
    }
}

/// Best-first search that stops when the smallest open bound is within `tolerance(distance)` of the incumbent distance or after `max_cells` bounds, roots included.
pub fn search<S: Space>(
    space: &mut S,
    tolerance: impl Fn(f64) -> f64,
    max_cells: usize,
) -> Result<Outcome> {
    let mut heap: BinaryHeap<Open<S::Cell>> = BinaryHeap::new();
    let mut seq = 0u64;
    let mut computed = 0usize;
    for (domain, cell) in space.roots() {
        if computed >= max_cells {
            return Ok(Outcome {
                computed,
                open_bound: Some(0.0),
                completed: false,
            });
        }
        space.enter(domain, &cell);
        space.evaluate_upper(domain, &cell)?;
        computed += 1;
        if let Some(lb) = space.lower_bound(&cell)? {
            heap.push(Open {
                lb,
                domain,
                depth: 0,
                seq,
                cell,
            });
            seq += 1;
        }
    }

    let mut completed = true;
    while let Some(&top) = heap.peek() {
        let distance = space.incumbent_distance();
        if top.lb.max(0.0).sqrt() >= distance - tolerance(distance) {
            break;
        }
        if computed >= max_cells {
            completed = false;
            break;
        }
        heap.pop();
        let mut stopped = false;
        for child in space.children(&top.cell) {
            if computed >= max_cells {
                stopped = true;
                break;
            }
            computed += 1;
            space.enter(top.domain, &child);
            let Some(lb) = space.lower_bound(&child)? else {
                continue;
            };
            space.evaluate_upper(top.domain, &child)?;
            heap.push(Open {
                lb: lb.max(top.lb),
                domain: top.domain,
                depth: top.depth + 1,
                seq,
                cell: child,
            });
            seq += 1;
        }
        if stopped {
            heap.push(top);
            completed = false;
            break;
        }
    }
    Ok(Outcome {
        computed,
        open_bound: heap.peek().map(|top| top.lb),
        completed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Interval {
        target: f64,
        roots: u8,
        best: Option<(f64, f64)>,
    }

    impl Interval {
        fn value(&self, x: f64) -> f64 {
            (x - self.target).powi(2) + 0.25
        }
    }

    impl Space for Interval {
        type Cell = (f64, f64);

        fn roots(&self) -> Vec<(u8, (f64, f64))> {
            let width = 2.0 / f64::from(self.roots);
            let edge = |d: u8| -1.0 + width * f64::from(d);
            (0..self.roots)
                .map(|d| (d, (edge(d), edge(d + 1))))
                .collect()
        }

        fn children(&self, &(lo, hi): &(f64, f64)) -> Vec<(f64, f64)> {
            let mid = 0.5 * (lo + hi);
            vec![(lo, mid), (mid, hi)]
        }

        fn enter(&mut self, _: u8, _: &(f64, f64)) {}

        fn lower_bound(&mut self, &(lo, hi): &(f64, f64)) -> Result<Option<f64>> {
            let gap = (lo - self.target).max(self.target - hi).max(0.0);
            let lb = gap * gap + 0.25;
            Ok(match self.best {
                Some((_, v)) if lb > v * v => None,
                _ => Some(lb),
            })
        }

        fn evaluate_upper(&mut self, _: u8, &(lo, hi): &(f64, f64)) -> Result<()> {
            let x = 0.5 * (lo + hi);
            let v = self.value(x).sqrt();
            if self.best.is_none_or(|(_, b)| v < b) {
                self.best = Some((x, v));
            }
            Ok(())
        }

        fn incumbent_distance(&self) -> f64 {
            self.best.map_or(f64::INFINITY, |(_, v)| v)
        }
    }

    #[test]
    fn interval_search_finds_the_minimum_and_certifies() {
        let mut space = Interval {
            target: 0.3137,
            roots: 1,
            best: None,
        };
        let out = search(&mut space, |d| 1e-6 + 1e-6 * d, 100_000).unwrap();
        let (x, v) = space.best.unwrap();
        assert!(out.completed);
        assert!((x - 0.3137).abs() < 1e-2, "x = {x}");
        assert!((v - 0.5).abs() < 1e-5);
        assert!(out.open_bound.is_none_or(|b| b.sqrt() <= v));
    }

    #[test]
    fn budget_stop_between_two_children_keeps_the_parent_open() {
        let mut space = Interval {
            target: 0.3137,
            roots: 1,
            best: None,
        };
        let out = search(&mut space, |_| 0.0, 2).unwrap();
        assert!(!out.completed);
        assert_eq!(out.computed, 2);
        assert_eq!(out.open_bound, Some(0.25));
    }

    #[test]
    fn budget_counts_the_root_cells() {
        let mut space = Interval {
            target: 0.3137,
            roots: 2,
            best: None,
        };
        let out = search(&mut space, |_| 0.0, 1).unwrap();
        assert!(!out.completed);
        assert_eq!(out.computed, 1);
        assert_eq!(out.open_bound, Some(0.0));
    }

    #[test]
    fn interval_search_reports_a_budget_stop() {
        let mut space = Interval {
            target: 0.3137,
            roots: 1,
            best: None,
        };
        let out = search(&mut space, |_| 0.0, 3).unwrap();
        assert!(!out.completed);
        assert!(out.computed <= 3);
        assert!(out.open_bound.is_some());
    }
}
