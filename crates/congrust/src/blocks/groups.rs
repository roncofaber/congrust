use std::collections::HashMap;
use std::hash::Hash;

use crate::blocks::assignment::{cost_bound, solve_warm_into, Workspace};
use crate::{Error, Point, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Groups {
    members: Vec<Vec<u32>>,
    n_atoms: usize,
}

impl Groups {
    pub fn new(members: Vec<Vec<u32>>, n_atoms: usize) -> Result<Groups> {
        let mut seen = vec![false; n_atoms];
        for (g, group) in members.iter().enumerate() {
            if group.is_empty() {
                return Err(Error::InvalidGroups(format!("group {g} is empty")));
            }
            for &i in group {
                let Some(slot) = seen.get_mut(i as usize) else {
                    return Err(Error::InvalidGroups(format!(
                        "index {i} out of range for {n_atoms} atoms"
                    )));
                };
                if *slot {
                    return Err(Error::InvalidGroups(format!("index {i} appears twice")));
                }
                *slot = true;
            }
        }
        if let Some(i) = seen.iter().position(|&s| !s) {
            return Err(Error::InvalidGroups(format!("index {i} is in no group")));
        }
        Ok(Groups { members, n_atoms })
    }

    pub fn single(n_atoms: usize) -> Groups {
        Groups {
            members: if n_atoms == 0 {
                Vec::new()
            } else {
                vec![(0..n_atoms as u32).collect()]
            },
            n_atoms,
        }
    }

    pub fn from_labels<T: Eq + Hash>(labels: &[T]) -> Groups {
        let mut slot: HashMap<&T, usize> = HashMap::new();
        let mut members: Vec<Vec<u32>> = Vec::new();
        for (i, label) in labels.iter().enumerate() {
            let g = *slot.entry(label).or_insert_with(|| {
                members.push(Vec::new());
                members.len() - 1
            });
            members[g].push(i as u32);
        }
        Groups {
            members,
            n_atoms: labels.len(),
        }
    }

    /// Whether both partition the same atoms into the same sets, irrespective of the order of groups and of atoms within them.
    pub fn same_partition(&self, other: &Groups) -> bool {
        let canonical = |g: &Groups| {
            let mut sets: Vec<Vec<u32>> = g
                .members
                .iter()
                .map(|m| {
                    let mut m = m.clone();
                    m.sort_unstable();
                    m
                })
                .collect();
            sets.sort();
            sets
        };
        self.n_atoms == other.n_atoms && canonical(self) == canonical(other)
    }

    pub fn n_atoms(&self) -> usize {
        self.n_atoms
    }

    pub fn iter(&self) -> impl Iterator<Item = &[u32]> {
        self.members.iter().map(|m| m.as_slice())
    }
}

pub fn assign_into(
    reference: &[Point],
    target: &[Point],
    groups: &Groups,
    ws: &mut Workspace,
    perm: &mut Vec<u32>,
    warm: bool,
) -> Result<f64> {
    assign_rect_into(reference, target, groups, groups, ws, perm, warm)
}

/// Assigns each reference group's atoms to distinct atoms of the target group at the same position; extra target groups and unmatched target atoms are left out. `perm[i]` is the target index of reference atom `i`. Warm starts only take effect for groups of equal size.
pub fn assign_rect_into(
    reference: &[Point],
    target: &[Point],
    reference_groups: &Groups,
    target_groups: &Groups,
    ws: &mut Workspace,
    perm: &mut Vec<u32>,
    warm: bool,
) -> Result<f64> {
    for (len, expected) in [
        (reference.len(), reference_groups.n_atoms()),
        (target.len(), target_groups.n_atoms()),
    ] {
        if len != expected {
            return Err(Error::ShapeMismatch {
                expected,
                found: len,
            });
        }
    }
    let n_reference = reference_groups.iter().count();
    let n_target = target_groups.iter().count();
    if n_reference > n_target {
        return Err(Error::InvalidGroups(format!(
            "the reference has {n_reference} groups but the target only {n_target}"
        )));
    }
    perm.clear();
    perm.resize(reference.len(), 0);
    let mut total = 0.0;
    let mut cost = std::mem::take(&mut ws.cost);
    ws.ensure_groups(n_reference);
    for (g, (rows, cols)) in reference_groups
        .iter()
        .zip(target_groups.iter())
        .enumerate()
    {
        cost.clear();
        let bound = cost_bound(rows.len(), cols.len());
        let mut in_bounds = true;
        for &i in rows {
            let r = reference[i as usize];
            for &j in cols {
                let t = target[j as usize];
                let (dx, dy, dz) = (r[0] - t[0], r[1] - t[1], r[2] - t[2]);
                let c = dx * dx + dy * dy + dz * dz;
                in_bounds &= c.abs() <= bound;
                cost.push(c);
            }
        }
        ws.swap_duals(g);
        let mut chosen = std::mem::take(&mut ws.chosen);
        let solved = solve_warm_into(
            ws,
            &cost,
            rows.len(),
            cols.len(),
            warm,
            &mut chosen,
            in_bounds,
        );
        ws.swap_duals(g);
        if let Ok(group_total) = solved {
            for (a, &c) in chosen.iter().enumerate() {
                perm[rows[a] as usize] = cols[c as usize];
            }
            total += group_total;
        }
        ws.chosen = chosen;
        if let Err(e) = solved {
            ws.cost = cost;
            return Err(e);
        }
    }
    ws.cost = cost;
    Ok(total)
}

#[cfg(test)]
pub fn assign(
    reference: &[Point],
    target: &[Point],
    groups: &Groups,
    ws: &mut Workspace,
) -> Result<(crate::Permutation, f64)> {
    let mut perm = Vec::new();
    let total = assign_into(reference, target, groups, ws, &mut perm, false)?;
    Ok((crate::Permutation(perm), total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_reject_missing_duplicate_out_of_range_and_empty() {
        let cases = [
            vec![vec![0, 1]],
            vec![vec![0, 1], vec![1, 2]],
            vec![vec![0, 1], vec![2, 3]],
            vec![vec![0, 1, 2], vec![]],
        ];
        for members in cases {
            assert!(matches!(
                Groups::new(members, 3),
                Err(Error::InvalidGroups(_))
            ));
        }
    }

    #[test]
    fn assign_rect_rejects_missing_target_groups() {
        let points = [[0.0; 3], [1.0, 0.0, 0.0]];
        let reference = Groups::new(vec![vec![0], vec![1]], 2).unwrap();
        let target = Groups::single(2);
        let mut perm = Vec::new();
        let result = assign_rect_into(
            &points,
            &points,
            &reference,
            &target,
            &mut Workspace::default(),
            &mut perm,
            false,
        );
        assert!(matches!(result, Err(Error::InvalidGroups(_))));
    }

    #[test]
    fn group_assign_never_crosses_groups() {
        let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
        let target = [[1.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let groups = Groups::new(vec![vec![0, 1], vec![2]], 3).unwrap();
        let mut ws = Workspace::default();
        let (perm, _) = assign(&reference, &target, &groups, &mut ws).unwrap();
        assert!(perm.0[0] < 2 && perm.0[1] < 2);
        assert_eq!(perm.0[2], 2);
    }

    #[test]
    fn from_labels_orders_by_first_appearance() {
        let g = Groups::from_labels(&["O", "C", "O", "H", "C"]);
        let members: Vec<Vec<u32>> = g.iter().map(|m| m.to_vec()).collect();
        assert_eq!(members, vec![vec![0, 2], vec![1, 4], vec![3]]);
    }
}
