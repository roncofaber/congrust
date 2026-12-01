use std::collections::HashMap;
use std::hash::Hash;

use crate::blocks::assignment::{solve_warm, Workspace};
use crate::{Error, Permutation, Point, Result};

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

pub fn assign(
    reference: &[Point],
    target: &[Point],
    groups: &Groups,
    ws: &mut Workspace,
) -> Result<(Permutation, f64)> {
    let mut perm = Vec::new();
    let total = assign_into(reference, target, groups, ws, &mut perm, false)?;
    Ok((Permutation(perm), total))
}

pub fn assign_into(
    reference: &[Point],
    target: &[Point],
    groups: &Groups,
    ws: &mut Workspace,
    perm: &mut Vec<u32>,
    warm: bool,
) -> Result<f64> {
    for len in [reference.len(), target.len()] {
        if len != groups.n_atoms() {
            return Err(Error::ShapeMismatch {
                expected: groups.n_atoms(),
                found: len,
            });
        }
    }
    perm.clear();
    perm.resize(groups.n_atoms(), 0);
    let mut total = 0.0;
    let mut cost = std::mem::take(&mut ws.cost);
    ws.ensure_groups(groups.iter().count());
    for (g, members) in groups.iter().enumerate() {
        let k = members.len();
        cost.clear();
        for &i in members {
            let r = reference[i as usize];
            for &j in members {
                let t = target[j as usize];
                cost.push((0..3).map(|c| (r[c] - t[c]).powi(2)).sum::<f64>());
            }
        }
        ws.swap_duals(g);
        let solved = solve_warm(ws, &cost, k, k, warm);
        ws.swap_duals(g);
        let (cols, group_total) = solved?;
        for (a, &c) in cols.iter().enumerate() {
            perm[members[a] as usize] = members[c as usize];
        }
        total += group_total;
    }
    ws.cost = cost;
    Ok(total)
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
