use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;

use crate::blocks::groups::Groups;
use crate::{Error, Result};

/// Reference groups follow the first appearance of each label in `motif`; target groups come in the same order, followed by groups for target-only labels.
pub fn paired<L: Eq + Hash + Clone + Debug>(motif: &[L], target: &[L]) -> Result<(Groups, Groups)> {
    if motif.is_empty() || target.is_empty() {
        return Err(Error::Empty);
    }
    let mut slot: HashMap<&L, usize> = HashMap::new();
    let mut reference: Vec<Vec<u32>> = Vec::new();
    for (i, label) in motif.iter().enumerate() {
        let g = *slot.entry(label).or_insert_with(|| {
            reference.push(Vec::new());
            reference.len() - 1
        });
        reference[g].push(i as u32);
    }
    let n_labels = reference.len();
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); n_labels];
    for (j, label) in target.iter().enumerate() {
        let g = *slot.entry(label).or_insert_with(|| {
            members.push(Vec::new());
            members.len() - 1
        });
        members[g].push(j as u32);
    }
    for (g, group) in reference.iter().enumerate() {
        let available = members[g].len();
        if available == 0 {
            return Err(Error::InvalidGroups(format!(
                "motif label {:?} does not occur in the target",
                motif[group[0] as usize]
            )));
        }
        if group.len() > available {
            return Err(Error::InvalidGroups(format!(
                "motif has {} atoms with label {:?}, the target only {available}",
                group.len(),
                motif[group[0] as usize]
            )));
        }
    }
    Ok((
        Groups::new(reference, motif.len())?,
        Groups::new(members, target.len())?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn members(g: &Groups) -> Vec<Vec<u32>> {
        g.iter().map(|m| m.to_vec()).collect()
    }

    #[test]
    fn paired_orders_by_motif_first_appearance() {
        let (r, t) = paired(&["O", "H", "O"], &["H", "O", "H", "O", "O"]).unwrap();
        assert_eq!(members(&r), vec![vec![0, 2], vec![1]]);
        assert_eq!(members(&t), vec![vec![1, 3, 4], vec![0, 2]]);
    }

    #[test]
    fn paired_appends_target_only_labels() {
        let (r, t) = paired(&["B", "A"], &["C", "A", "D", "B", "C"]).unwrap();
        assert_eq!(members(&r), vec![vec![0], vec![1]]);
        assert_eq!(members(&t), vec![vec![3], vec![1], vec![0, 4], vec![2]]);
    }

    #[test]
    fn paired_rejects_absent_label_and_excess_atoms() {
        assert!(matches!(
            paired(&["O", "N"], &["O", "O", "H"]),
            Err(Error::InvalidGroups(_))
        ));
        assert!(matches!(
            paired(&["O", "O", "O"], &["O", "O", "H", "H"]),
            Err(Error::InvalidGroups(_))
        ));
    }
}
