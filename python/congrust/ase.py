"""Helpers for ASE ``Atoms`` objects."""

from __future__ import annotations

import numpy as np

from . import groups_from_labels

__all__ = ["common_inputs", "groups_by_element", "motif_inputs", "positions"]


def positions(atoms_or_list) -> np.ndarray:
    """Positions of one ``Atoms`` as ``(n, 3)`` or of a list of them as ``(m, n, 3)``."""
    if hasattr(atoms_or_list, "get_positions"):
        return np.asarray(atoms_or_list.get_positions(), dtype=np.float64)
    return np.stack([np.asarray(a.get_positions(), dtype=np.float64) for a in atoms_or_list])


def groups_by_element(atoms) -> list[np.ndarray]:
    """Index groups of atoms sharing a chemical symbol, ordered by first appearance."""
    return groups_from_labels(atoms.get_chemical_symbols())


def common_inputs(atoms):
    """`(positions, symbols, cell)` of an `Atoms` for `CommonSearch`; `cell` is `None` without periodicity."""
    return motif_inputs(atoms)


def motif_inputs(atoms):
    """`(positions, symbols, cell)` of an `Atoms` for `MotifSearch`; `cell` is `None` without periodicity."""
    pbc = np.asarray(atoms.get_pbc())
    if not pbc.any():
        cell = None
    elif pbc.all():
        cell = np.asarray(atoms.get_cell()[:], dtype=np.float64)
    else:
        raise ValueError("partially periodic structures are not supported")
    return (
        np.asarray(atoms.get_positions(), dtype=np.float64),
        list(atoms.get_chemical_symbols()),
        cell,
    )
