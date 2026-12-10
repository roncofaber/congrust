# Methods

The [method table](../README.md#methods) lists every method and the papers it builds on.

## Certificates and periodic cost

`BranchBoundAlign` and `PeriodicAlign(method="branch_bound")` set `certified` when the distance is within `abs_tol + rel_tol * distance` of the global minimum; when the `max_cubes` budget runs out first the gap stays visible, or `strict=True` raises. Branch and bound suits small clusters; periodic branch and bound costs about 1 s per pair at 64 atoms and 19 s at 256. The `fourier` periodic method is fast but heuristic and can miss the global optimum on unrelated configurations. Known limits are in the [roadmap](../ROADMAP.md).

## Finding a motif in a larger structure

`congrust.MotifSearch` finds a smaller structure inside a larger one, a cluster or a periodic box, pairing atoms by element label:

```python
search = congrust.MotifSearch()
match = search.align(motif, box)   # best occurrence; each is a Structure, the box carrying its cell
matches = search.find_all(motif, box, max_rmsd=0.2)
many = search.align_many(motif, structures)
moved = match.matched_positions(box)   # matched atoms, unwrapped and aligned onto the motif
```

Whichever structure is smaller is the motif and `swapped` records that the larger one came first. `permutation` gives the matched atom of the larger structure for each motif atom and `unmatched` the rest; `images` holds the lattice shifts of a periodic match. A cell is a 3x3 array of lattice rows or a length-3 diagonal on the `Structure`.

Candidates are scored within 1.2 times the motif's radius around its central atom and, when `cutoff_factor` (default 1.5) is larger, again within that factor, keeping the better fit, so a motif atom displaced outward by up to about that factor is still found without worsening tight matches; raise it for motifs that are strongly distorted in the target.

## Largest common part of two structures

`congrust.CommonSearch(tolerance)` finds the largest set of same-label atom pairs that one rigid motion brings within `tolerance`, when each structure has atoms the other lacks:

```python
search = congrust.CommonSearch(0.3)                    # method="frames" (default) or "exact"
common = search.align(a, b)                             # None below min_matched pairs
many = search.align_many(a, structures)
moved = common.apply(b)                                # b moved onto a
```

`pairs_a` and `pairs_b` give the matched atoms and `unmatched_a` and `unmatched_b` the rest; every pair is within `tolerance` after the motion and `rmsd` is taken over the matched pairs. The frames method also handles a periodic cell (of the larger structure, `b` when equal) and returns the best match it finds; `periodic` of the result is `'a'` or `'b'` and names the structure that `images` unwrap (the larger one). `method="exact"` searches a consistency graph, reports a proven `upper_bound` (`certified` when the match reaches it) and does not support a cell; when it reaches `max_nodes` or `max_expansions` it returns the frames result with `exact_completed=False`, or raises with `strict=True`.
