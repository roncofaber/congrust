# Methods

The [method table](../README.md#methods) lists every method and the papers it builds on.

## Choosing a method

`congrust.align` without a method runs `BestOf([SphericalAlign(), FrameAlign()])`. `SphericalAlign` is the general global search but can miss exact copies in tiny or highly symmetric structures; `FrameAlign` recovers exact or nearly exact copies cheaply and is weaker on thermally distorted structures, so the two complement each other. `IterativeAlign` refines principal-axis starts only. `BranchBoundAlign` proves its result and suits small clusters. Structures with a cell use `PeriodicAlign()`, whose default `fourier` method is fast but heuristic; `method="branch_bound"` certifies.

## Certificates

`BranchBoundAlign` and `PeriodicAlign(method="branch_bound")` return a proven `lower_bound` on the distance of the best alignment and set `certified` when `distance - lower_bound <= abs_tol + rel_tol * distance`. With the defaults (`abs_tol=1e-6`, `rel_tol=1e-2`) a certified distance is within 1% of the global minimum; lower `rel_tol` for a tighter proof. When the `max_cubes` budget runs out first, the best alignment found is returned with `certified=False` and the remaining gap is `distance - lower_bound`; `strict=True` raises instead. The bound covers only what was searched: mirror images need `invert=True` and lattice symmetries `symmetries=True`.

## Cost

Branch and bound suits small clusters; periodic branch and bound costs about 1 s per pair at 64 atoms and 19 s at 256. The `fourier` periodic method is fast but heuristic and can miss the global optimum on unrelated configurations. Known limits are in the [roadmap](../ROADMAP.md).

## Speed

The figures compare with the defaults `k_ref=4` and `n_frames=8`, with `cutoff_factor=1.2` for `FrameAlign` and 1.5 for `MotifSearch`. `FrameAlign` spends its time scoring frame candidates, so `max_iter` does not change it. `n_frames=1` is 1.4-6 times faster and still finds exact copies, at a loss on distorted structures. A lower `k_ref` or `cutoff_factor` is not always faster: a `k_ref` whose nearest atoms hold too few conditioned pairs also runs the extended basis search (see [Frame basis](#frame-basis)). For `MotifSearch`, `k_ref=2` is 2-4.5 times faster and finds noisy motifs less often (9-atom motifs of a Lennard-Jones cluster with noise 0.05: 2% against 6%). `k_ref=2, cutoff_factor=1.2, n_frames=1` is 6-15 times faster and finds the same matches on undistorted motifs, but gives up the wide pass and fits thermally distorted Li solvation shells with a 24-26% higher mean RMSD.

## Finding a motif in a larger structure

`congrust.MotifSearch` finds a smaller structure inside a larger one, a cluster or a periodic box, pairing atoms by label:

```python
search = congrust.MotifSearch()
match = search.align(motif, box)   # best occurrence; each is a Structure, the box carrying its cell
matches = search.find_all(motif, box, max_rmsd=0.2)
many = search.align_many(motif, structures)
moved = match.matched_positions(box)   # matched atoms, unwrapped and aligned onto the motif
```

Whichever structure is smaller is the motif and `swapped` records that the larger one came first. `permutation` gives the matched atom of the larger structure for each motif atom and `unmatched` the rest; `images` holds the lattice shifts of a periodic match.

Candidates are scored within `min(cutoff_factor, 1.2)` times the motif's radius around its central atom and, when `cutoff_factor` (default 1.5) is larger, again within that factor, keeping the better fit, so a motif atom displaced outward by up to about that factor is still found. `align` and `align_many` are never worse than the 1.2 pass alone when it has a candidate; `find_all` pools the results of both passes and the match `align` returns before its overlap filter, so its best result is never worse than `align`'s by more than 1e-9 max(d, 1), and a match repeating the pairing of one from an earlier stage (another center, the other pass or basis, or `align`'s) replaces it only when lower by that margin (a copy in another periodic image can be); when only the wide pass has a candidate its result replaces the principal-axes fallback and `strict` does not raise. Raise `cutoff_factor` for motifs that are strongly distorted in the target.

The central atom is the motif atom nearest its centroid; `centers=[i, j, ...]` runs the search from each listed motif atom instead (indices refer to the motif, whichever order the structures are passed), which finds motifs whose central atom is itself displaced in the target, at a cost that grows with the number of centers.

## Largest common part of two structures

`congrust.CommonSearch(tolerance)` finds the largest set of same-label atom pairs that one rigid motion brings within `tolerance`, when each structure has atoms the other lacks:

```python
search = congrust.CommonSearch(0.3)                    # method="frames" (default) or "exact"
common = search.align(a, b)                             # None below min_matched pairs
many = search.align_many(a, structures)
moved = common.apply(b)                                # b moved onto a
```

`pairs_a` and `pairs_b` give the matched atoms and `unmatched_a` and `unmatched_b` the rest; every pair is within `tolerance` after the motion and `rmsd` is taken over the matched pairs. The frames method also handles a periodic cell (of the larger structure, `b` when equal) and returns the best match it finds; `periodic` of the result is `'a'` or `'b'` and names the structure that `images` unwrap (the larger one). `method="exact"` searches a consistency graph, reports a proven `upper_bound` (`certified` when the match reaches it) and does not support a cell; when it reaches `max_nodes` or `max_expansions` it returns the frames result with `exact_completed=False`, or raises with `strict=True`.

## Frame basis

`FrameAlign`, `MotifSearch` and `CommonSearch` build candidate rotations from frames of a few atoms near a center. This section states which atoms form the basis and when a wider one is searched; it is not needed to use the methods.

`FrameAlign` builds a frame from an ordered pair of reference atoms with positions u and v from the centroid: the first axis along u, the second along the part of v perpendicular to u, the third their cross product. The pairs come from the basis, the `k_ref` atoms nearest the centroid (equal distances ordered by index). A pair is conditioned when the sine of its angle at the centroid is at least 0.5 (an angle of 30 to 150 degrees). When the basis holds fewer than min(3, k_ref (k_ref - 1) / 2) conditioned pairs, an extended basis adds the next nearest atoms one at a time until it holds them; when no number of atoms reaches that count, as in a linear structure, there is none. The extended basis runs a second search of its own (target atoms within `cutoff_factor` times its largest radius, its best `n_frames` candidates refined), and its result replaces that of the `k_ref` basis only when its distance d is lower than the other's d0 by more than 1e-9 max(d0, 1), so `align` and `align_many` are never worse than the `k_ref` basis alone when it gives a candidate; without an extended basis nothing changes. When the `k_ref` basis gives none and the extended one does, the extended result is used and `strict` does not raise; the principal-axes fallback, or the `strict` error, applies when neither does.

`MotifSearch` applies the same rule around its central atom; when the `k_ref` basis holds no pair that defines a frame and there is no extended basis (its atoms collinear with the central atom, the farther ones bent from that line by less than 30 degrees), the extended basis is instead the nearest atoms up to the first that defines a frame with a nearer one; when only that basis gives a candidate and `strict` is off, the principal-axes fallback is also run and replaces its result when lower by the 1e-9 max(d, 1) margin. `find_all` pools the extended search's matches with the others, where a repeat of an earlier match replaces it only when lower by that margin.

`CommonSearch` applies it around each center after its own fallback or `strict` check, and takes the extended result when it has more pairs, or as many at a distance lower by that margin; the extended search counts towards `max_work` and stops at the limit without flagging the result. When the `k_ref` atoms of a `CommonSearch` center hold no frame and the basis is widened to the first atom that defines one, a separate pass after the extended one maps the farthest of the `k_ref` atoms onto target atoms at that distance; its result replaces the other only when it has more pairs, or as many at a distance lower by the same margin. When no other frame candidate exists and this pass has one, its result is used and `strict` does not raise; without `strict` the translation-only fallback also runs and replaces it on the same terms. The pass counts towards `max_work` like the extended search. The refinement returns the widest set of pairs it assigned within the tolerance, under the start motion of a frame candidate or along the way, fitted by least squares when that keeps every pair within the tolerance, so a refit that pushes pairs beyond the tolerance does not shrink the result. Two pairs, or pairs on a line to within 1e-3 of its length, leave the turn about that line to the start motion, and only the direction and position are fitted. When the least-squares fit of a set of pairs, including the set assigned within twice the tolerance, loses some of them, a bounded number of refits that weight each pair by its deviation under the previous fit (iteratively reweighted least squares towards the smallest largest deviation) are tried, and one is kept only when it holds more pairs within the tolerance. The exact search prunes by the counts before these refits; when no clique reached the best count without them, it also runs the frames search and takes that result when it has more pairs, or as many at a lower distance.
