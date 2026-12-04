use crate::Result;

/// Undirected graph on `0..n` with bitset adjacency rows.
#[derive(Debug, Clone)]
pub struct Graph {
    n: usize,
    words: usize,
    adjacency: Vec<u64>,
}

impl Graph {
    pub fn new(n: usize) -> Graph {
        let words = n.div_ceil(64);
        Graph {
            n,
            words,
            adjacency: vec![0; n * words],
        }
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Adds the edge `u - v`; loops are ignored.
    pub fn add_edge(&mut self, u: usize, v: usize) {
        if u == v {
            return;
        }
        self.adjacency[u * self.words + v / 64] |= 1 << (v % 64);
        self.adjacency[v * self.words + u / 64] |= 1 << (u % 64);
    }

    pub fn has_edge(&self, u: usize, v: usize) -> bool {
        self.adjacency[u * self.words + v / 64] >> (v % 64) & 1 == 1
    }

    pub fn degree(&self, u: usize) -> usize {
        self.adjacency[u * self.words..(u + 1) * self.words]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }
}

/// What the caller wants after seeing a clique.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Prune {
    /// Nothing to prune.
    #[cfg(test)]
    Keep,
    /// From now on only cliques larger than this many vertices are of interest.
    AtMost(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchOutcome {
    /// Every clique larger than the bound was reached. `largest` is the size of the largest clique visited, 0 when none was.
    Complete { largest: usize },
    /// The expansion budget ran out first.
    Incomplete,
}

struct Search<'a, F> {
    words: usize,
    adjacency: Vec<u64>,
    original: Vec<usize>,
    visit: &'a mut F,
    bound: usize,
    largest: usize,
    expansions: usize,
    max_expansions: usize,
    visit_cost: usize,
    stopped: bool,
    clique: Vec<usize>,
}

/// Visits cliques larger than `bound`, not in size order, by branch and bound with greedy colouring bounds. Every maximal clique larger than the bound is visited at least once, as a sorted slice of vertices, and some non-maximal ones may be too. Vertices are tried from the end of the colouring order, so large cliques tend to come first; `visit` can raise the bound with `Prune::AtMost`, which cuts every branch that cannot beat it. The vertex order (degree descending, then index) makes the visiting order deterministic. The budget `max_expansions` is spent one unit per branch node expanded and `visit_cost` units per clique passed to `visit`, so callers whose visits are expensive bound their work too.
pub fn search_cliques<F>(
    graph: &Graph,
    bound: usize,
    max_expansions: usize,
    visit_cost: usize,
    mut visit: F,
) -> Result<SearchOutcome>
where
    F: FnMut(&[usize]) -> Result<Prune>,
{
    let n = graph.n;
    let words = graph.words;
    let mut original: Vec<usize> = (0..n).collect();
    original.sort_by_key(|&v| (std::cmp::Reverse(graph.degree(v)), v));
    let mut rank = vec![0usize; n];
    for (new, &old) in original.iter().enumerate() {
        rank[old] = new;
    }
    let mut adjacency = vec![0u64; n * words];
    for (new, &old) in original.iter().enumerate() {
        for (other, &r) in rank.iter().enumerate() {
            if graph.has_edge(old, other) {
                adjacency[new * words + r / 64] |= 1 << (r % 64);
            }
        }
    }
    let mut search = Search {
        words,
        adjacency,
        original,
        visit: &mut visit,
        bound,
        largest: 0,
        expansions: 0,
        max_expansions,
        visit_cost,
        stopped: false,
        clique: Vec::new(),
    };
    let mut all = vec![0u64; words];
    for v in 0..n {
        all[v / 64] |= 1 << (v % 64);
    }
    search.expand(all)?;
    Ok(if search.stopped {
        SearchOutcome::Incomplete
    } else {
        SearchOutcome::Complete {
            largest: search.largest,
        }
    })
}

fn first_bit(set: &[u64]) -> Option<usize> {
    set.iter()
        .position(|&w| w != 0)
        .map(|k| k * 64 + set[k].trailing_zeros() as usize)
}

impl<F: FnMut(&[usize]) -> Result<Prune>> Search<'_, F> {
    fn row(&self, v: usize) -> &[u64] {
        &self.adjacency[v * self.words..(v + 1) * self.words]
    }

    /// Greedy sequential colouring of `p`; returns the vertices of the colour classes that can still beat the bound, with their colours, in ascending colour order.
    fn colour_sort(&self, p: &[u64]) -> (Vec<usize>, Vec<usize>) {
        let size = self.clique.len();
        let mut uncoloured = p.to_vec();
        let (mut vertices, mut colours) = (Vec::new(), Vec::new());
        let mut colour = 0;
        while uncoloured.iter().any(|&w| w != 0) {
            colour += 1;
            let mut class = uncoloured.clone();
            while let Some(v) = first_bit(&class) {
                class[v / 64] &= !(1 << (v % 64));
                uncoloured[v / 64] &= !(1 << (v % 64));
                for (c, a) in class.iter_mut().zip(self.row(v)) {
                    *c &= !a;
                }
                if size + colour > self.bound {
                    vertices.push(v);
                    colours.push(colour);
                }
            }
        }
        (vertices, colours)
    }

    fn expand(&mut self, mut p: Vec<u64>) -> Result<()> {
        self.expansions += 1;
        if self.expansions > self.max_expansions {
            self.stopped = true;
            return Ok(());
        }
        let (vertices, colours) = self.colour_sort(&p);
        for k in (0..vertices.len()).rev() {
            if self.clique.len() + colours[k] <= self.bound {
                return Ok(());
            }
            let v = vertices[k];
            self.clique.push(v);
            let next: Vec<u64> = p.iter().zip(self.row(v)).map(|(a, b)| a & b).collect();
            if next.iter().all(|&w| w == 0) {
                self.leaf()?;
            } else {
                self.expand(next)?;
            }
            self.clique.pop();
            if self.stopped {
                return Ok(());
            }
            p[v / 64] &= !(1 << (v % 64));
        }
        Ok(())
    }

    fn leaf(&mut self) -> Result<()> {
        let size = self.clique.len();
        if size <= self.bound {
            return Ok(());
        }
        self.largest = self.largest.max(size);
        let mut vertices: Vec<usize> = self.clique.iter().map(|&v| self.original[v]).collect();
        vertices.sort_unstable();
        match (self.visit)(&vertices)? {
            Prune::AtMost(b) => self.bound = self.bound.max(b),
            #[cfg(test)]
            Prune::Keep => {}
        }
        self.expansions = self.expansions.saturating_add(self.visit_cost);
        if self.expansions > self.max_expansions {
            self.stopped = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn random_graph(rng: &mut ChaCha8Rng) -> Graph {
        let n = rng.gen_range(1..=13);
        let density = rng.gen_range(0.1..0.9);
        let mut g = Graph::new(n);
        for u in 0..n {
            for v in u + 1..n {
                if rng.gen_bool(density) {
                    g.add_edge(u, v);
                }
            }
        }
        g
    }

    fn is_clique(g: &Graph, c: &[usize]) -> bool {
        c.iter()
            .all(|&u| c.iter().all(|&v| u == v || g.has_edge(u, v)))
    }

    fn brute_force_maximal(g: &Graph) -> Vec<Vec<usize>> {
        let n = g.len();
        let cliques: Vec<Vec<usize>> = (1u32..1 << n)
            .map(|m| (0..n).filter(|&v| m >> v & 1 == 1).collect::<Vec<_>>())
            .filter(|c| is_clique(g, c))
            .collect();
        cliques
            .iter()
            .filter(|c| {
                (0..n).all(|v| c.contains(&v) || !is_clique(g, &[c.as_slice(), &[v]].concat()))
            })
            .cloned()
            .collect()
    }

    #[test]
    fn clique_search_matches_brute_force() {
        for seed in 0..300u64 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let g = random_graph(&mut rng);
            let maximal = brute_force_maximal(&g);
            let omega = maximal.iter().map(Vec::len).max().unwrap();

            let mut seen = Vec::new();
            let outcome = search_cliques(&g, 0, usize::MAX, 0, |c| {
                assert!(is_clique(&g, c), "seed {seed}");
                seen.push(c.to_vec());
                Ok(Prune::Keep)
            })
            .unwrap();
            assert_eq!(
                outcome,
                SearchOutcome::Complete { largest: omega },
                "seed {seed}"
            );
            for m in &maximal {
                assert!(seen.contains(m), "seed {seed}: missed {m:?}");
            }

            let mut sizes = Vec::new();
            let outcome = search_cliques(&g, 0, usize::MAX, 0, |c| {
                sizes.push(c.len());
                Ok(Prune::AtMost(c.len()))
            })
            .unwrap();
            assert_eq!(
                outcome,
                SearchOutcome::Complete { largest: omega },
                "seed {seed}"
            );
            assert!(
                sizes.windows(2).all(|w| w[0] < w[1]),
                "seed {seed}: {sizes:?}"
            );
            assert_eq!(sizes.last(), Some(&omega), "seed {seed}");

            let again = search_cliques(&g, omega, usize::MAX, 0, |_| panic!("seed {seed}"));
            assert_eq!(again.unwrap(), SearchOutcome::Complete { largest: 0 });
        }
    }

    #[test]
    fn clique_search_stops_at_the_expansion_budget() {
        let mut g = Graph::new(12);
        for u in 0..12 {
            for v in u + 1..12 {
                if (u + v) % 3 != 0 {
                    g.add_edge(u, v);
                }
            }
        }
        let outcome = search_cliques(&g, 0, 2, 0, |_| Ok(Prune::Keep)).unwrap();
        assert_eq!(outcome, SearchOutcome::Incomplete);
    }

    #[test]
    fn clique_search_charges_visits_to_the_budget() {
        let mut g = Graph::new(12);
        for u in 0..12 {
            for v in u + 1..12 {
                if (u + v) % 3 != 0 {
                    g.add_edge(u, v);
                }
            }
        }
        let mut free = 0;
        search_cliques(&g, 0, usize::MAX, 0, |_| {
            free += 1;
            Ok(Prune::Keep)
        })
        .unwrap();
        assert!(free > 3);
        let mut charged = 0;
        let outcome = search_cliques(&g, 0, 1000, 400, |_| {
            charged += 1;
            Ok(Prune::Keep)
        })
        .unwrap();
        assert_eq!(outcome, SearchOutcome::Incomplete);
        assert!(charged <= 3, "{charged}");
    }
}
