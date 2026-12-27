# Chapter 46 - Phasing, Imputation, and Reference Panels

- [Read-backed phasing](#read-backed-phasing)
  - [The weighted minimum error correction formulation](#the-weighted-minimum-error-correction-formulation)
  - [HapCUT2](#hapcut2)
- [The Li-Stephens model](#the-li-stephens-model)
  - [Making K small: PBWT and composite haplotypes](#making-k-small-pbwt-and-composite-haplotypes)
  - [SHAPEIT5 and the rare-variant problem](#shapeit5-and-the-rare-variant-problem)
- [Imputation](#imputation)
- [Low-coverage designs](#low-coverage-designs)
- [Pangenome-aware imputation](#pangenome-aware-imputation)

A diploid genotype call states how many copies of an allele a sample carries, not which parental chromosome carries it. Phase, the assignment of alleles to haplotypes, is required to decide whether two heterozygous loss-of-function variants in one gene are a compound heterozygote (one functional copy destroyed on each chromosome, so no functional protein) or in cis (one intact chromosome, so a carrier). It is required to relate a regulatory variant to the coding variant it modulates, to measure allele-specific expression, to type HLA and KIR haplotypes, to build the phased assemblies of (Ch. 30), and to construct the reference panels on which imputation depends.

Three sources of phase information exist and are routinely combined. **Physical phasing** reads it off molecules: any sequencing fragment covering two heterozygous sites observes their configuration directly. **Statistical phasing** infers it from the fact that a chromosome is a mosaic of segments shared with other chromosomes in the population, so the correct phase is the one that makes the sample's haplotypes look like other people's. **Mendelian phasing** uses parental genotypes, which resolve phase at every site where the parents are not all heterozygous.

Imputation is the same statistical machinery applied to a different question: not which of two observed alleles sits on which haplotype, but what allele sits at a position that was never genotyped.

## Read-backed phasing

### The weighted minimum error correction formulation

Reduce the aligned reads to a fragment matrix $F$ over heterozygous sites. Row $i$ is a fragment, column $j$ a variant, and $F(i,j) \in \{0, 1, -\}$ records the allele observed, with $-$ for no coverage. Each non-hole entry carries a weight $w(i,j)$, the phred-derived confidence that the allele was read correctly.

A fragment conflicts with a haplotype $h$ at position $j$ if $F(i,j) \ne -$ and $F(i,j) \ne h(j)$. The matrix is *conflict-free* if haplotypes $h_1, h_2$ exist such that every row conflicts with at most one of them, equivalently such that the rows can be bipartitioned with each part internally consistent. Weighted minimum error correction (wMEC) asks for the minimum-total-weight set of entry flips that makes $F$ conflict-free. Unweighted MEC is NP-hard even when every fragment is gapless (Cilibrasi et al., 2005).

WhatsHap (Patterson et al., 2015) solves wMEC exactly by dynamic programming over bipartitions of the *active* read set, exploiting bounded coverage rather than bounded fragment length. A fragment is active at every column between its leftmost and rightmost non-hole entries; write $F(j)$ for the fragments active at column $j$. The table $C(j, B)$ holds the minimum cost of a bipartition of all fragments that renders columns $1..j$ conflict-free and restricts to $B = (R, S)$ on $F(j)$. The per-column cost of a bipartition is

$$\Delta C(j, (R,S)) = \min\{W_0(j, R),\, W_1(j, R)\} + \min\{W_0(j, S),\, W_1(j, S)\},$$

where $W_a(j, X)$ is the total weight of entries in rows $X$ at column $j$ that would have to be flipped to make that side read allele $a$. The recurrence projects the previous column's table onto the shared reads,

$$C(j{+}1, (R,S)) = \Delta C(j{+}1, (R,S)) + \min_{B \,\in\, \mathcal{B}(F(j)\,|\,(R_\cap, S_\cap))} C(j, B),$$

with $R_\cap, S_\cap$ the restrictions of $R, S$ to $F(j) \cap F(j{+}1)$. Enumerating the bipartitions of a column in Gray-code order lets the four running sums be updated in $O(1)$ per bipartition, giving $O(2^{k-1} m)$ time and $O(2^{k-1} m)$ space for maximum coverage $k$ over $m$ variants. Runtime is independent of read length, which is why the method suits long reads, and exponential in coverage, which is why WhatsHap downsamples to roughly 15x before phasing. Downsampling is not a loss: the longest reads are retained and additional coverage contributes little to connectivity.

When $F(j)$ and $F(j{+}1)$ are disjoint, the projection has a single key and the minimum is taken over all previous bipartitions, so the cost decouples and the haplotype labelling before and after the gap is unconstrained. That is exactly a phase block boundary, and it is forced by the data rather than chosen by the algorithm.

```rust
//! Weighted minimum error correction: the per-column bipartition cost table
//! and the inter-column dynamic-programming transition (WhatsHap formulation).
//!
//! Bipartitions of a column's active reads are encoded as bit masks: bit `i`
//! set places `reads[i]` in partition S, cleared places it in R. Global
//! complement symmetry leaves each cost duplicated; the DP keeps both so the
//! labelling stays consistent along a phase block.

pub type Mask = u32;

#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub read: usize,
    pub allele: u8,  // 0 or 1
    pub weight: u32, // phred-derived confidence the allele was read correctly
}

/// Flip cost of every bipartition of `reads` at one variant column.
///
/// Gray-code enumeration flips exactly one read between the two sides per
/// step, so the four weight sums update in O(1) and the whole table costs
/// O(2^k) rather than O(k 2^k).
pub fn column_costs(reads: &[usize], entries: &[Entry]) -> Vec<u32> {
    let k = reads.len();
    assert!(k < 31, "coverage {k} too high for exhaustive bipartition DP");
    let mut w0 = vec![0u32; k]; // weight to flip this read's allele to 0
    let mut w1 = vec![0u32; k];
    for e in entries {
        let i = reads
            .iter()
            .position(|&r| r == e.read)
            .expect("entry refers to an inactive read");
        match e.allele {
            0 => w1[i] += e.weight,
            1 => w0[i] += e.weight,
            a => panic!("allele {a} is not biallelic"),
        }
    }

    let (mut r0, mut r1) = (w0.iter().sum::<u32>(), w1.iter().sum::<u32>());
    let (mut s0, mut s1) = (0u32, 0u32);
    let n = 1usize << k;
    let mut costs = vec![0u32; n];
    costs[0] = r0.min(r1) + s0.min(s1);
    for m in 1..n {
        let i = m.trailing_zeros() as usize;
        let gray = m ^ (m >> 1);
        if gray & (1usize << i) != 0 {
            r0 -= w0[i];
            r1 -= w1[i];
            s0 += w0[i];
            s1 += w1[i];
        } else {
            s0 -= w0[i];
            s1 -= w1[i];
            r0 += w0[i];
            r1 += w1[i];
        }
        costs[gray] = r0.min(r1) + s0.min(s1);
    }
    costs
}

/// Project `mask` over `from` onto the subset given by index pairs `shared`.
#[inline]
fn project(mask: usize, shared: &[(usize, usize)], use_second: bool) -> usize {
    let mut key = 0usize;
    for (s, &(i, j)) in shared.iter().enumerate() {
        let bit = if use_second { j } else { i };
        if mask & (1usize << bit) != 0 {
            key |= 1usize << s;
        }
    }
    key
}

/// One DP column transition. Returns the new cost vector and, for each new
/// bipartition, the previous bipartition that achieved it.
///
/// `u32::MAX` marks an unreachable state.
pub fn advance(
    prev_reads: &[usize],
    prev_cost: &[u32],
    reads: &[usize],
    delta: &[u32],
) -> (Vec<u32>, Vec<Mask>) {
    // (index in `reads`, index in `prev_reads`) for reads active in both.
    let shared: Vec<(usize, usize)> = reads
        .iter()
        .enumerate()
        .filter_map(|(i, r)| prev_reads.iter().position(|p| p == r).map(|j| (i, j)))
        .collect();

    let mut best = vec![(u32::MAX, 0 as Mask); 1usize << shared.len()];
    for (pm, &c) in prev_cost.iter().enumerate() {
        if c == u32::MAX {
            continue;
        }
        let key = project(pm, &shared, true);
        if c < best[key].0 {
            best[key] = (c, pm as Mask);
        }
    }

    let n_new = 1usize << reads.len();
    let mut cost = vec![u32::MAX; n_new];
    let mut back = vec![0 as Mask; n_new];
    for m in 0..n_new {
        let (c, pm) = best[project(m, &shared, false)];
        if c != u32::MAX {
            cost[m] = c.saturating_add(delta[m]);
            back[m] = pm;
        }
    }
    (cost, back)
}

/// Full wMEC over a column-major fragment matrix. `columns[j]` lists the
/// active reads at variant `j` and the entries observed there. Returns the
/// optimal bipartition mask per column and the total flip weight.
pub fn solve(columns: &[(Vec<usize>, Vec<Entry>)]) -> (Vec<Mask>, u32) {
    assert!(!columns.is_empty());
    let mut cost = column_costs(&columns[0].0, &columns[0].1);
    let mut backs: Vec<Vec<Mask>> = Vec::with_capacity(columns.len());
    backs.push(vec![0; cost.len()]);

    for j in 1..columns.len() {
        let delta = column_costs(&columns[j].0, &columns[j].1);
        let (next, back) = advance(&columns[j - 1].0, &cost, &columns[j].0, &delta);
        cost = next;
        backs.push(back);
    }

    let (end, &total) = cost
        .iter()
        .enumerate()
        .min_by_key(|&(_, c)| *c)
        .expect("empty cost table");
    let mut path = vec![0 as Mask; columns.len()];
    path[columns.len() - 1] = end as Mask;
    for j in (1..columns.len()).rev() {
        path[j - 1] = backs[j][path[j] as usize];
    }
    (path, total)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn col(reads: &[usize], alleles: &[u8], w: u32) -> (Vec<usize>, Vec<Entry>) {
        let entries = reads
            .iter()
            .zip(alleles)
            .map(|(&read, &allele)| Entry { read, allele, weight: w })
            .collect();
        (reads.to_vec(), entries)
    }

    #[test]
    fn perfect_data_costs_nothing() {
        // Reads 0,1 carry haplotype 0 (alleles 0,0); reads 2,3 carry 1,1.
        let cols = vec![
            col(&[0, 1, 2, 3], &[0, 0, 1, 1], 30),
            col(&[0, 1, 2, 3], &[0, 0, 1, 1], 30),
        ];
        let (path, total) = solve(&cols);
        assert_eq!(total, 0);
        // The two columns must agree on the bipartition.
        assert_eq!(path[0], path[1]);
    }

    #[test]
    fn one_bad_base_costs_its_weight() {
        let cols = vec![
            col(&[0, 1, 2, 3], &[0, 0, 1, 1], 30),
            col(&[0, 1, 2, 3], &[0, 1, 1, 1], 20), // read 1 misreads here
        ];
        let (_, total) = solve(&cols);
        assert_eq!(total, 20);
    }

    #[test]
    fn disjoint_read_sets_break_the_block() {
        // No read spans both columns, so the labelling is free: zero cost and
        // the optimum is degenerate across relabellings.
        let cols = vec![
            col(&[0, 1], &[0, 1], 30),
            col(&[2, 3], &[0, 1], 30),
        ];
        let (_, total) = solve(&cols);
        assert_eq!(total, 0);
    }
}
```

### HapCUT2

HapCUT2 (Edge et al., 2017) replaces the discrete MEC objective with a likelihood. A read $i$ covering variants $J_i$ with error probabilities $q_{ij}$ has likelihood, under haplotype pair $H = (h_1, h_2)$,

$$P(i \mid H) = \tfrac{1}{2}\prod_{j \in J_i}\!\big[\mathbb{1}(F_{ij} = h_1(j))(1 - q_{ij}) + \mathbb{1}(F_{ij} \ne h_1(j))\,q_{ij}\big] + \tfrac{1}{2}\prod_{j \in J_i}\!\big[\cdots h_2 \cdots\big],$$

and the data likelihood is the product over reads. Inference is a local search: build a graph linking variants adjacent on a read, find a maximum-likelihood cut $S^*$ whose flip increases the likelihood, apply it if it does, and repeat until convergence. Many cuts are tried from different seed edges and the best is taken; the procedure is heuristic with no optimality guarantee. Linking only adjacent variants per read, rather than all pairs, keeps memory linear in read length. Components that fail to improve for five iterations are retired.

Hi-C needs an extra term. A Hi-C read pair joins two loci that may be on different homologues, and the probability $\tau(I)$ of such an h-trans contact depends on insert size $I$, so each read's likelihood becomes a mixture of its cis likelihood under $H$ and its likelihood under $H$ with alleles flipped at the variants covered by one end. $\tau$ is estimated from the data by an EM-like loop, and the estimates matched trio-derived truth.

Post-processing is mandatory rather than optional. Each variant's four phase configurations receive a posterior, and variants whose best posterior falls below a threshold (0.8 by default) are pruned; for long reads, adjacent variants whose joint configuration has low posterior trigger a block split, trading contiguity for a lower switch error rate.

| Data | Result | Comparison |
|---|---|---|
| Hi-C 90x (MboI) | 78.6% of variants in a single block, ~98% pairwise accuracy | 16.4% lower switch error, 7.2% lower mismatch than HapCUT; 4-5x slower, from re-running assembly to fit $\tau$ |
| 10x linked reads | slightly more accurate than HapCUT on shared variants | 1:55 CPU-h vs 16:50 for HapCUT; RefHap and ProbHap did not finish |
| PacBio 44x | 12.4% lower switch error, 2% lower mismatch than RefHap | 4:05 CPU-h vs 215:53 |
| Fosmid pools ~3x | parity with ProbHap | pruned 0.6% of variants vs ProbHap's 1.2% |
| Hi-C 40x + 10x linked | 98.9% of variants in the largest block; switch error 0.0008, mismatch 0.003 | - |

Two error types must be reported separately. A **switch error** flips the relationship between two adjacent variants and propagates to the end of the block; a **mismatch** (short switch) flips a single variant and corrects itself. Technologies trade these: Hi-C gives chromosome-scale blocks with a nonzero switch rate, long reads give fewer switches in shorter blocks. The combination of a long-range and a short-range technology is the only configuration reaching both chromosome-scale and near-zero error.

## The Li-Stephens model

Statistical phasing and imputation both rest on one generative model (Li and Stephens, 2003). A sampled haplotype is approximated as an imperfect mosaic of $K$ reference haplotypes: it copies one reference haplotype for a stretch, then recombination moves the copying process to another, and mutation occasionally changes an allele relative to the template.

Formally, a hidden Markov model over $M$ biallelic sites has states $h \in \{1,\ldots,K\}$ naming the haplotype being copied. Between site $m-1$ and $m$ separated by genetic distance $d_m$ morgans, the jump probability is

$$p_m = 1 - \exp\!\left(-\frac{4 N_e d_m}{K}\right), \qquad A_m(h, h') = (1 - p_m)\,\mathbb{1}(h = h') + \frac{p_m}{K},$$

so the template is retained with probability $1 - p_m$ and otherwise redrawn uniformly. The division by $K$ reflects that with more reference haplotypes the mosaic has more, shorter segments. Emission at site $m$ from template $h$ is

$$e_m(h) = \begin{cases}1 - \epsilon_m & \text{panel}[m,h] = \text{obs}[m]\\ \epsilon_m & \text{otherwise},\end{cases}$$

with $\epsilon$ in the original formulation derived from a Watterson-type mutation parameter, $\epsilon = \theta/(2(K + \theta))$ with $\theta = (\sum_{i=1}^{K-1} 1/i)^{-1}$, and in practical tools fitted or fixed (Beagle defaults to $10^{-4}$).

The computational point is that $A_m$ is a rank-one update of a scaled identity. The forward recursion therefore does not require the $O(K^2)$ matrix-vector product:

$$\alpha_m(h) = e_m(h)\left[(1 - p_m)\,\alpha_{m-1}(h) + \frac{p_m}{K}\sum_{h'}\alpha_{m-1}(h')\right].$$

With the running sum computed once, each site costs $O(K)$. The same decomposition applies to the backward recursion and, for the diploid model whose state space is the $K^2$ ordered pairs of templates, reduces the per-site cost from $O(K^4)$ to $O(K^2)$. Everything that follows, SHAPEIT, Eagle, Beagle, Minimac, GLIMPSE, is this recursion plus a strategy for making $K$ small enough.

```python
"""The Li-Stephens haplotype-copying HMM: scaled forward-backward and
posterior-weighted imputation of untyped markers. JAX, O(K) per site."""

from functools import partial
import jax
import jax.numpy as jnp


def jump_probabilities(genetic_map_cm, n_haplotypes, effective_size=20_000.0):
    """p_m = 1 - exp(-4 Ne d_m / K) from a cumulative cM map (length M)."""
    d_morgans = jnp.diff(genetic_map_cm, prepend=genetic_map_cm[0]) / 100.0
    rate = 4.0 * effective_size * d_morgans / n_haplotypes
    return 1.0 - jnp.exp(-rate)


def watterson_mismatch(n_haplotypes):
    """Li-Stephens emission error from the Watterson mutation parameter."""
    k = jnp.arange(1, n_haplotypes)
    theta = 1.0 / jnp.sum(1.0 / k)
    return theta / (2.0 * (n_haplotypes + theta))


@jax.jit
def _emissions(template_alleles, observed, eps):
    """(K,) emission vector; observed < 0 means the site was not genotyped."""
    match = template_alleles == observed
    return jnp.where(observed < 0, 1.0, jnp.where(match, 1.0 - eps, eps))


@jax.jit
def forward(panel, obs, jump, eps):
    """Scaled forward pass.

    panel : (M, K) int8 reference alleles
    obs   : (M,)   int8 target alleles, -1 for untyped
    jump  : (M,)   per-site jump probability p_m
    eps   : (M,)   per-site emission error

    Returns normalised alphas (M, K) and the log marginal likelihood.
    """
    k = panel.shape[1]

    def step(carry, x):
        a_prev, loglik = carry
        templates, o, p, e = x
        mixed = (1.0 - p) * a_prev + p / k
        unnorm = mixed * _emissions(templates, o, e)
        z = jnp.sum(unnorm)
        a = unnorm / z
        return (a, loglik + jnp.log(z)), a

    init = (jnp.full(k, 1.0 / k), jnp.array(0.0))
    (_, loglik), alphas = jax.lax.scan(step, init, (panel, obs, jump, eps))
    return alphas, loglik


@jax.jit
def backward(panel, obs, jump, eps):
    """Scaled backward pass; betas[m] conditions on sites m+1..M-1."""
    m, k = panel.shape

    def step(b_next, x):
        templates, o, p, e = x                       # inputs for site m+1
        w = _emissions(templates, o, e) * b_next
        b = (1.0 - p) * w + (p / k) * jnp.sum(w)
        b = b / jnp.sum(b)
        return b, b

    init = jnp.full(k, 1.0 / k)
    _, betas = jax.lax.scan(
        step, init, (panel[1:], obs[1:], jump[1:], eps[1:]), reverse=True
    )
    return jnp.concatenate([betas, jnp.full((1, k), 1.0 / k)], axis=0)


@jax.jit
def copying_posterior(panel, obs, jump, eps):
    """gamma[m, h] = P(template h copied at site m | all observed alleles)."""
    alphas, _ = forward(panel, obs, jump, eps)
    betas = backward(panel, obs, jump, eps)
    g = alphas * betas
    return g / jnp.sum(g, axis=1, keepdims=True)


@jax.jit
def impute_dosages(panel, obs, jump, eps, untyped_panel):
    """Expected alternate-allele dosage for one haplotype at untyped markers.

    `untyped_panel` is (M, K): the reference alleles at the markers to impute,
    carried on the same template indices as `panel`. Markers are assumed to be
    interleaved with the typed sites on the same grid; real implementations
    interpolate the posterior on genetic distance between typed sites, which
    is what Beagle does to avoid running the HMM at every reference marker.
    """
    gamma = copying_posterior(panel, obs, jump, eps)
    carried = jnp.sum(gamma * untyped_panel, axis=1)
    return (1.0 - eps) * carried + eps * (1.0 - carried)


@partial(jax.jit, static_argnames=("n_states",))
def top_k_templates(panel, obs, jump, eps, n_states=256):
    """Indices of the `n_states` templates with the greatest total posterior.

    Stands in for the PBWT-based conditioning-set selection used by SHAPEIT
    and Eagle: it gives the same O(K') inner loop, at O(K) preprocessing cost
    instead of PBWT's amortised O(1) per site.
    """
    gamma = copying_posterior(panel, obs, jump, eps)
    return jnp.argsort(jnp.sum(gamma, axis=0))[::-1][:n_states]


if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    m_sites, k_haps = 500, 64
    k1, k2, k3 = jax.random.split(key, 3)
    panel = (jax.random.uniform(k1, (m_sites, k_haps)) < 0.3).astype(jnp.int8)
    # Target: copy haplotype 7 for the first half, haplotype 40 for the rest.
    target = jnp.concatenate([panel[: m_sites // 2, 7], panel[m_sites // 2 :, 40]])
    cm = jnp.cumsum(jax.random.uniform(k2, (m_sites,)) * 0.002)
    jump = jump_probabilities(cm, k_haps)
    eps = jnp.full(m_sites, float(watterson_mismatch(k_haps)))
    gamma = copying_posterior(panel, target.astype(jnp.int8), jump, eps)
    print("template at site 100:", int(jnp.argmax(gamma[100])))
    print("template at site 400:", int(jnp.argmax(gamma[400])))
```

### Making K small: PBWT and composite haplotypes

With a modern panel, $K$ is in the hundreds of thousands and an $O(K)$ inner loop per site per sample is still too expensive, and most templates contribute negligible posterior anyway. Two reductions dominate.

The **positional Burrows-Wheeler transform** (Durbin, 2014) maintains, at each site, the panel haplotypes sorted by their reversed prefixes. Haplotypes adjacent in that order share the longest match ending at that site, so set-maximal matches to a query are found in amortised constant time per site, and the conditioning set of a few hundred most-similar haplotypes is obtained without computing any posterior. SHAPEIT4 and SHAPEIT5 select their conditioning states this way, and Eagle2 (Loh et al., 2016) builds its search over a PBWT-derived representation with pruning of low-probability diploid copying configurations.

**Composite reference haplotypes** (Browning and Browning, Beagle 5, 2018) instead collapse the panel into a fixed number $J$ of synthetic templates, each a mosaic of reference segments that agree with the target at the genotyped markers. Beagle 5 defaults to $J = 1600$ per window: the 40 cM window (with 4 cM overlap) is split into 0.1 cM intervals, each interval retains at most 26 haplotypes chosen by preferring long identical-by-state runs across seven consecutive intervals, and each new segment is appended to whichever composite haplotype has gone longest without one. The HMM state space is then $J$ regardless of panel size. Assuming the panel is phased reduces imputation cost from quadratic to linear in panel size; empirically, a thousandfold increase in reference samples with 36 times more markers raised Beagle 5's runtime only about elevenfold, and single-threaded speedups over the fastest alternative grew from 3x at 10,000 reference samples to 533x at 10 million.

### SHAPEIT5 and the rare-variant problem

Statistical phasing of common variants is close to solved: on array data at the largest sample sizes, switch error falls below 0.2% (Hofmeister et al., SHAPEIT5, 2023). Rare variants are not, because a variant seen in a handful of haplotypes gives the copying model almost nothing to condition on. SHAPEIT5 splits the problem accordingly.

Variants with MAF at least 0.1% are phased by a SHAPEIT4-derived Gibbs sampler with PBWT-selected conditioning states, parallelized over 4 cM chunks, producing a haplotype scaffold. Variants below that threshold are stored sparsely (only genotypes carrying a minor allele are kept) and phased conditionally on the scaffold: for each rare heterozygote, a conditioning set of long-match haplotypes including the minor-allele carriers is assembled, heterozygous conditioning samples are treated as carrying the minor allele on both haplotypes, and a haploid Li-Stephens copying model returns a posterior phase probability in $[0.5, 1]$ that doubles as a confidence score. Singletons admit no such evidence, so they are assigned by a parsimony heuristic: the minor allele goes to whichever of the target's two haplotypes has the *shorter* longest IBD match, on the reasoning that a shorter match implies an older common ancestor and more time for the mutation to have arisen. Singletons receive a fixed confidence of 0.5.

| Variant class | SHAPEIT5 SER | Beagle 5.4 SER | Data |
|---|---|---|---|
| MAC 11-20 | 4.36% | 8.76% | UK Biobank WGS |
| MAC 11-20 | 2.93% | 5.18% | UK Biobank WES |
| singletons | 35.1% (duos), 36.6% (trios) | - | UK Biobank WGS |
| singletons | 35.2% | - | UK Biobank WES |
| common, array | < 0.2% | comparable | UK Biobank Axiom |
| filtered at confidence 0.99 | ~2% (WGS), ~1% (WES) | - | UK Biobank |

SHAPEIT5 achieves 20-50% fewer switch errors than Beagle 5.4 at rare variants depending on minor allele count, with the advantage growing with cohort size and becoming significant around 50,000 samples. Phasing all UK Biobank WGS and WES cost under £4,000 of compute. The singleton error rate near 35% is the honest statement of the limit: below the 50% of a coin flip, and nowhere near usable for a per-individual clinical call. Compound heterozygosity involving a singleton cannot be established statistically and requires reads or parents.

```bash
# Read-backed phasing, then merge with a statistical scaffold.
whatshap phase --reference GRCh38.fa --ignore-read-groups \
  -o sample.readphased.vcf.gz sample.vcf.gz sample.hifi.bam
whatshap stats --gtf sample.blocks.gtf --tsv sample.phasing.tsv \
  sample.readphased.vcf.gz
whatshap compare --names readbacked,trio --tsv-pairwise cmp.tsv \
  sample.readphased.vcf.gz sample.triophased.vcf.gz

HAPCUT2 --bam sample.hic.bam --vcf sample.vcf --out sample.hapcut \
  --hic 1 --outvcf 1 --threshold 0.8

# Two-stage statistical phasing: common-variant scaffold, then rare variants.
SHAPEIT5_phase_common --input chr20.bcf --region chr20 \
  --map chr20.b38.gmap.gz --filter-maf 0.001 \
  --output chr20.scaffold.bcf --thread 16
SHAPEIT5_phase_rare --input chr20.bcf --input-region chr20:1-10000000 \
  --scaffold chr20.scaffold.bcf --scaffold-region chr20:1-10000000 \
  --map chr20.b38.gmap.gz --output chr20.rare.bcf --thread 16
```

## Imputation

Imputation runs the same HMM with a phased reference panel and a target genotyped at a sparse marker subset, then reads the allele dosage at untyped markers off the posterior over templates. Accuracy is reported as the squared Pearson correlation $r^2$ between imputed dosage and true genotype, stratified by minor allele frequency, because an aggregate $r^2$ is dominated by common variants that are easy.

| Tool | Reference representation | Distinguishing choice |
|---|---|---|
| Beagle 5.x | phased VCF/bref3 | composite reference haplotypes, $J = 1600$; windowed, posterior interpolated between typed markers on genetic distance |
| Minimac4 | m3vcf / msav | panel compressed by collapsing haplotypes identical within a block, so the state space shrinks where the panel is locally uniform |
| IMPUTE5 | imp5 | PBWT-based selection of conditioning haplotypes, scaling sublinearly in panel size |
| GLIMPSE2 | sparse binary panel | genotype likelihoods rather than hard calls; Gibbs sampling alternating imputation and phasing |

Panel choice matters more than tool choice. The reference panel bounds what can be imputed: a variant absent from the panel is unimputable at any coverage, and a haplotype background absent from the panel is imputed poorly at every variant on it. Using the UK Biobank's own 280,238-haplotype panel rather than 1000 Genomes reduced non-reference discordance by more than 67% for Northern European samples from the Simons Genome Diversity Project (Rubinacci et al., GLIMPSE2, 2023). The corollary, which the same number states in reverse, is that cohorts of non-European ancestry are systematically underserved by available panels, and that this is a data problem no algorithm fixes.

## Low-coverage designs

Low-coverage whole-genome sequencing plus imputation is an alternative to genotyping arrays at similar cost. At 0.5x to 1x, most sites have zero or one read, so hard genotype calls are impossible and the input must be genotype likelihoods (Ch. 38). The model becomes an HMM over the diploid copying state with the likelihoods as emissions, and inference alternates imputation and phasing.

GLIMPSE2 implements this as a Gibbs sampler over a modified Li-Stephens HMM, with three engineering decisions that determine its cost. The panel is stored sparsely: common variants (MAF at least 0.001 by default) take one bit per allele, while rarer variants store only the indices of the haplotypes carrying the minor allele. Conditioning haplotypes are selected by a sparse PBWT built only over minor-allele carriers between adjacent common variants, sampling neighbours at 0.1 cM intervals. The HMM runs only at sites polymorphic within the selected set of $K = 2000$ haplotypes, with AVX2 intrinsics operating on blocks of eight floats.

| Coverage | GLIMPSE1 | GLIMPSE2 | QUILT v1.0.4 |
|---|---|---|---|
| 0.1x | 0.561 | 0.892 | 0.728 |
| 1.0x | 0.725 | 0.927 | 0.925 |
| cost per genome (UKB RAP) | £1.11 | £0.08 | £242.80 |

($r^2$ at 0.01% MAF against the UK Biobank panel.) At 0.5x, imputed genotypes improved $r^2$ by more than 0.1 over the UK Biobank Axiom array for variants below 0.01% MAF; in downstream association testing, 0.5x data reproduced array effect sizes and $p$-values, and 1x outperformed the array for rare loss-of-function, missense and synonymous variants. For cohorts with no suitable panel, STITCH performs reference-free imputation by estimating founder haplotypes from the cohort itself, which works in founder populations and livestock and degrades in outbred human cohorts.

Two failure modes are specific to this design. Genotype-likelihood miscalibration propagates directly into the posterior, so base quality recalibration (Ch. 38, with the calibration check in Ch. 26) is load-bearing rather than cosmetic. And the imputed callset inherits the panel's ascertainment exactly, which means that evaluating a low-coverage design against a truth set derived from the same panel will overstate accuracy.

```bash
# GLIMPSE2: compress the panel once, then impute per chunk and ligate.
GLIMPSE2_chunk --input panel.chr20.sites.vcf.gz --region chr20 \
  --map chr20.b38.gmap.gz --sequential --output chunks.chr20.txt

while IFS=$'\t' read -r ID CHR IRG ORG; do
  GLIMPSE2_split_reference --reference panel.chr20.bcf \
    --map chr20.b38.gmap.gz --input-region "$IRG" --output-region "$ORG" \
    --output reference_panel/split_chr20
done < chunks.chr20.txt

for REF in reference_panel/split_chr20*.bin; do
  GLIMPSE2_phase --bam-file sample.0.5x.bam --reference "$REF" \
    --threads 8 --output "imputed/$(basename "$REF" .bin).bcf"
done

ls imputed/*.bcf > files.chr20.txt
GLIMPSE2_ligate --input files.chr20.txt --output sample.chr20.imputed.bcf
```

## Pangenome-aware imputation

Reference panels are VCFs over a linear coordinate system, so a variant with no linear representation cannot appear in one. Large insertions, VNTR allele series (Ch. 44), and paralogue-specific variation in segmental duplications are therefore systematically absent from imputed callsets, and the heritability they carry is unreachable by panel-based imputation. Graph references (Ch. 34) represent exactly this variation; the problem is joining the two.

Two strategies exist. The first genotypes structural alleles in a pangenome graph, then treats the resulting calls as additional biallelic markers in an otherwise conventional panel, so that SVs are imputed into array or low-coverage cohorts alongside SNVs. This inherits the graph's genotyping accuracy and the panel's frequency resolution, and its limit is that a multi-allelic VNTR forced into biallelic markers loses the allele series.

The second inverts the dependency: impute first, and align to the result. A subsample of the target's reads is genotyped roughly, those genotypes are imputed and phased into a diploid personalized reference, and the full read set is aligned to that. Evaluated on GIAB samples with Beagle 5.1 imputation against the HGSVC3 panel (130 haplotypes, 27.0 million variants) and 5x or 20x personalization coverage (Vaddadi et al., 2026):

| Alignment target for HG002 | Small-variant F1 | Error reduction vs linear |
|---|---|---|
| GRCh38, BWA-MEM | 99.62% | - |
| HPRC pangenome graph, vg Giraffe | 99.72% | 14.97% fewer errors than linear |
| personalized pangenome graph | 99.75% | - |
| imputed personalized reference | 99.77% | 38.73% |

Across HG001-HG005 the imputed personalized reference produced 35.5-41.9% fewer errors than BWA-MEM on GRCh38, 6.1-15.0% fewer than pangenome-based approaches, and 1-6% fewer than a personalized pangenome graph. Allelic balance at heterozygous sites was most even for the personalized reference and most skewed for BWA-MEM on the linear reference, with the gap widening for longer indels, and the published comparison presents this as a curve over allele length rather than as a single reduction factor. Reference bias and its measurement are (Ch. 47), and the practical consequences of working in graph coordinates are (Ch. 36).

The circularity in impute-first deserves naming: the personalized reference is built from imputed genotypes, so variation absent from the imputation panel is absent from the personalized reference too, and alignment to it is biased toward the panel exactly where the panel is thin. The approach moves reference bias from one fixed reference to a panel-shaped one; it does not eliminate it. Where a sample's ancestry is poorly represented in available panels, the personalized reference degrades toward the linear reference, which is the same failure that panel-dependent phasing and imputation share.
