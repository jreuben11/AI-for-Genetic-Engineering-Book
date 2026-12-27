# Chapter 22 - Multiple Sequence Alignment

- [The objective and its intractability](#the-objective-and-its-intractability)
- [Progressive alignment](#progressive-alignment)
- [Consistency](#consistency)
- [MUSCLE and alignment ensembles](#muscle-and-alignment-ensembles)
- [Scaling to millions of sequences](#scaling-to-millions-of-sequences)
- [Structure-informed alignment](#structure-informed-alignment)
- [Alignment quality and its downstream effect](#alignment-quality-and-its-downstream-effect)

A multiple sequence alignment (MSA) is the input to nearly every model of molecular evolution: phylogenetic inference, ancestral sequence reconstruction, selection tests, profile construction for homology search (Ch. 21), coevolutionary contact prediction, and the evolutionary conditioning of structure predictors. It is also the step at which the largest uncontrolled error enters those models, because the alignment is treated as observed data when it is in fact an inference with its own uncertainty.

## The objective and its intractability

The natural generalization of pairwise scoring is the *sum-of-pairs* (SP) objective: the score of an $N$-sequence alignment is the sum of the induced pairwise alignment scores over all $\binom{N}{2}$ pairs. Exact optimization is a dynamic program over an $N$-dimensional lattice with $2^N - 1$ predecessors per cell, costing $O(2^N \prod_i L_i)$ time. Carrillo and Lipman (1988) bound the search space enough to make $N \approx 8$ feasible for short sequences; MSA 2.0 implements this. Beyond that, exact SP optimization is out of reach, and the problem is NP-hard under the SP objective (Wang and Jiang, 1994).

SP is also the wrong objective. It weights all pairs equally, so a family with 50 near-identical orthologs and 3 divergent paralogs is dominated by the redundancy, and it has no notion of the phylogeny that generated the sequences. Every practical method is therefore a heuristic for an objective nobody believes.

## Progressive alignment

Feng and Doolittle (1987) introduced the dominant strategy: estimate a guide tree from pairwise distances, then align sequences and intermediate alignments along it from leaves to root. The core operation is *profile-profile* alignment, which is pairwise DP in which each "residue" is a column of frequencies and the match score is the expected substitution score

$$
\sigma(\mathbf{p}_i, \mathbf{q}_j) = \sum_{a,b \in \Sigma} p_i(a)\, q_j(b)\, \sigma(a,b),
$$

usually scaled by the non-gap occupancy of each column. A profile-profile alignment never introduces a gap inside an existing block: gaps already placed are carried as columns, which is the "once a gap, always a gap" property. It is also the method's central weakness, since an early misalignment near a leaf is frozen into every later step.

```rust
pub struct Profile {
    pub len: usize,
    pub nseq: usize,
    pub freq: Vec<f32>, // len * 20, row-major amino-acid frequencies
    pub occ: Vec<f32>,  // per-column fraction of non-gap residues
}

/// Expected substitution score between column `i` of `p` and column `j` of `q`,
/// weighted by occupancy. `sub[a * 20 + b]` is the residue-level score.
#[inline]
fn col_score(p: &Profile, i: usize, q: &Profile, j: usize, sub: &[f32; 400]) -> f32 {
    let pi = &p.freq[i * 20..i * 20 + 20];
    let qj = &q.freq[j * 20..j * 20 + 20];
    let mut s = 0.0f32;
    for a in 0..20 {
        if pi[a] == 0.0 {
            continue;
        }
        let row = &sub[a * 20..a * 20 + 20];
        let mut t = 0.0f32;
        for b in 0..20 {
            t += qj[b] * row[b];
        }
        s += pi[a] * t;
    }
    s * p.occ[i] * q.occ[j]
}

/// Global profile-profile alignment with affine gaps. Returns the column map:
/// `(Some(i), Some(j))` for an aligned pair, `(Some(i), None)` for a column of
/// `p` against a gap, `(None, Some(j))` for the reverse.
pub fn align_profiles(
    p: &Profile, q: &Profile, sub: &[f32; 400], gap_open: f32, gap_extend: f32,
) -> Vec<(Option<usize>, Option<usize>)> {
    const NEG: f32 = -1.0e30;
    let (n, m) = (p.len, q.len);
    let w = m + 1;

    let mut h = vec![NEG; (n + 1) * w];
    let mut e = vec![NEG; (n + 1) * w]; // gap in q (vertical)
    let mut f = vec![NEG; (n + 1) * w]; // gap in p (horizontal)
    let mut tb_h = vec![0u8; (n + 1) * w]; // 0 diag, 1 from E, 2 from F
    let mut tb_e = vec![0u8; (n + 1) * w]; // 0 open from H, 1 extend E
    let mut tb_f = vec![0u8; (n + 1) * w];

    h[0] = 0.0;
    for j in 1..=m {
        f[j] = if j == 1 { gap_open + gap_extend } else { f[j - 1] + gap_extend };
        tb_f[j] = u8::from(j > 1);
        h[j] = f[j];
        tb_h[j] = 2;
    }
    for i in 1..=n {
        let c = i * w;
        e[c] = if i == 1 { gap_open + gap_extend } else { e[c - w] + gap_extend };
        tb_e[c] = u8::from(i > 1);
        h[c] = e[c];
        tb_h[c] = 1;
    }

    for i in 1..=n {
        for j in 1..=m {
            let (c, up, left) = (i * w + j, (i - 1) * w + j, i * w + j - 1);

            let (open_e, ext_e) = (h[up] + gap_open + gap_extend, e[up] + gap_extend);
            if ext_e > open_e { e[c] = ext_e; tb_e[c] = 1; } else { e[c] = open_e; tb_e[c] = 0; }

            let (open_f, ext_f) = (h[left] + gap_open + gap_extend, f[left] + gap_extend);
            if ext_f > open_f { f[c] = ext_f; tb_f[c] = 1; } else { f[c] = open_f; tb_f[c] = 0; }

            let mut best = h[up - 1] + col_score(p, i - 1, q, j - 1, sub);
            let mut which = 0u8;
            if e[c] > best { best = e[c]; which = 1; }
            if f[c] > best { best = f[c]; which = 2; }
            h[c] = best;
            tb_h[c] = which;
        }
    }

    let (mut i, mut j) = (n, m);
    let mut state = tb_h[n * w + m];
    let mut path = Vec::with_capacity(n + m);
    while i > 0 || j > 0 {
        match state {
            0 => {
                path.push((Some(i - 1), Some(j - 1)));
                i -= 1;
                j -= 1;
                state = tb_h[i * w + j];
            }
            1 => {
                let extend = tb_e[i * w + j] == 1;
                path.push((Some(i - 1), None));
                i -= 1;
                state = if extend { 1 } else { tb_h[i * w + j] };
            }
            _ => {
                let extend = tb_f[i * w + j] == 1;
                path.push((None, Some(j - 1)));
                j -= 1;
                state = if extend { 2 } else { tb_h[i * w + j] };
            }
        }
    }
    path.reverse();
    path
}
```

**ClustalW** (Thompson, Higgins and Gibson, 1994) added position-specific gap penalties, sequence weighting to down-weight redundant clades, and matrix switching by divergence. **Clustal Omega** (Sievers et al., 2011) replaced the $O(N^2)$ distance matrix with mBed, which embeds each sequence as a vector of distances to $O(\log N)$ seed sequences and clusters in that space, reducing guide-tree construction to $O(N \log N)$, and uses HHalign for profile-profile alignment so that gap placement follows an HMM rather than a heuristic.

**MAFFT** (Katoh, Misawa, Kuma and Miyata, 2002; Katoh and Standley, 2013) accelerates the homology detection step with a fast Fourier transform: representing residues by volume and polarity values and cross-correlating two sequences identifies candidate homologous segments in $O(L \log L)$, after which DP is restricted to those segments. The option families matter more than the FFT in practice:

| MAFFT option | Method | Scale |
|---|---|---|
| `--retree 1/2`, `FFT-NS-1/2` | progressive, FFT-accelerated | $10^4$-$10^5$ sequences |
| `--maxiterate 1000`, `FFT-NS-i` | progressive plus iterative refinement | $10^3$-$10^4$ |
| `--localpair`, `L-INS-i` | pairwise local alignments as a consistency-like objective | $\le 200$, highest accuracy |
| `--globalpair`, `G-INS-i` | global pairwise consistency | $\le 200$, full-length homologs |
| `--parttree`, `--dpparttree` | recursive guide-tree construction from 6-mer counts | $\ge 10^5$ |

PartTree builds the guide tree by recursive partitioning against a small set of pivots rather than a full distance matrix, reducing tree construction below $O(N^2)$ at a cost in tree quality.

## Consistency

Progressive alignment commits to each pairwise decision in isolation. *Consistency* methods first collect evidence from all pairs and use the agreement among them to resolve each pair.

**T-Coffee** (Notredame, Higgins and Heringa, 2000) builds a library of weighted residue-pair constraints from global (ClustalW) and local (Lalign) pairwise alignments, then applies *triplet extension*: the weight of pairing residue $x_i$ with $y_j$ is increased when some third sequence $z$ aligns $x_i$ to $z_k$ and $z_k$ to $y_j$. The extended library replaces the substitution matrix in a progressive alignment, so the guide tree matters much less.

**ProbCons** (Do, Mahabhashyam, Brudno and Batzoglou, 2005) puts this on a probabilistic footing. Posterior match probabilities $P(x_i \sim y_j \mid x, y)$ come from a pair HMM via forward-backward; the consistency transformation is a matrix product

$$
P'_{xy} = \frac{1}{N} \sum_{z} P_{xz} P_{zy}, \qquad P_{xx} = I,
$$

and the final alignment maximizes the expected number of correctly aligned pairs (maximum expected accuracy, MEA), which is a Needleman-Wunsch on $P'$ with no gap penalty.

```python
import numpy as np
from itertools import combinations

def consistency_transform(post, n):
    """ProbCons relaxation. post[(x, y)] for x < y is an (Lx, Ly) matrix of
    posterior match probabilities. Returns the transformed library."""
    out = {}
    for x, y in combinations(range(n), 2):
        acc = post[(x, y)].astype(np.float64).copy()   # the z = x and z = y terms
        for z in range(n):
            if z == x or z == y:
                continue
            a = post[(x, z)] if x < z else post[(z, x)].T
            b = post[(z, y)] if z < y else post[(y, z)].T
            acc += a @ b
        out[(x, y)] = acc / n
    return out

def mea_align(p):
    """Maximum expected accuracy alignment of one pair from its posterior
    matrix: Needleman-Wunsch with match reward p[i, j] and zero gap cost."""
    lx, ly = p.shape
    dp = np.zeros((lx + 1, ly + 1))
    for i in range(1, lx + 1):
        for j in range(1, ly + 1):
            dp[i, j] = max(dp[i - 1, j - 1] + p[i - 1, j - 1],
                           dp[i - 1, j], dp[i, j - 1])
    path, i, j = [], lx, ly
    while i > 0 and j > 0:
        if dp[i, j] == dp[i - 1, j - 1] + p[i - 1, j - 1]:
            path.append((i - 1, j - 1)); i -= 1; j -= 1
        elif dp[i, j] == dp[i - 1, j]:
            i -= 1
        else:
            j -= 1
    return path[::-1]
```

The transformation is $O(N^3 L^2)$ in time and $O(N^2 L^2)$ in memory, which caps consistency methods at a few hundred sequences. Regressive T-Coffee (Garriga et al., 2019) restores scalability by aligning the most *distant* sequences first and progressively inserting the rest into that frame, inverting the usual order so that early decisions are made on the information-rich divergent comparisons.

## MUSCLE and alignment ensembles

MUSCLE (Edgar, 2004) combined a fast progressive stage with iterative refinement by tree-partitioning: repeatedly delete an edge from the guide tree, realign the two resulting profiles, and keep the result if SP improves. Muscle5 (Edgar, *Nature Communications*, 2022) replaced the objective entirely. It builds an *ensemble* of alignments, each from a ProbCons-style posterior-probability HMM whose probabilities are randomly perturbed (default $\alpha = 0.25$, up to $\pm 25\%$) combined with a permuted guide tree (the joining order of large subgroups near the root varied over `none`, `abc`, `acb`, `bca`).

Measured accuracy on structure-based benchmarks with 10,000 protein sequences per set: Muscle5 aligned 59% of columns correctly, against 52% for Clustal Omega and 47% for MAFFT. Average accuracy was nearly identical across the parameter variants, which is the paper's central argument: the replicates are equally plausible a priori, so disagreement among them measures alignment uncertainty rather than quality. Alignment Confidence correlated with accuracy at Pearson $r = 0.80$ for protein and $0.84$ for RNA.

The ensemble's diagnostic value is sharper than its accuracy gain. On coronavirus genera, mean alignment confidence was 0.91 and the consensus topology had ensemble topology confidence 98.4%, while conventional bootstrapping on a single alignment gave low support to most edges. On *Riboviria* phyla, mean alignment confidence was 0.18, two replicate alignments each produced internally consistent but mutually conflicting trees with bootstrap support of 84 or higher on most edges, and ensemble monophyly of the Wolf et al. (2018) phyla ranged from 41% to 64%. At least one of those well-supported topologies must be wrong, and standard bootstrapping cannot say which, because the bootstrap resamples columns of a fixed alignment and therefore cannot sample alignment error.

## Scaling to millions of sequences

Three bottlenecks appear in order as $N$ grows: the $O(N^2)$ distance matrix, the $O(N^2)$ or worse guide tree, and the memory of the growing profile.

**FAMSA** (Deorowicz, Debudaj-Grabysz and Gudyś, 2016) addressed all three for large protein families with a longest-common-subsequence-based distance, single-linkage trees built in linear space with Prim's minimum spanning tree algorithm, and SIMD profile alignment. **FAMSA2** (Gudyś, Deorowicz et al., 2025) adds a stochastic *medoid* guide tree approximating the single-linkage tree in $O(MN \log N)$, length-based prefiltering of pairwise comparisons, parallel LCS computation and parallel progressive alignment, and dynamic refinement of partial alignments. Reported: a single family of about 3 million sequences (ABC transporters) aligned in about 5 minutes using 18 GB of RAM; about 22,000 Pfam-A families (about 62 million sequences) in 8 hours; 100,000 newly discovered families (about 20 million sequences) in about 5 hours. On the extHomFam benchmark (390 families), full FAMSA2 took 15 hours at SP 79.6 and TC 61.8 and its medoid mode took 47 minutes, while Muscle5, T-Coffee and Clustal Omega each needed 8 to 37 days and Clustal Omega failed on the largest family. The medoid mode beat MAFFT and Clustal Omega by more than 15 points in both SP and TC on extHomFam and was comparable to Muscle5, with full FAMSA2 more accurate still.

Two other strategies deserve mention because they change the problem shape rather than the constant factor. *Divide-and-conquer with a backbone*, as in PASTA and UPP (Mirarab, Nguyen, Warnow et al.), aligns a small well-chosen backbone accurately and inserts the remainder against an ensemble of HMMs built from it, which handles fragmentary sequences that break progressive methods. *Alignment-free clustering first*, via Linclust or MMseqs2 `cluster` (Ch. 14 for the invocation, Ch. 81 for the cascade at database scale), reduces $N$ before alignment and is the standard preprocessing for metagenomic protein families; it discards within-cluster variation, which is unacceptable if that variation is the signal (for example in deep mutational scanning or viral surveillance).

## Structure-informed alignment

Structure diverges much more slowly than sequence, so in the twilight zone (Ch. 21) structural superposition recovers homologous positions that no sequence method can. Classical multiple structure aligners (MUSTANG, Matt, mTM-align, US-align, Caretta) perform explicit superposition and scale badly.

**FoldMason** (Gilchrist, Mirdita, Steinegger et al., 2024/2025) sidesteps superposition by encoding each structure as a string over the **3Di+AA** alphabet, the structural alphabet introduced for Foldseek, in which each residue's letter summarizes its tertiary interaction geometry. Multiple structure alignment then reduces to multiple *sequence* alignment over a combined structural and amino-acid profile: all pairs are compared with a striped ungapped alignment, pairs are sorted by score into a minimum spanning guide tree, and AA+3Di structure profiles are aligned leaf-to-root, with independent subtree alignments running in parallel. Alignments are scored with LDDT (local distance difference test, a superposition-free measure of how well local inter-residue distances are preserved) mapped from pairwise subalignments to MSA columns, and an optional refinement splits the alignment in two, discards gap-only columns, realigns and keeps the result only if LDDT improves.

Reported results, with the caveat that the accuracy picture is benchmark-dependent:

| Benchmark | Measure | FoldMason result |
|---|---|---|
| Homstrad (1,032 families) | F1 | 0.894, below MUSTANG, US-align and mTM-align |
| AFDB (150 clusters of 20) | MSA LDDT, relative | +19.7% vs US-align, +23.9% vs mTM-align, +9.19% vs MUSTANG, +33.8% vs Matt, +4.15% vs Caretta-shape, +2.16% vs Clustal Omega, +2.55% vs FAMSA2, +1.36% vs MAFFT, +7.77% vs MUSCLE |
| AFDB, speed | per cluster | under 1 s on average; 3261x faster than Matt, about 4x slower than FAMSA2 |
| Refinement (100 iterations) | MSA LDDT | +1.47% |
| Flexible families | MSA LDDT vs US-align | +22.3% calmodulin, +16.6% OBP, +3.8% globins |

The reference-based Homstrad result and the reference-free AFDB result disagree in direction, which is informative: curated structural references encode the superposition conventions of the classical tools, so a method optimizing a different criterion scores worse against them while producing better local geometry. Structure-based tools beat sequence-based tools on Homstrad by 6.5% in sensitivity and 8.3% in specificity (7.1% and 9.5% excluding Caretta-shape), but sequence-based tools averaged 307x faster.

FoldMason's limit is absolute scale: aligning 100,000 structures from one large AFDB cluster took 92,899 s, about 630x slower than FAMSA2 on the same count (147 s), while US-align did not finish 5,000 structures in two days. Structure-informed MSA is the right tool at $10^2$-$10^4$ structures and the wrong one at $10^6$.

```bash
# Accurate, small N
mafft --localpair --maxiterate 1000 --thread 16 family.faa > family.linsi.afa
# Large N, progressive with recursive guide tree
mafft --dpparttree --retree 2 --thread 32 big.faa > big.afa
# Ensemble with per-column confidence
muscle -align family.faa -output family.afa
muscle -align family.faa -stratified family.ens.afa -replicates 16
# Millions of sequences
famsa -t 32 huge.faa huge.afa
# Structure-informed MSA from predicted models
foldmason easy-msa models/*.pdb out tmp --report-mode 1
```

## Alignment quality and its downstream effect

MSA benchmarks are reference alignments from structural superposition (BAliBASE, Homstrad, SABmark, PREFAB) or from curated RNA secondary structure (BRAliBASE), scored by sum-of-pairs (fraction of reference aligned pairs recovered) and total-column (fraction of reference columns recovered exactly). Three biases are well documented: reference sets over-represent families with solved structures, hence well-conserved cores; the core columns that references annotate are the easy ones, so SP and TC understate the variance in loop regions where downstream models are most sensitive; and tuning a method's parameters on BAliBASE and reporting BAliBASE scores is circular. Reference-free measures (MSA LDDT, as used by FoldMason, or self-consistency across replicates, as used by Muscle5) avoid the first two problems and are the direction of travel.

The downstream consequences are the reason any of this matters.

**Phylogenetics.** Alignment uncertainty propagates into topology, branch lengths and support values, and bootstrap resampling of a fixed alignment cannot capture it (Wong, Suchard and Huelsenbeck, 2008). The standard response, filtering ambiguously aligned columns before tree inference, is counterproductive on single genes: Tan, Muffato, Ladoukakis, Herrero, Goldman, Gil and Dessimoz (*Systematic Biology*, 2015) tested Gblocks (two settings), trimAl (three heuristics), Noisy, Aliscore, BMGE, Zorro and Guidance on 10,999 six-ortholog sets from OMA extended with SwissProt homologs, over 540,000 alignments and 11.1 million trees. No filtering method gave a significant improvement over unfiltered amino-acid alignments ($P \ge 0.01$, two-sided Wilcoxon); across 30 method-dataset combinations, topology changes were overwhelmingly for the worse in 25, with practically no difference in 4, and only Noisy on bacterial data showed a slight majority of improvements. The correlation between fraction of sites removed and tree error was 0.93-0.96 (Spearman) for amino-acid data, and filtering often *increased* the proportion of well-supported branches that were wrong. Random column removal was no worse than most filtering methods.

**Selection inference.** $d_N/d_S$ estimates are computed per codon, so a single frame-shifted misalignment creates a run of apparent nonsynonymous substitutions and is read as positive selection. The false-positive rate of branch-site tests is dominated by alignment error rather than by model misspecification, which is why codon-aware aligners (PRANK, MACSE) and explicit filtering of alignment-ambiguous codons remain standard despite the Tan et al. result on single-gene topology; the two findings are not in conflict, because the failure modes differ.

**Ancestral reconstruction and indel models.** Progressive aligners place gaps to minimize a cost, not to maximize a likelihood under an indel process. PRANK's phylogeny-aware gap placement distinguishes insertions from deletions, which matters because the "once a gap, always a gap" rule otherwise collapses independent insertions in different lineages into one column.

**Profiles and coevolution.** Profile HMM sensitivity (Ch. 21) and direct-coupling contact prediction both depend on *effective* MSA depth, the number of sequences after redundancy weighting, not raw depth. Coupling estimates require $N_{\text{eff}}$ on the order of the number of parameters, which scales with $L^2$; shallow alignments give couplings dominated by sampling noise and phylogenetic correlation. Structure predictors conditioned on MSAs inherit this directly, which is why MMseqs2-GPU's reduction of MSA generation cost (Ch. 21) changed the economics of the whole pipeline, and why single-sequence and language-model-conditioned predictors are pursued precisely for the shallow-MSA regime.
