# Chapter 20 - Pairwise Sequence Alignment

- [The problem and its cost model](#the-problem-and-its-cost-model)
- [Gap models](#gap-models)
- [Substitution scores as log-odds](#substitution-scores-as-log-odds)
- [Linear space and banding](#linear-space-and-banding)
- [The wavefront algorithm](#the-wavefront-algorithm)
- [Bit-parallel edit distance](#bit-parallel-edit-distance)
- [SIMD on the CPU](#simd-on-the-cpu)
- [GPU implementations](#gpu-implementations)
- [Where pairwise alignment fails](#where-pairwise-alignment-fails)

Pairwise alignment is the operation on which almost every other sequence method in this book depends. Read mapping (Ch. 23), assembly consensus (Ch. 24), variant calling (Ch. 38), and homology-based annotation (Ch. 37) all reduce, somewhere in their inner loop, to the question: given two strings, what is the cheapest sequence of substitutions and indels that converts one into the other, and what does that edit script look like?

The question is only well posed relative to a cost model. Alignment algorithms are exact solvers for a cost model that is itself an approximation of molecular evolution. Most alignment errors in practice are not algorithmic errors but model errors.

## The problem and its cost model

Let $a = a_1 \dots a_n$ and $b = b_1 \dots b_m$ be strings over an alphabet $\Sigma$. An *alignment* is an injective, order-preserving partial matching between positions of $a$ and positions of $b$. Written out, it is a pair of equal-length strings over $\Sigma \cup \{-\}$ with no column consisting of two gaps.

The score of an alignment under a *linear* gap model is

$$
S = \sum_{\text{aligned pairs }(i,j)} \sigma(a_i, b_j) \;-\; g \cdot (\text{number of gap columns}),
$$

with $\sigma: \Sigma \times \Sigma \to \mathbb{R}$ a substitution score. Needleman and Wunsch (1970) gave the dynamic program for maximizing $S$ over all alignments; the modern form with explicit gap penalty is due to Sellers (1974) and, in the local-alignment variant, Smith and Waterman (1981).

The global recurrence, with $H(i,j)$ the best score of an alignment of the prefixes $a_{1..i}$ and $b_{1..j}$:

$$
H(i,j) = \max \begin{cases}
H(i-1, j-1) + \sigma(a_i, b_j) \\
H(i-1, j) - g \\
H(i, j-1) - g
\end{cases}
$$

with $H(i,0) = -ig$, $H(0,j) = -jg$. Smith-Waterman adds $0$ to the maximand and initializes the first row and column to zero, so that an alignment may begin and end anywhere; the optimal local alignment ends at the cell of maximal $H$ and is recovered by tracing back until a zero is reached. Both are $O(nm)$ time and, with full traceback, $O(nm)$ space.

Three variants matter in practice and are implemented by a change to the boundary conditions alone, which is why production aligners expose them as flags rather than separate code paths:

| Mode | First row/column | Score reported at | Used for |
|---|---|---|---|
| Global (NW) | $-ig$, $-jg$ | $H(n,m)$ | Comparing full-length homologs, consensus polishing |
| Local (SW) | $0$ | $\max_{i,j} H(i,j)$ | Database search, domain detection |
| Semi-global / glocal | $0$ in one sequence only | Last row or column max | Read-to-reference extension, adapter trimming |
| Overlap | $0$ on both, max on last row and column | Boundary max | Overlap-layout-consensus (Ch. 24) |

## Gap models

A linear gap penalty charges $g$ per gap column, which makes a 10 bp deletion ten times as improbable as a 1 bp deletion. Real indel length distributions are heavy-tailed: a single replication-slippage or transposon-insertion event produces a long gap at roughly the cost of a short one. Gotoh (1982) gave an $O(nm)$ algorithm for the *affine* model, in which a gap of length $\ell$ costs $o + \ell e$ (gap open plus per-base extension), by splitting the DP into three matrices:

$$
\begin{aligned}
E(i,j) &= \max\{\,H(i, j-1) - o - e,\; E(i, j-1) - e\,\} \\
F(i,j) &= \max\{\,H(i-1, j) - o - e,\; F(i-1, j) - e\,\} \\
H(i,j) &= \max\{\,H(i-1, j-1) + \sigma(a_i, b_j),\; E(i,j),\; F(i,j)\,\}
\end{aligned}
$$

$E$ is the best score of an alignment of the prefixes ending in a gap in $a$, $F$ the same for a gap in $b$. The three-matrix form is the universal substrate: BWA-MEM, minimap2, Bowtie2 and every protein search tool run some vectorized specialization of it.

A *convex* gap cost $w(\ell)$ with $w$ concave (for example $w(\ell) = o + e \log \ell$) fits indel length distributions better than affine, but the naive DP is $O(nm(n+m))$ because each cell must consider every gap length. Miller and Myers (1988) reduced this to $O(nm \log(n+m))$ using the candidate-list technique for concave costs; Waterman, Smith and Beyer (1976) had given the general $O(nm(n+m))$ form. Neither is used at genome scale. The practical compromise, introduced for long-read alignment by minimap2 (Li, 2018), is a **two-piece affine** cost,

$$
\gamma(\ell) = \min\{\,q + \ell\,e,\; \tilde{q} + \ell\,\tilde{e}\,\}, \qquad q + e < \tilde{q} + \tilde{e},\; e > \tilde{e},
$$

which is piecewise linear with two segments: the first piece prices short indels, the second prices long ones at a shallower slope so that a kilobase deletion is not penalized out of existence. It costs two extra DP matrices and captures most of the benefit of a true convex cost.

Failure mode of all affine models: they cannot distinguish a long deletion from a short one followed by a tandem duplication, and they systematically prefer to explain a complex rearrangement as one long gap plus mismatches. Structural variants are therefore not reliably recoverable from a pairwise alignment score, which is why SV callers (Ch. 42) work from split-read signatures and graph topology rather than from the alignment optimum.

## Substitution scores as log-odds

A substitution matrix is not a table of chemical similarity. It is a log-odds ratio under an explicit evolutionary model:

$$
\sigma(x, y) = \frac{1}{\lambda} \log \frac{p_{xy}}{f_x f_y},
$$

where $p_{xy}$ is the probability that an aligned pair of homologous residues is $(x,y)$ at a given divergence, $f_x$ the background frequency, and $\lambda$ a scaling constant chosen so the entries are convenient integers. The positive-score region of the matrix is exactly the set of pairs more likely under homology than under independence. A matrix implies a target divergence; aligning sequences at a different divergence with it is a model mismatch that no amount of algorithmic exactness repairs.

**PAM** (Dayhoff, Schwartz and Orcutt, 1978) fits a continuous-time Markov substitution process to closely related protein pairs (<15% divergence), yielding a 1-PAM rate matrix, then extrapolates by matrix exponentiation: PAM250 is the 1-PAM matrix raised to the 250th power. The extrapolation is the weak point. Substitution is not a stationary memoryless process over long times; site heterogeneity and structural constraint mean distant homologs do not look like the 250-fold composition of near ones. PAM250 consequently understates conservation at long divergence.

**BLOSUM** (Henikoff and Henikoff, 1992) avoids extrapolation by counting pairs directly in ungapped blocks of aligned protein families from the BLOCKS database. BLOSUM-$N$ is built from blocks in which sequences more than $N$% identical are clustered and down-weighted, so BLOSUM62 targets roughly 62% identity and BLOSUM45 targets remote homology. BLOSUM62 remains the BLAST default.

The derivation from counts is short enough to show in full:

```python
import numpy as np

AA = "ARNDCQEGHILKMFPSTWYV"
IDX = {a: i for i, a in enumerate(AA)}

def blosum_from_blocks(blocks, weights=None):
    """blocks: list of aligned blocks, each an (n_seq, block_len) array of
    single characters. weights: per-sequence weights produced by the
    clustering step. Returns the log-odds matrix in half-bit units."""
    pair = np.zeros((20, 20))                 # unordered pair counts, upper triangle
    for bi, block in enumerate(blocks):
        w = np.ones(block.shape[0]) if weights is None else weights[bi]
        for col in range(block.shape[1]):
            res = block[:, col]
            for i in range(len(res)):
                if res[i] not in IDX:
                    continue
                for j in range(i + 1, len(res)):
                    if res[j] not in IDX:
                        continue
                    x, y = sorted((IDX[res[i]], IDX[res[j]]))
                    pair[x, y] += w[i] * w[j]

    q = (pair + np.triu(pair, 1).T) / pair.sum()   # q_ij, symmetric, sums over
    diag = np.diag(q)                              # unordered pairs to 1
    f = 0.5 * (q.sum(axis=1) + diag)               # p_i = q_ii + (1/2) sum_{j!=i} q_ij
    expected = 2.0 * np.outer(f, f)                # e_ij = 2 p_i p_j for i != j
    np.fill_diagonal(expected, f * f)              # e_ii = p_i^2
    with np.errstate(divide="ignore", invalid="ignore"):
        s = 2.0 * np.log2(q / expected)            # lambda = 1/2 bit -> half bits
    return np.rint(np.where(np.isfinite(s), s, -4)).astype(int)
```

Two corrections to the published BLOSUM matrices are worth knowing because they bear on reproducibility. Styczynski et al. (2008) found that the clustering step in the original Henikoff program did not implement the described algorithm, and published corrected RBLOSUM matrices; their evaluation on ASTRAL40 1.69 found the corrected RBLOSUM64 performed *worse* than the original BLOSUM62. Hess et al. (2016, *BMC Bioinformatics* 17:189) found a further bug, integer truncation of the clustering threshold (at block length 93, a 62% threshold requires 57.66 identical residues and the code used 57, an effective threshold of 61.29%), and produced CorBLOSUM matrices. Across 51 benchmarks CorBLOSUM matched or beat its BLOSUM counterpart in about 75% of cases, rising to about 86% on SCOPe-derived ASTRAL releases from 2.01 onward, but original BLOSUM62 still dominated the corrected variants on most ASTRAL releases. The widely repeated claim that BLOSUM62's errors make it accidentally better is not supported once newer benchmarks are used; the honest summary is that the matrix is near a broad optimum and the bug moves it within that plateau.

For nucleotide alignment there is no equivalent empirical matrix. A match/mismatch pair $(+1, -x)$ implicitly encodes a divergence: under the log-odds reading, the mismatch penalty sets the expected identity at which alignment extension breaks even. BWA-MEM's defaults ($a{=}1$, $x{=}4$, $o{=}6$, $e{=}1$) target high-identity short reads; minimap2's long-read presets soften the mismatch penalty because PacBio CLR and ONT error rates place the break-even point much lower. Using short-read penalties on noisy long reads truncates alignments at the first error cluster, which is the single most common misconfiguration in long-read pipelines.

## Linear space and banding

Full traceback needs the whole $n \times m$ matrix. Hirschberg's divide-and-conquer (1975) computes the optimal alignment in $O(nm)$ time and $O(\min(n,m))$ space: score the first half forward and the second half backward in linear space, find the row-$n/2$ column where the two meet optimally, and recurse on the two quadrants. Myers and Miller (1988) extended it to affine gaps, where the split must also record which of $H$, $E$, $F$ the optimal path occupies at the midpoint. The recursion doubles the constant factor, which is why it is reserved for the long alignments where memory is binding.

Banding is the other classical reduction. If the optimal alignment is known a priori to deviate from a diagonal by at most $w$ columns, only a band of $2w+1$ cells per row need be computed, giving $O(nw)$ time and $O(w)$ space. Chao, Pearson and Miller (1992) analyzed the band-width requirement and the resulting loss of optimality. Banding is a heuristic with a hard failure mode: an indel longer than $w$ pushes the true path outside the band, and the returned alignment is not merely suboptimal but structurally wrong, typically replacing the indel with a run of mismatches. Practical aligners detect this with X-drop or Z-drop termination rather than trusting the band.

A banded Smith-Waterman-Gotoh kernel, as it appears in an extension step:

```rust
#[derive(Clone, Copy)]
pub struct Affine {
    pub match_score: i32,  // positive
    pub mismatch: i32,     // negative
    pub gap_open: i32,     // negative, charged once per gap
    pub gap_extend: i32,   // negative, charged per gap column
}

#[derive(Debug, Clone, Copy)]
pub struct Hit { pub score: i32, pub q_end: usize, pub t_end: usize }

/// Local alignment with affine gaps, restricted to a band of half-width `w`
/// around the main diagonal j == i. Time O(n * w), space O(w).
pub fn banded_sw_affine(q: &[u8], t: &[u8], p: Affine, w: usize) -> Hit {
    const NEG: i32 = i32::MIN / 2; // survives repeated addition of a penalty
    let bw = 2 * w + 1;

    // Band column c of row i corresponds to target position j = i + c - w.
    let mut h_prev = vec![0i32; bw];
    let mut e_prev = vec![NEG; bw];
    let mut h_cur = vec![0i32; bw];
    let mut e_cur = vec![NEG; bw];
    let mut best = Hit { score: 0, q_end: 0, t_end: 0 };

    for i in 1..=q.len() {
        // F (gap in the target) depends only on the current row, so it is
        // carried in a register as the row is swept left to right.
        let mut f = NEG;
        for c in 0..bw {
            let j_signed = i as isize + c as isize - w as isize;
            if j_signed < 1 || j_signed as usize > t.len() {
                h_cur[c] = 0;
                e_cur[c] = NEG;
                continue;
            }
            let j = j_signed as usize;

            let diag = h_prev[c];                                  // (i-1, j-1)
            let up_h = if c + 1 < bw { h_prev[c + 1] } else { NEG }; // (i-1, j)
            let up_e = if c + 1 < bw { e_prev[c + 1] } else { NEG };
            let left_h = if c > 0 { h_cur[c - 1] } else { NEG };     // (i, j-1)

            e_cur[c] = (up_h + p.gap_open + p.gap_extend).max(up_e + p.gap_extend);
            f = (left_h + p.gap_open + p.gap_extend).max(f + p.gap_extend);

            let sub = if q[i - 1] == t[j - 1] { p.match_score } else { p.mismatch };
            let h = (diag + sub).max(e_cur[c]).max(f).max(0);
            h_cur[c] = h;

            if h > best.score {
                best = Hit { score: h, q_end: i, t_end: j };
            }
        }
        std::mem::swap(&mut h_prev, &mut h_cur);
        std::mem::swap(&mut e_prev, &mut e_cur);
    }
    best
}
```

The scoring-only version above is what a seed-extension inner loop needs; full traceback requires storing a 2-bit direction per cell per matrix, $O(nw)$ bytes, or a Myers-Miller recursion over the band.

## The wavefront algorithm

Classical DP is indexed by matrix position and computes a score per cell. The wavefront reformulation (Marco-Sola, Moure, Moreto and Espinosa, *Bioinformatics*, 2021) inverts this: it is indexed by *score* and computes, for each score $s$ and each diagonal $k$, the furthest point on that diagonal reachable with cost $s$.

Let diagonal $k = h - v$, where $h$ indexes $a$ and $v$ indexes $b$, and let the *offset* $\tilde{M}_{s,k}$ be the largest $h$ such that an alignment of $a_{1..h}$ and $b_{1..v}$ with $v = h - k$ has cost $s$. With gap-affine costs (mismatch $x$, gap open $o$, gap extend $e$, match cost $0$) the recurrences are

$$
\begin{aligned}
\tilde{I}_{s,k} &= \max\{\tilde{M}_{s-o-e,\,k-1},\; \tilde{I}_{s-e,\,k-1}\} + 1 \\
\tilde{D}_{s,k} &= \max\{\tilde{M}_{s-o-e,\,k+1},\; \tilde{D}_{s-e,\,k+1}\} \\
\tilde{M}_{s,k} &= \max\{\tilde{M}_{s-x,\,k} + 1,\; \tilde{I}_{s,k},\; \tilde{D}_{s,k}\}
\end{aligned}
$$

followed by an *extend* step that advances each offset along its diagonal while characters match, at no cost. Alignment terminates when the offset on the final diagonal $k = n - m$ reaches $n$.

The complexity is $O(ns)$ time, where $s$ is the optimal score, and $O(s^2)$ memory for the stored wavefronts. For similar sequences, $s$ is small and the algorithm is effectively linear in length; the quadratic DP's work is independent of similarity. The crucial structural property is that the expensive part, extending along matching runs, is done with 64-bit word comparisons (eight characters at a time for 2-bit-packed DNA), and the recurrence itself has data dependencies simple enough that compilers auto-vectorize `wf_next` without hand-written intrinsics.

```rust
const NULL: i32 = i32::MIN;

#[derive(Clone, Copy)]
pub struct Penalties { pub x: i32, pub o: i32, pub e: i32 } // positive costs

#[derive(Clone)]
pub struct Wavefront {
    pub lo: i32,
    pub hi: i32,
    pub m: Vec<i32>,
    pub i: Vec<i32>,
    pub d: Vec<i32>,
}

impl Wavefront {
    fn new(lo: i32, hi: i32) -> Self {
        let n = (hi - lo + 1) as usize;
        Wavefront { lo, hi, m: vec![NULL; n], i: vec![NULL; n], d: vec![NULL; n] }
    }
}

/// Offset of component `comp` (0 = M, 1 = I, 2 = D) on diagonal `k` of the
/// wavefront at score `s`; NULL where the score or diagonal is out of range.
fn at(wfs: &[Option<Wavefront>], s: i32, k: i32, comp: u8) -> i32 {
    if s < 0 {
        return NULL;
    }
    match wfs.get(s as usize).and_then(|w| w.as_ref()) {
        None => NULL,
        Some(w) => {
            if k < w.lo || k > w.hi {
                return NULL;
            }
            let v = match comp { 0 => &w.m, 1 => &w.i, _ => &w.d };
            v[(k - w.lo) as usize]
        }
    }
}

/// Compute wavefront `s` from wavefronts s-x, s-o-e and s-e.
pub fn wf_next(wfs: &mut Vec<Option<Wavefront>>, s: i32, p: Penalties) {
    let (mut lo, mut hi) = (i32::MAX, i32::MIN);
    for src in [s - p.x, s - p.o - p.e, s - p.e] {
        if src < 0 {
            continue;
        }
        if let Some(Some(w)) = wfs.get(src as usize) {
            lo = lo.min(w.lo);
            hi = hi.max(w.hi);
        }
    }
    if lo > hi {
        wfs[s as usize] = None; // this score is unreachable
        return;
    }
    let (lo, hi) = (lo - 1, hi + 1);
    let mut w = Wavefront::new(lo, hi);
    for k in lo..=hi {
        let c = (k - lo) as usize;

        let ins = at(wfs, s - p.o - p.e, k - 1, 0).max(at(wfs, s - p.e, k - 1, 1));
        let ins = if ins == NULL { NULL } else { ins + 1 };

        let del = at(wfs, s - p.o - p.e, k + 1, 0).max(at(wfs, s - p.e, k + 1, 2));

        let sub = at(wfs, s - p.x, k, 0);
        let sub = if sub == NULL { NULL } else { sub + 1 };

        w.i[c] = ins;
        w.d[c] = del;
        w.m[c] = sub.max(ins).max(del);
    }
    wfs[s as usize] = Some(w);
}

/// Slide every offset forward over matching characters, free of charge.
pub fn wf_extend(w: &mut Wavefront, a: &[u8], b: &[u8]) {
    let (n, m) = (a.len() as i32, b.len() as i32);
    for k in w.lo..=w.hi {
        let c = (k - w.lo) as usize;
        let off = w.m[c];
        if off == NULL || off - k < 0 {
            continue;
        }
        let (mut h, mut v) = (off, off - k);
        while h < n && v < m && a[h as usize] == b[v as usize] {
            h += 1;
            v += 1;
        }
        w.m[c] = h;
    }
}

/// Optimal gap-affine alignment cost of `a` against `b`.
pub fn wfa_score(a: &[u8], b: &[u8], p: Penalties) -> i32 {
    let (n, m) = (a.len() as i32, b.len() as i32);
    let k_final = n - m;

    let mut w0 = Wavefront::new(0, 0);
    w0.m[0] = 0;
    wf_extend(&mut w0, a, b);
    let mut wfs: Vec<Option<Wavefront>> = vec![Some(w0)];

    let mut s = 0;
    loop {
        if at(&wfs, s, k_final, 0) >= n {
            return s;
        }
        s += 1;
        wfs.push(None);
        wf_next(&mut wfs, s, p);
        if let Some(w) = wfs[s as usize].as_mut() {
            wf_extend(w, a, b);
        }
    }
}
```

Reported throughput against quadratic baselines, from the WFA paper's single-thread benchmarks on an Intel Xeon Platinum 8160 with BWA-MEM penalties ($x{=}4$, $o{=}6$, $e{=}2$): on 100 kbp simulated sequences at 1% divergence, WFA took 8.49 s versus 2146 s for KSW2-Z2, and on 10 kbp at 1% divergence 0.43 s versus 188.4 s. Edlib, which solves unit-cost edit distance rather than gap-affine alignment, was faster than WFA on the longest and most divergent inputs (6.95 s versus 8.49 s at 100 kbp / 1%, and 19.34 s versus 102 s at 100 kbp / 5%). The comparison is not like-for-like and the authors say so; the useful reading is that WFA's advantage is over *gap-affine* quadratic DP, not over edit-distance bit-parallelism.

**WFA-Adapt** is the heuristic variant: after each wavefront, compute each point's remaining distance $d_k$ to $(n,m)$, find the minimum over the wavefront, and discard points lagging more than a threshold behind it (the paper used $\mathrm{WF}_{\mathrm{diff}} = 50$, triggered once the wavefront reaches $\mathrm{WF}_{\min} = 10$). This bounds both time and memory and is no longer exact. It is the version deployed in production, and its failure mode is the familiar one: a long indel appears as a lagging point and gets pruned.

The $O(s^2)$ memory is WFA's real limitation: at 10 kbp with 20% divergence the original WFA used 269.6 MB against WFA-Adapt's 10.7 MB, and WFA-high failed outright at 1 Mbp with 20% error. **BiWFA** (Marco-Sola, Eizenga, Guarracino, Paten, Garrison and Moreto, *Bioinformatics*, 2023) fixes this by running wavefronts from both ends and meeting in the middle, recursing Hirschberg-style, giving $O(ns)$ time with $O(s)$ memory, which improves on the previous best gap-affine space bound of $O(n)$ from Myers-Miller. Reported against KSW2-Z2 on simulated data: 32-1000x less memory and 1.4-4.7x faster. Against the original WFA on real long reads: 2954x less memory on a MinION dataset and 607x on PromethION, at similar or better speed. BiWFA is 1.25-2x *slower* than WFA on sequences up to 1 kbp and begins to win around 30 kbp, so short-read pipelines keep the original.

## Bit-parallel edit distance

When the cost model is unit edit distance, a different exploitation of word parallelism applies. Myers (1999) observed that the DP column differences $\Delta H, \Delta V \in \{-1, 0, +1\}$ can be encoded as bit vectors, and that one column's update is a fixed sequence of about 17 word operations, independent of alphabet size. This yields $O(nm/w)$ time with $w$ the machine word size, a 64-fold reduction with no approximation. Edlib (Šošić and Šikić, 2017) implements this with banding and is the reference tool for pure edit distance.

The restriction is severe and often overlooked: bit-parallelism of this kind needs the per-cell score deltas to come from a small fixed set, which holds for unit costs and (with the BitPAl extension of Loving, Hernandez and Benson) for some linear-gap schemes, but not for affine gaps or for a general substitution matrix. Tools that report edit distance are solving a different problem from tools that report an affine-gap score, and a pipeline that compares their outputs is comparing apples to oranges.

## SIMD on the CPU

Three vectorization layouts for Smith-Waterman have been used:

- **Anti-diagonal** (Wozniak, 1997). Cells on an anti-diagonal are mutually independent, so a vector can hold $V$ of them. Memory access is strided, which costs cache efficiency, and the substitution scores must be gathered per lane.
- **Striped** (Farrar, 2007). The query is split into $V$ segments and lane $\ell$ holds position $\ell \cdot (\lceil n/V \rceil) + i$. The query profile is precomputed once per query, so substitution scores are a contiguous vector load. The $F$ (horizontal gap) dependency is handled by a lazy correction loop that runs only when a gap propagates across a segment boundary, which is rare at typical penalties. Striped is the fastest intra-sequence layout and underlies SSW, Parasail and the ungapped filters in DIAMOND.
- **Inter-sequence**. One lane per *database sequence*, with the same query position processed in all lanes. There is no intra-sequence dependency at all, so no $F$ correction, but sequences must be padded to a common length. SWIPE (Rognes, 2011) established this for protein database search, and HH-suite3 uses the same layout to align one query profile HMM against 4 (SSE2) or 8 (AVX2) target HMMs at once.

Saturating arithmetic is the other half of the engineering. An 8-bit lane gives 16-way (SSE) or 32-way (AVX2) parallelism but saturates at score 255; production code runs 8-bit first and recomputes in 16-bit on overflow. DIAMOND's banded SWIPE does exactly this and reports 80-90% register load efficiency on large databases.

Suzuki and Kasahara (2018) removed the saturation problem for the gapped case with a **difference recurrence**: track the differences between adjacent DP cells rather than absolute scores. Differences are bounded by the penalty magnitudes regardless of the alignment's total score, so 8-bit lanes stay valid for arbitrarily long alignments. minimap2's `ksw2_extd2_sse` implements this and achieves 16-way vectorization where the traditional formulation falls to 4-way once the score exceeds 32,767; global alignment is reported at 3x Parasail's 4-way speed, and with a 1000 bp band considerably faster than Edlib.

## GPU implementations

GPUs suit alignment badly in one respect and well in another. Badly: the DP recurrence is sequential along one axis, branch-heavy, and memory-bound at the traceback. Well: database search is embarrassingly parallel across target sequences, and the kernel is pure integer arithmetic.

CUDASW++4.0 (Schmidt, Kallenborn, Chacon and Hundt, *BMC Bioinformatics*, 2024) is the current reference for protein database search. It abandons the query profile of CUDASW++3.0 in favor of a substitution table in shared memory, communicates between threads with warp shuffles rather than shared or local memory, tiles the DP matrix so long sequences can be processed in pieces, and partitions the database by sequence length so each length class gets a specialized kernel. It uses `half2`, `float`, `int32` and `s16x2` arithmetic, including Hopper's DPX instructions for the `s16x2` path. Measured peak kernel throughput: 5.71 TCUPS on H100 (s16x2 with DPX), 5.01 TCUPS on L40S (half2), 1.94 TCUPS on A100. On real databases on H100: up to 4.0 TCUPS against Swiss-Prot, 4.6 against UniRef50, 4.7 against TrEMBL. Averaged over UniRef50 queries, it reported 16.2x over CUDASW++3.0, 38.5x over SW#DB, 134x over ADEPT (which could not handle queries longer than 1000 residues), 4.9x over CPU SWIPE and 8.5x over SWIMM2.0.

Where GPU alignment fails: throughput figures are for *scoring*, and traceback is where the memory hierarchy bites. A full Smith-Waterman traceback needs $O(nm)$ direction bits, which exceeds GPU memory for long sequences, so GPU aligners either score only (adequate for database search, where traceback is needed for a handful of survivors) or restrict to narrow bands. A second failure is load imbalance: length-sorted database partitioning is a workaround for the fact that a warp runs at the speed of its longest sequence. For the broader algorithm-architecture co-design literature, including FPGA and processing-in-memory designs and pre-alignment filtering, see Ch. 19.

## Where pairwise alignment fails

An optimal alignment always exists, including between unrelated sequences. Smith-Waterman on two random sequences returns a positive-scoring local alignment whose length grows as $\log(nm)$; the score distribution is Gumbel, and the statistical machinery that converts a raw score into an E-value (Karlin and Altschul, 1990) is what separates signal from this background. That machinery is developed in Ch. 21 because it is inseparable from database search, where the multiple-testing correction is the whole point.

Three further limits set the boundary of what a pairwise score can tell you:

**Low-complexity and compositionally biased regions.** A poly-glutamine tract aligns to any other poly-glutamine tract with a high score and no evolutionary meaning. Masking (SEG, tantan, DUST) is not optional preprocessing but part of the model; DIAMOND v2 switched from SEG to tantan, and its `--comp-based-stats 3` restores BLASTP-style SEG masking for comparability.

**The optimal alignment is not the posterior.** The maximal-score path is one sample from a distribution whose entropy is high in gap-rich regions. Pair-HMM posterior decoding (Durbin, Eddy, Krogh and Mitchison, 1998) computes per-column alignment probabilities and is the basis of the maximum-expected-accuracy alignments used in ProbCons and Muscle5 (Ch. 22) and of the read-haplotype likelihoods in GATK HaplotypeCaller (Ch. 38). A single reported alignment carries no confidence information, and downstream tools that treat it as ground truth inherit undeclared uncertainty.

**Scale.** Quadratic DP, even at 5 TCUPS, cannot compare all pairs in a protein database of $10^9$ sequences, let alone all pairs of reads in a sequencing run. Everything beyond a few million comparisons requires either seeding (Ch. 21, Ch. 23) or sketching (Ch. 28). Pairwise alignment is the verification step at the bottom of those pipelines, not the search itself.
