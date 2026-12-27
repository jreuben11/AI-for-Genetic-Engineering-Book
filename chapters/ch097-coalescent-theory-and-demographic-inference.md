# Chapter 97 - Coalescent Theory and Demographic Inference

- [Kingman's coalescent as a limit](#kingmans-coalescent-as-a-limit)
- [Variable population size is a time change](#variable-population-size-is-a-time-change)
- [Recombination, the ARG, and the SMC family](#recombination-the-arg-and-the-smc-family)
- [PSMC: one diploid genome as a hidden Markov model](#psmc-one-diploid-genome-as-a-hidden-markov-model)
- [MSMC, MSMC2, and what a cross-coalescence rate is not](#msmc-msmc2-and-what-a-cross-coalescence-rate-is-not)
- [SMC++: the spectrum where linkage is uninformative](#smc-the-spectrum-where-linkage-is-uninformative)
- [Site-frequency-spectrum methods](#site-frequency-spectrum-methods)
- [What the spectrum cannot determine](#what-the-spectrum-cannot-determine)
- [The SFS–SMC discordance](#the-sfssmc-discordance)
- [Inferring the ARG](#inferring-the-arg)
- [The tree sequence, and statistics that read branches](#the-tree-sequence-and-statistics-that-read-branches)
- [Failure modes](#failure-modes)

Demographic inference asks what sequence of population sizes, splits and migration rates makes the observed pattern of genetic variation most probable. It is answered through genealogies: a history of population size acts not on DNA but on the rate at which ancestral lineages find common ancestors, and the resulting genealogy is what mutation decorates. Every method below compromises over the same intractable object — the joint genealogy of a recombining genome — and the compromise determines where the method is informative and where its output is an artefact. Selection as a confounder of demography belongs here; demography as a confounder of selection is Ch. 96. Simulators as training-data generators are Ch. 98, ancient DNA and f-statistics Ch. 99, ARG-based association testing Ch. 100, phasing Ch. 46.

## Kingman's coalescent as a limit

Take a Wright–Fisher population of *N* diploid individuals, hence 2*N* gene copies, each sampling its parent uniformly and independently from the previous generation. Two distinct lineages share a parent with probability 1/(2*N*), so for *k* lineages the probability that some pair coalesces in one generation is $\binom{k}{2}/(2N) + O(N^{-2})$, the correction covering triple and simultaneous mergers. Measuring time in units of 2*N* generations and letting *N* → ∞ with *k* fixed, the correction vanishes, the geometric waiting time converges to an exponential, and the process becomes Kingman's coalescent (1982, *Stoch. Process. Appl.* 13:235): *k* lineages wait an exponential time of rate $\binom{k}{2}$, then a uniformly chosen pair merges.

Two consequences follow. The time to the most recent common ancestor is $T_{\text{MRCA}} = \sum_{k=2}^{n} T_k$ with $\mathbb{E}[T_k] = 2/(k(k-1))$, so $\mathbb{E}[T_{\text{MRCA}}] = 2(1 - 1/n)$ coalescent units, or $4N(1-1/n)$ generations — bounded above by 4*N* however large the sample. The total branch length $L = \sum_{k=2}^{n} k\,T_k$ has $\mathbb{E}[L] = 2\sum_{j=1}^{n-1} 1/j$, which grows logarithmically, giving Watterson's $\mathbb{E}[S] = \theta a_{n-1}$ with $\theta = 4N\mu$, against $\mathbb{E}[\pi] = \theta$ for mean pairwise difference. The asymmetry — TMRCA saturating, branch length growing — is why large samples buy resolution about the recent past and almost none about the deep past.

```python
import numpy as np

def kingman(n, rng):
    """Exact Kingman coalescent for n lineages. Times in units of 2N generations.

    Returns waiting times t[k] for the interval with k lineages (index k-2),
    so TMRCA = t.sum() and total branch length = sum_k k * t[k].
    """
    k = np.arange(n, 1, -1)                       # n, n-1, ..., 2
    rates = k * (k - 1) / 2.0
    return k, rng.exponential(1.0 / rates)

def tree_summaries(n, reps, rng):
    tmrca = np.empty(reps)
    total = np.empty(reps)
    for i in range(reps):
        k, t = kingman(n, rng)
        tmrca[i] = t.sum()
        total[i] = (k * t).sum()
    return tmrca, total

n, rng = 20, np.random.default_rng(7)
tmrca, total = tree_summaries(n, 200_000, rng)
print(tmrca.mean(), 2 * (1 - 1 / n))              # 1.899  1.900
print(total.mean(), 2 * np.sum(1.0 / np.arange(1, n)))  # 7.095  7.098

# Segregating sites: Poisson(theta/2 * L) with theta = 4*N*mu per locus.
theta = 5.0
S = rng.poisson(theta / 2.0 * total)
print(S.mean(), theta * np.sum(1.0 / np.arange(1, n)))  # 17.74  17.75
```

The limit assumes a large population, neutrality, panmixia, finite offspring-number variance, and a sample small relative to the population. Modern cohorts break the last: when *n* is an appreciable fraction of *N*, simultaneous and multiple mergers in a single generation stop being negligible, rare-variant counts are distorted, and the discrete-time Wright–Fisher process must be simulated directly for the recent past (Bhaskar, Clark and Song, *Proc. Natl. Acad. Sci. U.S.A.* 2014).

## Variable population size is a time change

A history *N*(*t*) needs no new process. The pairwise coalescence rate at time *t* back is 1/(2*N*(*t*)) per generation, so defining the coalescent intensity

$$\tau(t) = \int_0^t \frac{ds}{2N(s)}$$

turns the process in τ into the standard coalescent with constant rate. Simulation is therefore: draw standard exponentials in τ, then invert. Every intuition about demographic inference follows from the shape of that inversion. Where *N* is small, τ accumulates quickly, so a short interval of real time holds a large amount of coalescent time and many lineages merge inside it — a bottleneck compresses coalescence into a window, truncating the genealogy and skewing the spectrum toward rare variants. Where *N* is large, τ barely advances and the interval is nearly invisible. Resolution is resolution in τ, not in years, which is why the recent past of a large population and the deep past of any population are both hard.

```python
import numpy as np

def coalescent_times(n, breakpoints, sizes, rng):
    """Coalescent with piecewise-constant diploid size.

    breakpoints: strictly increasing epoch start times in generations, first is 0.
    sizes: diploid N in each epoch. Returns coalescence times in generations.
    """
    breakpoints = np.asarray(breakpoints, float)
    sizes = np.asarray(sizes, float)
    # Cumulative intensity at each breakpoint: tau(t) = int_0^t ds / (2N(s)).
    widths = np.diff(breakpoints)
    tau_nodes = np.concatenate([[0.0], np.cumsum(widths / (2.0 * sizes[:-1]))])

    def invert(tau):
        j = np.searchsorted(tau_nodes, tau, side="right") - 1
        j = np.clip(j, 0, len(sizes) - 1)
        return breakpoints[j] + (tau - tau_nodes[j]) * 2.0 * sizes[j]

    tau, times = 0.0, []
    for k in range(n, 1, -1):
        tau += rng.exponential(2.0 / (k * (k - 1)))
        times.append(invert(tau))
    return np.array(times)

rng = np.random.default_rng(0)
# Constant 20,000; bottleneck to 500 between 1,000 and 1,200 generations ago.
bp = [0.0, 1_000.0, 1_200.0]
flat = coalescent_times(50, bp, [20_000, 20_000, 20_000], rng)
neck = coalescent_times(50, bp, [20_000, 500, 20_000], rng)
inside = lambda t: np.mean((t > 1_000) & (t < 1_200))
print(inside(flat), inside(neck))   # 0.0  0.408 : 40% of mergers in a 200-gen window
```

## Recombination, the ARG, and the SMC family

With recombination the genealogy is no longer a tree. Hudson's coalescent with recombination (1983, *Theor. Popul. Biol.* 23:183) runs backwards over lineages each carrying a set of ancestral segments: recombination at rate *r* per unit length splits a lineage into two carrying complementary segments, and common-ancestor events merge any two. The lineage count is not monotone, lineages can carry non-contiguous ancestral material separated by *trapped non-ancestral material*, and the resulting ancestral recombination graph contains the local tree at every position plus the recombination events relating adjacent trees (Griffiths and Marjoram, 1997).

The full ARG likelihood is intractable. The classical Kuhner–Yamato–Felsenstein formulation assigns a probability to each recombination and common-ancestor event and to each inter-event waiting time, so it requires knowing exactly which events occurred and when, and the likelihood of *data* then means integrating over every ARG compatible with it. Neither simulators nor inference methods ordinarily supply that detail; msprime's `record_full_arg` exists to (Baumdicker et al., 2022, *Genetics* 220:iyab229).

McVean and Cardin (2005, *Phil. Trans. R. Soc. B* 360:1387) made the sequence of local trees Markov along the genome. Backwards in time the restriction is simple: common-ancestor events are permitted only between lineages carrying *overlapping* ancestral material. That forbids events producing trapped non-ancestral material, so the SMC overestimates the number of independent ancestors of a sample and underestimates long-range linkage disequilibrium. The SMC′ (Marjoram and Wall, 2006, *BMC Genet.* 7:16) additionally allows exactly adjacent, non-overlapping segments to merge, restoring the "diamonds" in which a recombination is immediately undone by recoalescence with the same lineage — so a recombination under SMC′ need not change the local tree.

Loay et al. (bioRxiv 10.64898/2026.09.01.748538) generalise this to SMC(*k*): each lineage carries a genomic *hull* spanning its leftmost to rightmost ancestral segment, and a common-ancestor event is permitted when two hulls lie within distance *k*. SMC(0) is the standard SMC, SMC(1) the SMC′, and SMC(*L*) recovers the full process. Their verdict is worth taking literally. The consensus that the SMC′ is highly accurate "is entirely based on comparisons of two-locus measures of LD", and their Discussion states that "this agreement does not extend uniformly to the structure of the ARG as a whole: low-*k* approximations systematically reduce the genomic persistence of ancestral lineages". Unary and binary node spans are shorter under low *k*, and `tscompare` matched-span similarity to exact ARGs rises monotonically with *k*. Yet for the task they tested — a parametric bootstrap of a piecewise-constant *N*<sub>e</sub> history for a South African *Drosophila melanogaster* population — increasing *k* changed the estimated uncertainty only modestly, leading them to conclude that "there is no single useful definition of the accuracy of an SMC approximation": which structural properties matter belongs to the analysis, not the model. One chromosome-scale bootstrap replicate for *D. melanogaster* chromosome 2R took about 2.6 minutes under SMC(1) against an estimated 17.6 hours under the exact process, but SMC(*k*) scales linearly in sample size where the exact algorithm scales logarithmically, so the advantage belongs to long sequences with large recombination rates and modest samples.

```python
import msprime, numpy as np

def node_spans(ts):
    """Mean unary and binary genomic span per ancestral node."""
    unary = np.zeros(ts.num_nodes)
    binary = np.zeros(ts.num_nodes)
    for tree in ts.trees():
        span = tree.span
        for u in tree.nodes():
            c = tree.num_children(u)
            if c == 1:
                unary[u] += span
            elif c >= 2:
                binary[u] += span
    internal = np.array([ts.node(u).time > 0 for u in range(ts.num_nodes)])
    return unary[internal].mean(), binary[internal].mean()

kwargs = dict(samples=2, sequence_length=1_000_000, recombination_rate=1e-8,
              population_size=1_000_000, random_seed=11,
              coalescing_segments_only=False, stop_at_local_mrca=False)
for label, model in [("CwR", msprime.StandardCoalescent()),
                     ("SMC'", msprime.SmcPrimeApproxCoalescent()),
                     ("SMC",  msprime.SmcApproxCoalescent()),
                     ("SMC(1kb)", msprime.SMCK(1_000))]:
    ts = msprime.sim_ancestry(model=model, **kwargs)
    u, b = node_spans(ts)
    print(f"{label:9s} trees={ts.num_trees:6d} unary={u:9.0f} binary={b:9.0f}")
```

Both flags matter: by default msprime discards the locally unary portions of nodes and stops each local tree at its MRCA, erasing exactly the structure the approximations differ in.

That structure also carries what is needed to compute a likelihood. Bisschop, Kelleher and Ralph (*Genetics* 2026, 232:iyaf103; bioRxiv 10.1101/2025.02.24.639977) give a backwards-time derivation of the SMC yielding a likelihood for a general class of ARGs, decomposed into per-node and per-edge contributions and linear in the number of edges. Explicit recombination nodes turn out to be unnecessary: the locally unary portions of common-ancestor nodes constrain each recombination to lie between the child and the more recent of its parents, and integrating over that interval reproduces the likelihood exactly. Removing recombination nodes leaves the likelihood-ratio curve indistinguishable from the full ARG, and removing 25% of internal nodes to create polytomies has negligible effect, provided unary nodes are retained — removing those biases the recombination-rate estimate. On a tsinfer+tsdate ARG the curve's minimum still lands near the true rate, which matters because tsinfer does not estimate recombination events at all.

## PSMC: one diploid genome as a hidden Markov model

Li and Durbin (2011, *Nature* 475:493) turned the SMC into an inference engine on a single diploid genome. The two haplotypes of one individual give a pairwise local tree at every position, fully described by its TMRCA. Discretise TMRCA into *K* intervals: the hidden state is the interval containing the local TMRCA, the transition kernel between adjacent positions is the SMC′ recombination-and-recoalescence process, and the emission is whether a 100 bp bin contains at least one heterozygous site, probability $1 - e^{-2\mu_{\text{bin}} t}$ at TMRCA *t*. The scaled coalescence rate in each interval and the recombination rate are fitted by Baum–Welch, each EM step a forward–backward pass over the whole genome.

```python
import numpy as np

def psmc_kernel(boundaries, lam, rho, grid=200):
    """Discretised pairwise SMC' transition matrix and emission probabilities.

    boundaries: K+1 interval edges in coalescent units (last may be np.inf).
    lam:        coalescence rate per interval (1 for the standard coalescent).
    rho:        scaled recombination rate per bin, 2*N*r*bin_size.
    Returns (K,K) row-stochastic transition matrix and (K,) P(heterozygous bin).
    """
    b = np.asarray(boundaries, float)
    K = len(b) - 1
    hi = np.where(np.isinf(b[1:]), b[:-1] + 1.0 / lam, b[1:])

    # Cumulative intensity at interval edges, and the coalescent density.
    cum = np.concatenate([[0.0], np.cumsum(lam * (hi - b[:-1]))])
    def pdf(t):                       # density of TMRCA at time t
        j = np.clip(np.searchsorted(b[:-1], t, side="right") - 1, 0, K - 1)
        return lam[j] * np.exp(-(cum[j] + lam[j] * (t - b[j])))
    def surv(t):                      # P(TMRCA > t)
        j = np.clip(np.searchsorted(b[:-1], t, side="right") - 1, 0, K - 1)
        return np.exp(-(cum[j] + lam[j] * (t - b[j])))

    # Interval-conditional quadrature nodes, weighted by the coalescent prior.
    nodes = [np.linspace(b[i], hi[i], grid) for i in range(K)]
    w = [pdf(x) for x in nodes]
    w = [wi / wi.sum() for wi in w]
    tbar = np.array([(x * wi).sum() for x, wi in zip(nodes, w)])

    P = np.zeros((K, K))
    for i in range(K):
        for t, wt in zip(nodes[i], w[i]):
            # Recombination somewhere on the local tree of total length 2t.
            p_rec = -np.expm1(-rho * 2.0 * t)
            if p_rec <= 0.0:
                P[i, i] += wt
                continue
            # Breakpoint height u ~ U(0, t); recoalescence from u under SMC'.
            u = np.linspace(0.0, t, grid)
            du = t / (grid - 1)
            for j in range(K):
                lo_j, hi_j = b[j], min(hi[j], np.inf)
                # P(recoalesce in interval j | floating from u):
                #   survive from u to max(u, lo_j), then coalesce before hi_j.
                a = np.maximum(u, lo_j)
                mass = np.where(hi_j > a,
                                surv(a) / surv(u) * (1.0 - np.exp(
                                    -lam[j] * (np.minimum(hi_j, 1e12) - a))),
                                0.0)
                P[i, j] += wt * p_rec * np.trapezoid(mass, dx=du) / t
            P[i, i] += wt * (1.0 - p_rec)
    P /= P.sum(axis=1, keepdims=True)
    return P, tbar
```

The `-p` pattern is the interface to the discretisation, and a modelling decision rather than a tuning knob. The canonical human setting `-p "4+25*2+4+6"` groups 64 atomic intervals into 28 free parameters, one spanning the first four, twenty-five spanning two each, one four, one the last six. The documented criterion is that `-p` and `-t` be chosen so that after about twenty EM iterations at least roughly ten recombination events are inferred within each parameter's span, with the warning that "impropriate settings may lead to overfitting". Grouping is heaviest at the ends, where the data are thinnest.

```bash
# Diploid consensus -> psmcfa (one character per 100 bp bin: het or not).
bcftools mpileup -C50 -f ref.fa sample.bam \
  | bcftools call -c - \
  | vcfutils.pl vcf2fq -d 10 -D 60 | gzip > diploid.fq.gz
utils/fq2psmcfa -q20 diploid.fq.gz > diploid.psmcfa

psmc -N25 -t15 -r5 -p "4+25*2+4+6" -o diploid.psmc diploid.psmcfa

# Bootstrap: split into 5 Mb segments and resample with replacement.
utils/splitfa diploid.psmcfa > split.psmcfa
seq 100 | xargs -P 16 -I{} \
  psmc -N25 -t15 -r5 -b -p "4+25*2+4+6" -o round-{}.psmc split.psmcfa
cat diploid.psmc round-*.psmc > combined.psmc
utils/psmc_plot.pl -u 1.25e-8 -g 29 -p combined combined.psmc
```

Both ends of a PSMC curve are unidentifiable, for different reasons. Recently, two haplotypes from one individual have had almost no opportunity to coalesce, so few inferred local trees are young, the recombination events separating adjacent trees are too sparse to constrain the rates, and the branches are too short to carry mutations. Anciently, only two lineages remain, so the residual hazard beyond roughly 4*N* generations is tiny and the likelihood surface flat: the last `-p` block absorbs everything older. Neither limit is a confidence interval — the curve has a definite value there, it simply is not informed by data, and plotting it anyway is a standing source of over-reading. Low coverage compounds the recent end by losing heterozygotes, which acts exactly like a lower mutation rate; the documentation calls failing to correct for this "the most common pitfall".

The forward pass is a genome-scale inner loop — tens of millions of bins per chromosome, re-run every EM iteration — and needs scaling to avoid underflow.

```rust
//! Scaled forward pass for a discretised coalescent HMM over one chromosome.
//! States are TMRCA intervals; observations are per-bin heterozygosity.

pub struct CoalHmm {
    pub k: usize,
    pub trans: Vec<f64>,   // k * k, row-major: trans[i * k + j] = P(i -> j)
    pub p_het: Vec<f64>,   // k, probability a bin is heterozygous in state i
    pub init: Vec<f64>,    // k, stationary distribution over TMRCA intervals
}

impl CoalHmm {
    #[inline]
    fn emit(&self, state: usize, het: bool) -> f64 {
        if het { self.p_het[state] } else { 1.0 - self.p_het[state] }
    }

    /// Log-likelihood of the observation sequence, with per-bin rescaling.
    /// `obs` is one bit per bin; missing bins are passed as emission 1.0 by the
    /// caller filtering them out, since an uncalled bin carries no information.
    pub fn log_likelihood(&self, obs: &[bool]) -> f64 {
        let k = self.k;
        let (mut alpha, mut next) = (vec![0.0f64; k], vec![0.0f64; k]);
        let mut loglik = 0.0f64;

        for i in 0..k {
            alpha[i] = self.init[i] * self.emit(i, obs[0]);
        }
        let mut scale: f64 = alpha.iter().sum();
        for a in alpha.iter_mut() { *a /= scale; }
        loglik += scale.ln();

        for &het in &obs[1..] {
            next.iter_mut().for_each(|v| *v = 0.0);
            // Dense k x k product; k is 20-64 so this fits in cache and the
            // compiler vectorises the inner accumulation.
            for i in 0..k {
                let a = alpha[i];
                if a == 0.0 { continue; }
                let row = &self.trans[i * k..(i + 1) * k];
                for j in 0..k {
                    next[j] += a * row[j];
                }
            }
            for j in 0..k {
                next[j] *= self.emit(j, het);
            }
            scale = next.iter().sum();
            debug_assert!(scale > 0.0, "all states extinguished at a bin");
            for j in 0..k { next[j] /= scale; }
            loglik += scale.ln();
            std::mem::swap(&mut alpha, &mut next);
        }
        loglik
    }
}
```

## MSMC, MSMC2, and what a cross-coalescence rate is not

PSMC's recent-time blindness follows from having two lineages. MSMC (Schiffels and Durbin, 2014, *Nat. Genet.* 46:919) tracks the *first* coalescence among 2*M* phased haplotypes, which happens progressively more recently as *M* grows, buying recent resolution at the cost of discarding everything after the first merger. Wang et al. (2020, *PLoS Genet.* 16:e1008552) report coverage from roughly 10 kya to 3 Mya with two haplotypes, to about 3 kya with four, and to about 1 kya with eight.

Across two populations MSMC estimates three rates — within each and between them — and the *relative cross-coalescence rate*, $2\lambda_{12}/(\lambda_{11}+\lambda_{22})$, is conventionally read at its midpoint as a divergence time. The method's own authors warn against this: Wang et al. call the midpoint a heuristic, then state that "other important aspects of population separation, like post-split or archaic admixture, are non-trivially encoded" in the curve, so that "it is difficult to interpret the cross-coalescence rate in terms of actual historical events". Their simulations make it concrete: an archaic-admixture scenario produces two features, one at the split and one at the archaic divergence, which no single midpoint can represent. MSMC-IM reparameterises the curve as a cumulative migration probability meant to be read more directly.

MSMC2 replaces first coalescence with the pairwise model applied to all pairs and combined as a composite likelihood. The pairwise model is exact within the SMC′ framework, whereas MSMC "uses approximations that cause biases in rate estimates for larger number of haplotypes"; MSMC2 keeps the recent resolution and extends the usable depth.

```bash
# Phased per-chromosome input with a callable mask (Ch. 46 for phasing).
for c in $(seq 1 22); do
  generate_multihetsep.py --chr $c \
    --mask ind1.chr$c.mask.bed.gz --mask ind2.chr$c.mask.bed.gz \
    --mask mappability.chr$c.bed.gz \
    ind1.chr$c.vcf.gz ind2.chr$c.vcf.gz > chr$c.multihetsep.txt
done

# Within-population size history from all pairs among 8 haplotypes.
msmc2 -t 16 -p 1*2+25*1+1*2+1*3 -o pop1 -I 0,1,2,3,4,5,6,7 chr*.multihetsep.txt

# Cross-population: three runs, then combine into a cross-coalescence rate.
msmc2 -t 16 -I 0,1,2,3        -o within1 chr*.multihetsep.txt
msmc2 -t 16 -I 4,5,6,7        -o within2 chr*.multihetsep.txt
msmc2 -t 16 -I 0-4,0-5,1-4,1-5,2-6,2-7,3-6,3-7 -s -o cross chr*.multihetsep.txt
combineCrossCoal.py cross.final.txt within1.final.txt within2.final.txt > rccr.txt
```

## SMC++: the spectrum where linkage is uninformative

Terhorst, Kamm and Song (2017, *Nat. Genet.* 49:303) address PSMC's recent-time weakness from the other side. The hidden state stays the TMRCA of a single *distinguished* pair of haplotypes, so the transition kernel remains the tractable pairwise one; the emission is enlarged to the pair (derived-allele count in the distinguished individual, derived-allele count among the remaining undistinguished haplotypes), whose distribution conditional on the distinguished TMRCA is the *conditioned* SFS. Summing it over rows recovers the ordinary spectrum on the undistinguished sample, so the method is the SMC likelihood multiplied by spectrum information from however many extra genomes exist — and that spectrum is informative about exactly the recent coalescences a pair of haplotypes cannot see. Because neighbouring sites' undistinguished counts are correlated, the full conditioned SFS is emitted only every *k*-th site, *k* = 400*n* in the published analyses.

*N*<sub>e</sub>(*t*) is a cubic spline penalised by the integral of its squared second derivative, which "effectively trades a small amount of bias for greatly reduced variance" and, by the authors' own admission, "tends to smooth over abrupt changes in the historical effective population size" — a sharp bottleneck in an SMC++ curve is always wider and shallower than the truth. The method takes unphased input and is reported "insensitive to phasing errors": at 1% switch error, MSMC's recent estimates diverged by orders of magnitude while SMC++ was unaffected, and a hundred human genomes take about an hour. Split times assume no post-split gene flow, and the mutation rate must be supplied because the conditioned SFS depends on it.

```bash
smc++ vcf2smc --mask callable.bed.gz -d NA12878 NA12878 \
  chr1.vcf.gz pop1.chr1.smc.gz 1 pop1:NA12878,NA12891,NA12892,NA12889
# Repeat per distinguished individual: the composite likelihood averages over
# which pair is distinguished, which is what removes that pair's idiosyncrasy.

smc++ estimate --timepoints 50 100000 --spline cubic \
  --regularization-penalty 6.0 -o out/ 1.25e-8 pop1.chr*.smc.gz

smc++ split -o split/ pop1/model.final.json pop2/model.final.json \
  pop1.chr*.smc.gz pop2.chr*.smc.gz joint.chr*.smc.gz
```

## Site-frequency-spectrum methods

The SFS discards linkage and keeps only the count of sites at each derived allele frequency. Its dimension depends on the sample rather than the genome, it is trivially parallel to compute, and for a parametric model the expected spectrum follows without simulation. The three routes to that expectation fail differently.

| Tool | Expectation of the SFS computed by | Consequence |
|---|---|---|
| ∂a∂i (Gutenkunst et al., 2009, *PLoS Genet.* 5:e1000695) | Wright–Fisher diffusion on a finite-difference grid, extrapolated over resolutions | ≤ 3 populations; grid cost exponential in their number |
| `moments` (Jouganous et al., 2017, *Genetics*) | moments of the frequency density through a linear ODE system with a closure | linear in spectrum entries; closure error unquantified |
| momi2 (Kamm et al., *J. Am. Stat. Assoc.* 2019, 10.1080/01621459.2019.1635482) | exact coalescent calculation on the demographic graph | many populations with pulse admixture; no continuous migration |
| fastsimcoal2 (Excoffier et al., 2021, *Bioinformatics* 37:4882) | coalescent simulation | Monte Carlo noise on top of composite-likelihood misspecification |
| Stairway Plot (Liu and Fu, 2015, *Nat. Genet.* 47:555; 2020, *Genome Biol.* 21:280) | Fu's exact expected branch lengths, piecewise-constant history | nonparametric; change points must be selected |

GADMA (Noskova et al., *GigaScience*, 10.1093/gigascience/giad059) wraps these engines in a search over model *structure* rather than parameters alone.

Fu's decomposition is worth writing out, because it exposes the structure of the problem. With *n* haploid samples, let epoch *i* be the interval during which *i* ancestral lineages remain, group contiguous epochs, and let $\theta_j = 4N_{e,j}\mu$ for group *j*. The expected proportion of sites at derived count *k* is *linear* in θ:

$$p_k(\boldsymbol{\theta}) = \sum_j a_{kj}\theta_j, \qquad a_{kj} = \sum_{i \in j}\frac{1}{i-1}\cdot\frac{\binom{n-k-1}{i-2}}{\binom{n-1}{i-1}}$$

Linearity inside a logarithm makes the multinomial log-likelihood concave in θ. Stairway Plot v3 (Liu, bioRxiv 10.64898/2026.09.16.751895) exploits this with an interior-point barrier method reaching the global optimum of each fixed grouping in 10–20 iterations, and stitches inferences across down-projected sample sizes so large projections inform recent epochs and small ones ancient epochs, reaching 10<sup>5</sup> haploid sequences on one workstation — at *n* = 10,000 the only one of five methods benchmarked to complete, with Relate's tree building exceeding available storage and `phlash` (Terhorst, 2025, *Nat. Genet.* 57:2570) stalling on a 12 GB GPU.

```python
import numpy as np
from math import lgamma
from scipy.optimize import minimize

def log_binom(n, k):
    if k < 0 or k > n:
        return -np.inf
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)

def branch_matrix(n, groups):
    """a[k-1, j] = expected branch length at derived count k from epoch group j.

    groups: list of (i_start, i_end) lineage counts, each epoch i in 2..n used once.
    """
    a = np.zeros((n - 1, len(groups)))
    for j, (i_lo, i_hi) in enumerate(groups):
        for i in range(i_lo, i_hi + 1):
            for k in range(1, n):
                a[k - 1, j] += np.exp(log_binom(n - k - 1, i - 2)
                                      - log_binom(n - 1, i - 1)) / (i - 1)
    return a

def fit_theta(sfs, L, a, ratio_cap=5.3):
    """Maximise the full multinomial SFS likelihood, monomorphic class included."""
    counts = np.asarray(sfs, float)
    c0 = L - counts.sum()

    def nll(log_theta):
        theta = np.exp(log_theta)
        p = a @ theta
        if np.any(p <= 0) or p.sum() >= 1.0:
            return 1e12
        return -(counts @ np.log(p) + c0 * np.log1p(-p.sum()))

    def smooth(log_theta):               # |log ratio| of adjacent epochs <= log cap
        return np.log(ratio_cap) - np.abs(np.diff(log_theta))

    x0 = np.full(a.shape[1], np.log(counts.sum() / L / a.sum()))
    res = minimize(nll, x0, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": smooth}])
    return np.exp(res.x)

def block_bootstrap(block_sfs, block_L, a, reps, rng):
    """Resample genomic blocks with replacement: the only bootstrap that
    respects linkage, because blocks and not sites are the independent units."""
    block_sfs = np.asarray(block_sfs, float)
    block_L = np.asarray(block_L, float)
    nb = len(block_L)
    out = np.empty((reps, a.shape[1]))
    for r in range(reps):
        idx = rng.integers(0, nb, nb)
        out[r] = fit_theta(block_sfs[idx].sum(0), block_L[idx].sum(), a)
    return out

n = 20
groups = [(2, 3), (4, 6), (7, 11), (12, 20)]      # ancient -> recent
a = branch_matrix(n, groups)
print(a.shape, a.sum(axis=0))                      # (19, 4)
```

Treating sites as independent leaves the MLE consistent and the information matrix wrong. Coffman et al. (*Mol. Biol. Evol.* 2016) show that Fisher-information intervals from a composite likelihood "underestimate parameter uncertainties and erroneously favor more complex models", and that increasing linkage raises true parameter uncertainty without the Fisher information registering it. The fix is the Godambe Information Matrix, whose first-derivative term they estimate by bootstrap, plus a nested-model likelihood-ratio test adjusted by first-order moment matching, which restores Type I error control. Both need a *block* bootstrap, since the dependence being corrected for is linkage, and the block length is unsolved: as Loay et al. point out, linkage disequilibrium under the coalescent with recombination is non-zero even between loci at opposite ends of a chromosome, so any distance cut-off is ad hoc and the resulting intervals are of unknown direction. Stairway Plot v3's documentation states that its intervals reflect multinomial, projection and fitting variance but "do not capture linkage among sites". Parametric bootstrapping under SMC(*k*) is the principled alternative, now feasible.

## What the spectrum cannot determine

Myers, Fefferman and Patterson (2008, *Theor. Popul. Biol.* 73:342) settled identifiability for a single panmictic population under the diffusion limit with neutral infinite-sites mutation, for the *expected* spectrum. There the spectrum determines only the projections of the history onto a fixed basis: writing $\tilde{N}(\tau)$ for the size history in genetic time, the observable quantities are $\int_0^\infty \tilde{N}(\tau)e^{-\lambda(i)\tau}\,d\tau$ with $\lambda(i) = (i+1)(i+2)/2$, and anything orthogonal to that basis is invisible. Take any bounded, nonzero $D(\tau)$ on $[0,\infty)$ with $\int D^2 > 0$ satisfying $\int_0^\infty D(\tau)e^{-\lambda(i)\tau}d\tau = 0$ for every *i*; then $\tilde{N}(\tau) + \alpha D(\tau)$ has the same expected spectrum as $\tilde{N}(\tau)$ for any α small enough to keep the history positive. The main text carries no numbered theorem for this — the Appendix's Theorem 1 is an integral identity — but constructs an explicit smooth *F*(τ), takes $\tilde{N}(\tau) = X(1-9F(\tau))$, and exhibits $\tilde{N}(\tau) + \alpha F(\tau)$ as an alternative with the same spectrum, the two differing by a strong bottleneck the spectrum does not record. The Consequences section states it flatly: "Frequency spectrum data can therefore never fully specify population history." A sample of size *n* informs only the first *n* coefficients, whose contributions decay quickly; the authors note that linked markers, or full genealogies, may carry information unlinked frequencies do not — the motivation for everything below.

Non-identifiability in the limit becomes model multiplicity in practice. Lapierre, Lambert and Achaz (2017, *Genetics* 206:439) fitted five one-parameter growth models to the Yoruba spectrum and found that "the five demographic models all predict virtually the same SFS", so the spectrum "is not sufficient to determine which model better characterizes the Yoruba demographic growth", while the inferred histories and founding times differ substantially. Their sharpest result concerns flexibility: "the addition of just one parameter allows for a surprisingly good fit of the observed Yoruba SFS", whereas the far more flexible stairway-plot fit was worse, at ten times the distance to the data of any one-parameter model, which they attribute to fitting noise. A piecewise-constant trajectory with many epochs is not a more honest answer than a two-parameter model, only a different bias–variance point.

## The SFS–SMC discordance

Beichman, Phung and Lohmueller (2017, *G3* 7:3605) took published human demographic models inferred from different data types and asked whether each reproduces summaries the others fit. None does. For CEU, CHB and YRI, Gutenkunst et al.'s ∂a∂i model sat 9, 48 and 17 log-likelihood units below the best attainable SFS fit; the best MSMC models sat 152, 188 and 373 units below. MSMC models from four haplotypes implied mean heterozygosity about seven times the empirical value and ancestral sizes of roughly 187,000–206,000 against 4,000–40,000 in the other models. No model fit linkage-disequilibrium decay. The discordance is not a power problem: MSMC with two haplotypes recovered the Gutenkunst model accurately in simulation. Their Discussion declines to adjudicate — "These results highlight the uncertainties of demographic inference from one, or even two, types of data" — and recommends checking any fitted model against multiple summaries, genome-wide heterozygosity especially, while treating PSMC and MSMC curves as summary statistics for model comparison rather than direct estimates of size. SMC++ was built to use both data types and still does not reproduce every summary: the disagreement is evidence that the real history lies outside both model classes, not evidence about which method is right.

## Inferring the ARG

Five methods dominate current practice, dividing by what they estimate rather than by scale.

| Method | Estimates | Output | Input |
|---|---|---|---|
| tsinfer + tsdate | topology by heuristic, times by variational inference | point estimate, with per-node credible intervals conditional on topology | phased, polarised |
| Relate | topology by clustering, times by MCMC | point topology, posterior times given it | phased, polarised |
| ARG-Needle, Threads | both by threading | point estimate | phased |
| SINGER | both by MCMC | posterior over topology and times | phased, polarised |
| ARGweaver | both by MCMC on a discretised SMC | posterior over topology and times | unphased accepted, phases integrated out |

**tsinfer** (Kelleher et al., 2019, *Nat. Genet.* 51:1330) is heuristic and estimates *topology only*. It orders variants by derived allele frequency as a proxy for allele age, builds putative ancestral haplotypes by consensus among carriers of each focal variant — propagating outward and dropping haplotypes that disagree, treating disagreement as recombination — then matches each sample against the *ancestral* panel by a Li–Stephens Viterbi pass formulated over the tree sequence itself, so haplotypes sharing a likelihood with their parent need no recomputation. It carries no times, retains locally unary nodes, and scales to hundreds of thousands of samples.

**tsdate** supplies the times. Version 0.1 (Wohns et al., 2022, *Science* 375:eabi8264) used inside–outside with a conditional coalescent prior on a discretised grid; version 0.2 (Pope et al., bioRxiv 10.64898/2026.01.07.698223) replaces it with expectation propagation. Mutations on an edge are Poisson with mean the edge *area* (genomic span × duration × μ), the conjugate gamma prior gives gamma variational posteriors per node, and EP refines them edge by edge through cavity-and-moment-matching updates. Accuracy improves with sample size where inside–outside did not: across four stdpopsim models the bias in log<sub>10</sub> mutation age falls from −0.16…−0.38 to −0.00…−0.03 and RMSE from 0.40–0.58 to 0.27–0.32, and dating one million simulated human chromosomes takes 15 minutes and 7.7 GB on one thread. Applied to 47,535 Genomics England genomes over 206 Mb it produced ages for 23.2 million variants including 11.8 million singletons. Its own Discussion names the structural limitation: the credible intervals "are expected to be well-calibrated given the ARG, but do not incorporate uncertainty in ARG topology itself".

**Relate** (Speidel et al., 2019, *Nat. Genet.* 51:1321) infers marginal trees rather than a graph. Topology comes from hierarchical clustering on a pairwise distance derived from a polarisation-aware Li–Stephens posterior, counting derived alleles carried by one haplotype and not the other; branch lengths are not estimated at that stage, but sampled afterwards by MCMC under a coalescent prior over the *fixed* topology sequence, with `EstimatePopulationSize` iterating between the size history and the branch lengths. It handles up to roughly 10<sup>4</sup> haplotypes.

**ARG-Needle** (Zhang et al., 2023, *Nat. Genet.* 55:768) threads one haplotype at a time into a partially built ARG. Genotype hashing shortlists up to 64 already-threaded samples sharing long runs of identical blocks, a pairwise sequentially Markovian model computes posterior-mean and MAP TMRCAs to each candidate, and the new haplotype attaches at each site to the candidate with the minimum posterior mean; changes in the attachment point *are* the inferred recombinations, after which a monotonic quantile remapping under a demographic prior adjusts times without touching topology. Runtime is roughly linear in sample size; UK Biobank was processed as 337,464 individuals in 749 chunks. **Threads** (Gunnarsson et al., bioRxiv 10.1101/2024.08.31.610248) threads similarly and adds imputation.

**SINGER** (Deng, Nielsen and Song, 2025, *Nat. Genet.* 57:2124) is the Bayesian method that scales. It samples by subgraph prune-and-regraft, regrafting via approximate posterior threading so acceptance rates stay high, with loci binned to shrink the state space and at most one recombination between adjacent bins. The reported speedup over **ARGweaver** (Rasmussen et al., 2014, *PLoS Genet.* 10:e1004342) is about 400×, mostly from mixing — taking full posterior sampling from a handful of genomes to hundreds.

Brandt, Wei, Deng, Vaughn and Nielsen (2022, *Genetics* 221:iyac044) benchmarked pairwise coalescence times against msprime ground truth under a correctly specified neutral coalescent, and their figures belong with any claim built on inferred node times. All three methods tested "overestimate small coalescence times and underestimate large ones". Mean squared error of per-site point estimates was 0.397 for ARGweaver, 0.625 for Relate and 1.631 for tsinfer+tsdate, while Spearman rank correlation ordered them differently — 0.761, 0.669 and 0.705. Posterior calibration separates them sharply: the Kullback–Leibler divergence from uniform of the true value's rank among posterior samples ranged 0.008–0.350 for ARGweaver against 0.429–0.938 for Relate, the latter because Relate undersamples topologies, so each marginal tree averages over several true trees and the posterior is underdispersed. The Discussion's verdict is "a strong speed-accuracy trade-off in ARG inference", recommending ARGweaver "whenever computationally feasible" — for an 8-haplotype, 100 Mb simulation with 1000 MCMC samples, ARGweaver took 641 compute-hours, Relate 17, tsinfer+tsdate 5 minutes.

Phasing error turns out to be the smaller problem. Wang, Deng and Nielsen (bioRxiv 10.1101/2025.11.24.690249) re-phased simulated data with Beagle and SHAPEIT5 and re-inferred ARGs with all four scalable methods. Degradation is slight and vanishes by 100 haplotypes, and their central finding is comparative: "the difference in accuracy between methods is larger than the difference in accuracy using the true phasing and using computational phasing" — at eight haplotypes, SINGER on Beagle-phased data beat Threads and tsinfer+tsdate on true haplotypes. Their explanation is that phasing is accurate for common alleles, which carry most of the genealogical signal. Phasing error does inflate inferred recombination breakpoint counts, and systematic biases persist regardless of phase: Threads underestimates coalescence times, tsinfer+tsdate overestimates them, and Relate, Threads and tsinfer+tsdate all strongly underestimate recombination events while SINGER slightly overestimates. Diversity troughs around a selected site survived phasing error. The conclusion — that ARG inference is worth applying in non-model species without reference panels — reverses the field's default assumption (Ch. 46).

```bash
# Relate: haps/legend/sample input, polarised, with a recombination map.
RelateFileFormats --mode ConvertFromVcf --haps chr1.haps --sample chr1.sample -i chr1
Relate --mode All -m 1.25e-8 -N 30000 --haps chr1.haps --sample chr1.sample \
       --map genetic_map_chr1.txt --annot chr1.annot -o relate_chr1
RelateCoalescentRate --mode EstimatePopulationSize -i relate_chr1 \
       -m 1.25e-8 --years_per_gen 29 --poplabels pops.txt -o relate_chr1_popsize
RelateFileFormats --mode ConvertToTreeSequence -i relate_chr1_popsize -o relate_chr1

# tsinfer + tsdate: VCF Zarr in, dated tree sequence out.
vcf2zarr convert chr1.vcf.gz chr1.vcz
python -m tsinfer infer chr1.vcz --ancestral-state-field AA \
       --progress --threads 16 --output chr1.trees
python -c "
import tsinfer, tsdate, tskit
ts = tskit.load('chr1.trees').simplify(keep_unary=True)
tsdate.date(ts, mutation_rate=1.29e-8, method='variational_gamma').dump('chr1.dated.trees')"

# SINGER: posterior samples, one tree sequence per retained MCMC draw.
parallel_singer -Ne 30000 -m 1.25e-8 -vcf chr1 -o singer_chr1 \
       -start 1 -end 10000000 -n 100 -thin 20 -polar 0.99
convert_to_tskit -i singer_chr1 -o singer_chr1 -start 0 -end 100
```

## The tree sequence, and statistics that read branches

Genome-scale ARGs are tractable because of the encoding, not the algorithms. A tree sequence is two tables: *nodes*, each a genome at a time, and *edges*, each a statement that child *c* inherited [*left*, *right*) from parent *p* (Kelleher et al., 2016, *PLoS Comput. Biol.* 12:e1004842). An edge spanning many adjacent local trees is stored once, so storage scales with the number of *distinct* inheritance relationships rather than with trees × samples, and adjacent trees are recovered by applying edge insertions and removals in position order, which is what makes sequential algorithms linear. Wong et al. (2024, *Genetics* 228:iyae100) established that this encoding losslessly represents a general class of ARGs, with locally unary nodes carrying the recombination information. tskit 1.0 (Jeffery et al., arXiv:2602.09649) formalises stability guarantees for the data model and APIs; 64 published tools depend on it, and a 2.48-million-genome SARS-CoV-2 ARG occupies 32 MiB and loads in under a second.

The duality every ARG-derived summary exploits is Ralph, Thornton and Kelleher's (2020, *Genetics* 215:779). A statistic in `site` mode counts mutations on the paths between samples; in `branch` mode it measures the lengths of those paths; and under infinite-sites biallelic mutation the branch statistic times the mutation rate is the expectation of the site statistic. Branch mode removes mutational noise and returns the quantity the model is about, at the cost of depending on inferred times rather than observed variants. It fails for ratios: F<sub>ST</sub> and Tajima's D have no branch-mode equivalent, each being a quotient of statistics that do.

Stratifying such statistics by time has a trap in it. Deng, Pritchard and Spence (bioRxiv 10.64898/2026.08.11.744210) show that restricting a statistic to mutations whose ages fall in a window, or to branches lying in it, does not isolate population structure in that window: allele sharing among present-day samples is induced by coalescences *more recent* than the window, so two samples from one population are likely to have coalesced before their lineages entered an older ancestral population and covariance from recent history contaminates statistics nominally describing ancient epochs. They name this *temporal covariance leakage*; the one exception is windows of the form [0, *t*], which have nothing more recent to leak from, and which is what Twigstats (Speidel et al., *Nature* 2025, 10.1038/s41586-024-08275-2) uses. Their fix defines statistics directly from interval-specific pairwise coalescence probabilities, computable with `TreeSequence.pair_coalescence_counts()`. Their normalised $\tilde{F}_2^*$ equals 1 when two populations are fully isolated during the interval and 0 when panmictic in it, where site-based F<sub>ST</sub> instead rises monotonically going back with no correspondence to the split. Their Discussion records the limitation that matters here: inferred ARGs, even where the truth is a clean split, "tend to infer gradual changes of relatedness", which they liken to over-smoothing in PSMC and MSMC.

```python
import msprime, numpy as np

demography = msprime.Demography()
demography.add_population(name="A", initial_size=20_000)
demography.add_population_parameters_change(time=800, population="A",
                                            initial_size=2_000)
demography.add_population_parameters_change(time=1_200, population="A",
                                            initial_size=20_000)
ts = msprime.sim_ancestry(samples=25, demography=demography,
                          sequence_length=5_000_000, recombination_rate=1e-8,
                          random_seed=3)
mts = msprime.sim_mutations(ts, rate=1.25e-8, random_seed=3)

# Duality: branch diversity times mu is the expectation of site diversity.
print(mts.diversity(mode="site"), 1.25e-8 * ts.diversity(mode="branch"))

def pair_coalescence_histogram(ts, edges):
    """Span-weighted distribution of pairwise coalescence times over time bins.

    Direct implementation of the quantity the coalescent-based time-stratified
    statistics are built from: for each local tree, every pair of samples
    contributes its MRCA time, weighted by the tree's genomic span.
    """
    samples = ts.samples()
    counts = np.zeros(len(edges) - 1)
    total = 0.0
    for tree in ts.trees():
        span = tree.span
        times = []
        for i in range(len(samples)):
            for j in range(i + 1, len(samples)):
                mrca = tree.mrca(samples[i], samples[j])
                if mrca != -1:
                    times.append(ts.node(mrca).time)
        h, _ = np.histogram(times, bins=edges)
        counts += h * span
        total += span * len(times)
    return counts / total

edges = np.concatenate([[0], np.logspace(1.5, 5.5, 25)])
pdf = pair_coalescence_histogram(ts.simplify(ts.samples()[:10]), edges)
mid = np.sqrt(edges[1:-1] * edges[2:])
# Coalescence rate per unit time is the hazard; its inverse halved is Ne.
hazard = pdf[1:] / (np.diff(edges)[1:] * (1.0 - np.cumsum(pdf)[:-1] + pdf[1:]))
print(np.c_[mid, 1.0 / (2.0 * hazard)][:8])   # dips near the 800-1200 bottleneck
```

Fitting parametric models to those coalescence times is where ARG-based demographic inference now sits. gLike (Fan et al., 2025, *Nat. Genet.* 57:865) computes a full likelihood per marginal tree by summing over the population memberships of internal nodes, which is informative enough to fit twenty parameters from ten trees but too expensive for many. mrpast (DeHaas, Jia, Speidel and Wei, bioRxiv 10.1101/2025.10.07.680347) trades that for a composite likelihood over *pairwise* coalescence times binned into time slices and deme-pair states, with probabilities from a continuous-time Markov chain on *D*(*D*+1)/2 + 1 states, letting it use more than 10,000 trees genome-wide and fit continuous asymmetric migration in a 20-deme stepping-stone model. The number to carry is the gap between simulated and inferred ARGs: on the single-population growth model, relative errors for median parameters were within 2% from simulated ARGs and averaged 43% from inferred ones, with the growth rate biased downward, and their Discussion reports confidence intervals "much better calibrated in simulated ARGs than in inferred ARGs, but both are over-confident". ARGformer (Bonet et al., bioRxiv 10.64898/2026.02.11.705405) encodes leaf-to-root paths as tokens for a masked-prediction transformer and recovers local ancestry calls comparable to a dedicated method from embeddings alone; Lorax (bioRxiv 10.64898/2026.02.19.706861) addresses biobank-scale exploration. ARG-based sweep statistics are Ch. 96; association testing and polygenic score histories Ch. 100.

## Failure modes

**Selection biases size trajectories, and the direction is expansion.** Marsh and Johri (2024, *Mol. Biol. Evol.* 41:msae118) ran forward simulations with empirically estimated gene density, rate heterogeneity and distributions of fitness effects, then inferred histories with Relate. For human-like genomes with 3.15% of sites under selection the effect is minor, mis-inference requiring $2N_{\text{anc}}s_a f_{\text{pos}} \gtrsim 1$. For *Drosophila*-like genomes with 48.7% of sites under selection it is severe: background selection alone reduced neutral diversity 46–70%, produced a spurious two-fold recent expansion under true constancy, and — their words — "BGS alone is sufficient to entirely obscure the presence of population bottleneck when inferred by Relate, instead spuriously inferring a recent population expansion". That spurious two-fold growth matches published estimates for the Zambian *D. melanogaster* population, raising the possibility that the published growth is the artefact. The result contradicts Boitard et al. (2022), who predicted spurious *decline*, and they explain why: modelling only the rescaling of *N*<sub>e</sub> by linked selection misses that selection also distorts the local genealogy toward the shape of an expanding population.

**Background selection confounds spectrum and Markovian-coalescent methods alike.** Johri et al. (2021, *Mol. Biol. Evol.* 38:2986) report that MSMC "resulted in incorrect inferences for all segments smaller than 1 Gb", inferred spurious size changes even under strict neutrality, and falsely inferred recent growth with more than one diploid genome; fastsimcoal2 was less prone to false fluctuations but still inferred growth under background selection, with decline "mis-inferred as growth with greater functional density". Masking functional sites "is not necessarily a satisfactory solution unless gene density is low", the affected region extending well beyond the selected sites.

**Structure and size change are not distinguishable from pairwise data.** Mazet et al. (*Heredity* 2016) define the inverse instantaneous coalescence rate from the density of the pairwise coalescence time and show that for any model it is "always possible to find a demographic history involving only population size changes" reproducing it. Their statement about PSMC is unambiguous: "the PSMC does not infer a population size change but the IICR and estimates it rather well". A symmetric island model of constant total size, sampled within one deme, yields a fictitious decline whose apparent age recedes as migration decreases; sampling across demes yields a fictitious expansion. Every PSMC curve therefore has a structured explanation of equal likelihood, chosen between by information the curve does not contain.

**Rates enter as scalings; the ratio enters as shape.** *N*<sub>e</sub> is read off as θ/(4μ) and time as a multiple of the same scaling, so a proportional error in μ — or in the assumed callable sequence length — moves both axes by the same factor and leaves a log–log trajectory's shape intact. An error in *r*/μ does change shape, since it changes how many recombination events are attributed per unit of coalescent time, which is what the SMC methods read the recent past from; SMC++'s recombination-rate estimates are biased downward as ρ approaches 10θ, which the paper states inflates the inferred demographies.

**What is being estimated is a coalescence rate.** The quantity plotted as *N*<sub>e</sub> is the inverse pairwise coalescence rate under a fitted panmictic constant-variance model, into which variance in reproductive success, overlapping generations, structure, linked selection and sex-ratio asymmetry all enter. No method above identifies a census size: a trajectory reported in individuals is a trajectory in coalescent rate with a unit attached.
