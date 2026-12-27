# Chapter 96 - Molecular Evolution and Selection

- [dN/dS: counting sites, then modelling them](#dnds-counting-sites-then-modelling-them)
- [Where dN/dS breaks](#where-dnds-breaks)
- [Polymorphism against divergence: the MK family](#polymorphism-against-divergence-the-mk-family)
- [Sweeps: what the signatures are, and how long they last](#sweeps-what-the-signatures-are-and-how-long-they-last)
- [Neutrality tests](#neutrality-tests)
- [Balancing selection](#balancing-selection)
- [Demography is the standing confounder](#demography-is-the-standing-confounder)
- [Deep learning for sweeps](#deep-learning-for-sweeps)
- [Introgression detection](#introgression-detection)
- [Failure modes with no methodological fix](#failure-modes-with-no-methodological-fix)

Two inferences travel under the name "selection detection" and use different data. Comparing orthologous protein-coding genes across species measures substitutions accumulated since divergence, and the ratio of amino-acid-changing to silent substitutions estimates the long-term regime on the protein. Comparing chromosomes within one population measures the shape of the local genealogy, where distortions indicate recent allele-frequency change. The first averages over tens of millions of years, the second over a few thousand generations, and statistics built for one are biased in a known direction when applied to the other. Phylogenetic machinery and nucleotide and amino-acid substitution models are Ch. 93; the codon model itself is developed here. Constraint from whole-genome alignment — phyloP, phastCons, Zoonomia — is a third inference (Ch. 95) and does not become a within-population measurement by being applied to a human gene. Coalescent theory and demographic inference are Ch. 97, simulators as training-data generators Ch. 98, f-statistics and ancient DNA Ch. 99.

## dN/dS: counting sites, then modelling them

The denominator comes first. Mutations at the three codon positions are synonymous with probabilities fixed by the genetic code — third positions of fourfold-degenerate codons almost always, first positions rarely, second positions essentially never — so a raw count compares a nonsynonymous tally drawn from roughly 2.5 sites per codon against a synonymous tally drawn from roughly 0.5. Nei and Gojobori (1986, *Mol. Biol. Evol.* 3:418) assign each codon a fractional site count, then count differences, averaging over substitution paths where codons differ at more than one position.

```python
import itertools
from math import log

BASES = "TCAG"
AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON = {"".join(c): AAS[i]
         for i, c in enumerate(itertools.product(BASES, repeat=3))}

def site_counts(codon):
    """Fractional synonymous and nonsynonymous site counts for one codon."""
    aa = CODON[codon]
    if aa == "*":
        return 0.0, 0.0
    syn = sum(1.0 / 3.0
              for pos in range(3) for b in BASES
              if b != codon[pos]
              and CODON[codon[:pos] + b + codon[pos + 1:]] != "*"
              and CODON[codon[:pos] + b + codon[pos + 1:]] == aa)
    return syn, 3.0 - syn

def _path_average(c1, c2, diffs):
    """Mean synonymous/nonsynonymous differences over all substitution orders."""
    sd = nd = paths = 0.0
    for order in itertools.permutations(diffs):
        cur, s, n = c1, 0.0, 0.0
        for pos in order:
            nxt = cur[:pos] + c2[pos] + cur[pos + 1:]
            if CODON[nxt] == "*":          # paths through stops are excluded
                break
            s, n = (s + 1, n) if CODON[nxt] == CODON[cur] else (s, n + 1)
            cur = nxt
        else:
            sd, nd, paths = sd + s, nd + n, paths + 1
    return (sd / paths, nd / paths) if paths else (0.0, float(len(diffs)))

def jukes_cantor(p):
    return float("inf") if p >= 0.75 else -0.75 * log(1.0 - 4.0 * p / 3.0)

def nei_gojobori(seq1, seq2):
    S = N = Sd = Nd = 0.0
    for i in range(0, min(len(seq1), len(seq2)) - 2, 3):
        c1, c2 = seq1[i:i + 3].upper(), seq2[i:i + 3].upper()
        if set(c1 + c2) - set(BASES) or "*" in (CODON[c1], CODON[c2]):
            continue
        s1, n1 = site_counts(c1)
        s2, n2 = site_counts(c2)
        S, N = S + (s1 + s2) / 2.0, N + (n1 + n2) / 2.0
        sd, nd = _path_average(c1, c2, [p for p in range(3) if c1[p] != c2[p]])
        Sd, Nd = Sd + sd, Nd + nd
    dS, dN = jukes_cantor(Sd / S), jukes_cantor(Nd / N)
    return {"S": S, "N": N, "dS": dS, "dN": dN,
            "omega": dN / dS if dS > 0 else float("nan")}

a = "ATGGCTAAAGGTTTATCCGAAGATCTGTTAAAGGCCTTTAACCGTGAAGTGCATTCGACC"
b = "ATGGCCAAAGGTTTGTCCGACGATCTGTTAAAGGCCTATAACCGTGAAGTGCATTCGACC"
print(nei_gojobori(a, b))   # S=13.3 N=46.7 dS=0.167 dN=0.044 omega=0.26
```

Counting is transparent and wrong in ways that matter: it assumes all nucleotide changes are equally likely, when transitions outnumber transversions several-fold and transitions at third positions are disproportionately synonymous, so ignoring the bias inflates the synonymous site count and deflates ω. Maximum-likelihood codon models parameterise the process instead. Goldman and Yang (1994, *Mol. Biol. Evol.* 11:725) set the rate from codon *i* to *j* proportional to the equilibrium frequency of *j*, times κ for transitions and ω for nonsynonymous changes, with multi-nucleotide changes at rate zero; Muse and Gaut (1994, *Mol. Biol. Evol.* 11:715) use nucleotide rather than codon equilibrium frequencies, separating compositional bias from selection more cleanly, which is why MG94 variants dominate current implementations.

**Site models** hold ω constant over the tree and vary it across codons; **branch models** fix a foreground clade, which must be chosen before looking at the data, since testing the highest-ω branch is a selected-maximum problem with no valid null; **branch-site models** vary ω jointly, the biologically relevant case of episodic selection on a few sites in a few lineages. Within each, the random-effects formulation treats a unit's ω as a draw from a distribution fitted to the whole alignment and borrows strength across units, winning when that distribution is well specified; the fixed-effects formulation fits each unit independently and assumes nothing about it.

| Method | Level, effects | Question |
|---|---|---|
| M0–M8 (Yang et al., 2000, *Genetics* 155:431) | site, random | is an ω > 1 class needed? sites assigned by empirical Bayes |
| FEL (Kosakovsky Pond and Frost, 2005, *Mol. Biol. Evol.* 22:1208) | site, fixed | independent dN, dS per site, each tested alone |
| FUBAR (Murrell et al., 2013, *Mol. Biol. Evol.* 30:1196) | site, Bayesian | grid prior over (dN, dS); avoids the ω = 1 boundary |
| MEME (Murrell et al., 2012, *PLoS Genet.* 8:e1002764) | site, mixed | sites where a *fraction* of branches exceed 1 |
| BUSTED (Murrell et al., 2015, *Mol. Biol. Evol.* 32:1365) | gene, random | any site on any branch with ω > 1 |
| aBSREL (Smith et al., 2015, *Mol. Biol. Evol.* 32:1342) | branch, random | per-branch ω distribution, rate classes by AICc |
| RELAX (Wertheim et al., 2015, *Mol. Biol. Evol.* 32:820) | branch set, random | exponent *k*: < 1 relaxed, > 1 intensified |
| Contrast-FEL (Kosakovsky Pond et al., *Mol. Biol. Evol.* 2021, 10.1093/molbev/msaa263) | site, fixed | does dN/dS differ between branch sets? |

```bash
# Screen recombination first: one tree over a recombinant alignment generates
# spurious high-omega sites (Ch. 93).
hyphy GARD --alignment gene.fas --output gene.GARD.json

hyphy BUSTED --alignment gene.fas --tree gene.nwk --srv Yes   # gene-wide
hyphy MEME   --alignment gene.fas --tree gene.nwk             # per site
hyphy aBSREL --alignment gene.fas --tree gene.nwk             # per branch

# Comparative designs need a pre-registered branch partition.
hyphy RELAX --alignment gene.fas --tree labelled.nwk \
            --test Foreground --reference Background
hyphy contrast-fel --alignment gene.fas --tree labelled.nwk --branch-set Foreground
```

Synonymous rate variation is not a nuisance to fix at 1: dS varies with mutational context, exon-junction constraint and codon-usage selection, and a model holding it constant absorbs that variation into ω. Multiple testing runs on three axes at once — sites, branches, genes. aBSREL's default Holm–Bonferroni across branches covers one axis and is silent about the others; across genes the control is an FDR on the gene-level statistic, with site and branch results read only inside genes that pass.

## Where dN/dS breaks

**It is a between-species statistic.** Applied to within-population polymorphism, ω does not estimate a weaker version of the same thing. Kryazhimskiy and Plotkin (2008, *PLoS Genet.* 4:e1000304) derive the expectation under the Poisson random field and show that within a population dN/dS is not monotonic in the scaled selection coefficient γ: it peaks at moderate positive selection and declines toward zero as γ grows, so ω < 1 is compatible with weak negative selection *and* with strong positive selection. It is also far less sensitive to γ — at γ = −10 they report dN/dS near zero between diverged lineages but near 0.1 within one population. The Discussion states that "within a population dN/dS does not increase monotonically with γ", that elevated conspecific dN/dS "is expected under a model of continual negative selection" with no positive selection required, and concludes that "it may be impossible to infer the selection pressure from the dN/dS measurement". Any pipeline computing ω from conspecific strains inherits this; polymorphism-based inference belongs to the MK family and the neutrality tests below.

**Alignment error manufactures ω > 1.** A misaligned block places unrelated codons in a column, and unrelated codons differ at nonsynonymous positions far more often than synonymous ones. Markova-Raina and Petrov (2011, *Genome Res.* 21:863) inspected the sites called positively selected in the 12 *Drosophila* genomes; the abstract reports that "most sites inferred as positively selected are, in fact, misaligned at the codon level", "resulting in false positive rates of 48%–82%", with PRANK still at 50%–55%. The Discussion is more guarded — "above 45%", with errors that "might account for a significant number of the sites and genes that appear to be under positive selection" — and the "most sites" claim covers the roughly 128 manually inspected genes, not the genome. The structural response models the error rather than filtering it: BUSTED-E (Selberg et al., bioRxiv 10.1101/2024.11.13.620707) adds an error-sink rate class with ω ≥ 100 capped at 1% of alignment weight, and on the Shultz and Sackton bird dataset the detection rate for episodic diversifying selection fell from 0.42 to 0.079 at p ≤ 0.05.

**Saturation and averaging.** Beyond roughly dS ≈ 1–2 the synonymous sites have been hit repeatedly and the correction is extrapolating; codon models then return large ω with wide intervals rather than failing loudly, so reporting ω without dS is uninterpretable. Most codons in most proteins are also constrained, so gene-wide ω > 1 requires adaptive substitution to outweigh constraint across the whole sequence: it happens in immune and reproductive proteins and viral surface genes and rarely elsewhere, so a scan reporting it for a large fraction of genes is reporting an artefact. That the detectable signal is a minority of sites on a minority of branches is why BUSTED and MEME exist.

## Polymorphism against divergence: the MK family

The McDonald–Kreitman test (1991, *Nature* 351:652) contrasts the nonsynonymous-to-synonymous ratio within species against the same ratio between species. Under neutrality the two are equal, and the proportion of nonsynonymous substitutions fixed by positive selection is $\alpha = 1 - D_S P_N / (D_N P_S)$. Conditioning on the same sites for both measurements cancels mutation-rate and site-count biases. The weakness is the slightly deleterious mutation: such variants segregate at low frequency and almost never fix, inflating $P_N$ without contributing to $D_N$, driving α down and often below zero, and a frequency cutoff reduces the bias without removing it because the deleterious class extends above any cutoff. Messer and Petrov (2013, *Proc. Natl. Acad. Sci. U.S.A.* 110:8615) turn the frequency dependence into the estimator: compute α(x) in derived-allele-frequency bins, fit an exponential, extrapolate to x → 1 where the deleterious contribution vanishes. They report asymptotic α of (0.54, 0.60) for *Drosophila melanogaster* and (0.09, 0.19) for humans — where the standard estimate for humans excluding polymorphisms below 10% sample frequency is negative — and show that standard MK estimates "severely underestimate the true rate of adaptation" when slightly deleterious mutations are present. DFE-alpha (Eyre-Walker and Keightley, 2009, *Mol. Biol. Evol.* 26:2097) and `grapes` instead model the distribution of fitness effects explicitly and predict the expected neutral $D_N$ from it, inheriting that model's misspecification. All variants assume the polymorphism sample and the divergence comparison share a demographic history.

## Sweeps: what the signatures are, and how long they last

A beneficial mutation rising in frequency drags its linked background with it, with three consequences that decay on different timescales — which makes the choice of statistic a statement about the age of the event sought. *Diversity reduction* over a region scaling as *s*/*r* recovers only at the neutral mutation rate, so it persists on the order of *N*<sub>e</sub> generations and is also the signature most easily produced by other processes. *Spectrum distortion* is a singleton skew immediately after fixation that relaxes over a small fraction of *N*<sub>e</sub> generations; at the sweep's shoulders it is instead a deficit of intermediate frequencies and an excess of high-frequency derived alleles carried up by recombinants. *Haplotype structure* — one high-frequency haplotype with extended homozygosity — is broken by recombination faster still, which makes it the signature for ongoing events and useless for old ones. The three decay rates are ordered, diversity slowest and haplotype structure fastest; the crossover points depend on *s*, *r* and *N*<sub>e</sub> and have to be established by simulation for the species and the event class in question (Ch. 98).

A **hard sweep** starts from a new mutation, a **soft sweep** from standing variation on several haplotypes or from recurrent mutation (Hermisson and Pennings, 2005, *Genetics* 169:2335), which matters operationally because several high-frequency haplotypes flatten exactly the homozygosity signal the strongest statistics use. A **partial sweep** leaves the derived allele at intermediate frequency on a long haplotype with incomplete diversity reduction — the configuration iHS targets and completed-sweep classifiers mislabel. Hard sweeps also generate soft-sweep-like patterns at intermediate distance from the target, the "soft shoulder", so any method separating them needs spatial context; and soft sweeps are the residual category for any intermediate-frequency haplotype pattern. Harris, Sackman and Jensen (2018, *PLoS Genet.* 14:e1007859) argue that "soft selective sweeps appear as the default conclusion under any model that results in intermediate frequency haplotypes" and that a three-category classification is "inherently prone to incorrect inference when applied to real data".

## Neutrality tests

The oldest tests compare two estimators of θ = 4*N*<sub>e</sub>μ that differ in how they weight the frequency spectrum. Tajima's D (1989, *Genetics* 123:585) contrasts mean pairwise differences π, which weights intermediate frequencies, against Watterson's θ<sub>W</sub> from the segregating-site count, which weights all frequencies equally, divided by the standard deviation of the difference under the standard coalescent.

```python
import numpy as np

def tajimas_d(ac, n):
    """Tajima's D from allele counts at segregating sites in n haploid genomes."""
    ac = np.asarray(ac)
    ac = ac[(ac > 0) & (ac < n)]
    S = ac.size
    if S == 0:
        return np.nan
    pi = np.sum(2.0 * ac * (n - ac) / (n * (n - 1.0)))
    a1 = np.sum(1.0 / np.arange(1, n))
    a2 = np.sum(1.0 / np.arange(1, n) ** 2)
    b1 = (n + 1.0) / (3.0 * (n - 1.0))
    b2 = 2.0 * (n * n + n + 3.0) / (9.0 * n * (n - 1.0))
    c1 = b1 - 1.0 / a1
    c2 = b2 - (n + 2.0) / (a1 * n) + a2 / (a1 * a1)
    e1, e2 = c1 / a1, c2 / (a1 * a1 + a2)
    return (pi - S / a1) / np.sqrt(e1 * S + e2 * S * (S - 1.0))

rng = np.random.default_rng(0)
n, w = 50, 1.0 / np.arange(1, 50)
draw = lambda p: rng.choice(np.arange(1, n), size=400, p=p / p.sum())
mid = np.exp(-((np.arange(1, n) - n / 2) ** 2) / (2 * (n / 8) ** 2))
print(tajimas_d(draw(w), n),        #  0.24  neutral coalescent spectrum
      tajimas_d(draw(w ** 3), n),   # -2.79  singleton excess
      tajimas_d(draw(mid), n))      #  4.18  intermediate-frequency excess
```

The variance terms `e1` and `e2` are the whole content of the statistic: π − θ<sub>W</sub> is a difference whose sampling variance depends on *n* and *S*, and an uncorrected difference is not comparable across windows. The same construction with other weights gives Fu and Li's D and F (1993, *Genetics* 133:693), which isolate singletons and so respond fastest to a recent sweep, and Fay and Wu's H (2000, *Genetics* 155:1405), which weights by the squared derived frequency and so detects the high-frequency derived excess at shoulders; H needs correct polarisation and is the statistic most damaged by misassigned ancestral alleles.

Haplotype statistics measure how far identity extends from a core. EHH is the probability that two chromosomes carrying the same core allele are identical over a growing tract; iHS (Voight et al., 2006, *PLoS Biol.* 4:e72) integrates EHH outward separately for the ancestral and derived alleles and takes the log ratio. nSL (Ferrer-Admetlla et al., 2014, *Mol. Biol. Evol.* 31:1275) measures distance in segregating sites rather than centimorgans, removing the dependence on a recombination map. XP-EHH (Sabeti et al., 2007, *Nature* 449:913) and XP-nSL take the ratio between populations rather than alleles, recovering power for sweeps near fixation where the within-population contrast vanishes. Every SNP is a candidate core and each needs an outward walk splitting extended haplotypes site by site, so the scan is a genome-scale inner loop.

```rust
//! EHH decay and unstandardised iHS over a phased biallelic panel.

pub struct Panel {
    pub n_hap: usize,
    pub n_site: usize,
    pub geno: Vec<u8>, // n_site * n_hap, site-major: geno[s * n_hap + h]
    pub cm: Vec<f64>,  // genetic position of each site, centimorgans
}

impl Panel {
    #[inline]
    fn allele(&self, s: usize, h: usize) -> u8 { self.geno[s * self.n_hap + h] }
    fn daf(&self, s: usize) -> f64 {
        (0..self.n_hap).filter(|&h| self.allele(s, h) == 1).count() as f64
            / self.n_hap as f64
    }
}

/// Probability that two haplotypes drawn without replacement are identical
/// over the tract scanned so far, given their extended-haplotype class ids.
fn ehh(class: &[u32], counts: &mut Vec<u32>) -> f64 {
    counts.clear();
    counts.resize(class.iter().copied().max().map_or(0, |m| m as usize + 1), 0);
    for &c in class { counts[c as usize] += 1; }
    let n = class.len() as f64;
    if n < 2.0 { return 0.0; }
    counts.iter().map(|&c| { let c = c as f64; c * (c - 1.0) }).sum::<f64>()
        / (n * (n - 1.0))
}

/// Walk outward from `core`, splitting extended-haplotype classes at each site
/// and accumulating the EHH integral by the trapezoidal rule on genetic
/// distance. None if EHH never reaches `cutoff` inside the window: the
/// condition under which selscan declines to score the core at all.
fn integrate_side(
    p: &Panel, core: usize, members: &[usize], step: isize,
    cutoff: f64, max_cm: f64,
) -> Option<f64> {
    let mut class = vec![0u32; members.len()];
    let (mut counts, mut seen) = (Vec::new(), Vec::<(u32, u32)>::new());
    let (mut ihh, mut prev_ehh, mut prev_cm) = (0.0, 1.0, p.cm[core]);
    let mut site = core as isize;
    loop {
        site += step;
        if site < 0 || site as usize >= p.n_site { return None; }
        let s = site as usize;
        if (p.cm[s] - p.cm[core]).abs() > max_cm { return None; }
        for (i, &h) in members.iter().enumerate() {
            class[i] = class[i] * 2 + p.allele(s, h) as u32;
        }
        seen.clear(); // renumber so ids stay bounded by the haplotype count
        for c in class.iter_mut() {
            *c = match seen.iter().find(|&&(old, _)| old == *c) {
                Some(&(_, new)) => new,
                None => { let new = seen.len() as u32; seen.push((*c, new)); new }
            };
        }
        let e = ehh(&class, &mut counts);
        ihh += 0.5 * (prev_ehh + e) * (p.cm[s] - prev_cm).abs();
        prev_ehh = e;
        prev_cm = p.cm[s];
        if e <= cutoff { return Some(ihh); }
    }
}

/// ln(iHH_ancestral / iHH_derived). Negative means the derived allele sits on
/// the longer haplotype. Scores must then be standardised *within* derived
/// allele frequency bins: the raw statistic's mean and variance both depend on
/// frequency under neutrality, so an unbinned z-score ranks common and rare
/// cores on different scales.
pub fn ihs_at(p: &Panel, core: usize, cutoff: f64, max_cm: f64, min_maf: f64)
    -> Option<f64>
{
    let daf = p.daf(core);
    if daf < min_maf || daf > 1.0 - min_maf { return None; }
    let (mut anc, mut der) = (Vec::new(), Vec::new());
    for h in 0..p.n_hap {
        if p.allele(core, h) == 0 { anc.push(h) } else { der.push(h) }
    }
    let mut ihh = [0.0f64; 2];
    for (k, members) in [&anc, &der].into_iter().enumerate() {
        for step in [-1isize, 1] {
            ihh[k] += integrate_side(p, core, members, step, cutoff, max_cm)?;
        }
    }
    (ihh[0] > 0.0 && ihh[1] > 0.0).then(|| (ihh[0] / ihh[1]).ln())
}
```

Production scans use `selscan`, which adds unphased multi-locus-genotype variants of all four statistics (Szpiech, 2024, *Bioinformatics*, 10.1093/bioinformatics/btae006).

```bash
selscan --ihs   --vcf pop.vcf --map chr2.map --out pop.chr2 --threads 16
selscan --xpehh --vcf pop.vcf --vcf-ref ref.vcf --map chr2.map --out pop_vs_ref
selscan --ihs   --vcf pop.vcf --map chr2.map --unphased --out pop.chr2.unphased
norm --ihs --files pop.chr2.ihs.out --bins 20     # frequency-binned z-scores
```

The `--unphased` path exists because phasing switch errors truncate extended haplotypes, though that paper's evaluation finds unphased iHS underperforms phased iHS when phase is known, and that the single-population statistics need large diploid samples — n ≥ 100 for iHS, n ≥ 50 for nSL.

The composite-likelihood family is the third. SweepFinder (Nielsen et al., 2005, *Genome Res.* 15:1566) computes, per candidate position, the likelihood of the observed spectrum under a sweep model where a lineage's escape probability depends on recombinational distance, against the likelihood under the genome-wide background spectrum; using the empirical background as the null is the source of its partial robustness, since a demography that distorts the genome-wide spectrum distorts the null equally. SweepFinder2 (DeGiorgio et al., 2016, *Bioinformatics* 32:1895) adds substitution data and an optional background-selection diversity map. The likelihood is composite — linked sites treated as independent — so its value ranks candidates and does not yield a p-value from a χ² table.

## Balancing selection

Selection maintaining two alleles leaves the mirror image of a sweep: elevated diversity, an excess of intermediate frequencies, and allele-frequency similarity among linked sites. Power is structurally low, because recombination erodes the linked signal while the polymorphism persists, and because population structure and admixture produce the same pattern.

The canonical cases are old enough to leave unmistakable evidence. Leffler et al. (2013, *Science* 339:1578) found 11 shared nonsynonymous and 7 shared synonymous SNPs between humans and chimpanzees in the MHC plus 125 shared haplotype regions outside it, six with evidence of a polymorphism persisting since the human–chimpanzee split; the paper is careful that most shared SNPs are not shared ancestry, since 71.5% of autosomal shared SNPs sit at CpG sites against 26.4% of all human SNPs, so recurrent mutation explains the bulk and only the haplotype-level evidence identifies trans-species polymorphism. Ségurel et al. (2012, *Proc. Natl. Acad. Sci. U.S.A.* 109:18493) show the same for ABO, where A and B alleles cluster by type rather than species across hominoids and Old World monkeys.

Methods formalise one of two signals. The β statistics (Siewert and Voight, *Genome Biol. Evol.* 2020, 10.1093/gbe/evaa013, BetaScan2) measure the excess of nearby SNPs whose frequency matches a focal core SNP, as the difference between a frequency-similarity-weighted estimator of θ and Watterson's θ<sub>W</sub>; β<sup>(2)</sup> substitutes a substitution-based θ<sub>D</sub>, exploiting the reduced substitution rate expected around a long-maintained polymorphism. balLeRMix (Cheng and DeGiorgio, 2020, *Mol. Biol. Evol.*, 10.1093/molbev/msaa134) instead writes a composite likelihood ratio in which each site's frequency is a mixture of a binomial centred on the equilibrium frequency and the genome-wide spectrum, mixing weight exp(−*Ad*) decaying in recombination distance with *A* fitted per test, which is how it accommodates footprints of unknown size; it reports that the B statistics lose only minor power as the analysis window grows from 1 to 25 kb while the β and T statistics lose most of theirs. Siewert and Voight found β<sup>(2)</sup> similar to T<sub>2</sub> in simulation but much less separated on real data: mean percentile 0.63 for standardised β<sup>(2)</sup> against 0.66 for T<sub>2</sub> after removing rare variants.

## Demography is the standing confounder

Every neutrality test above has a composite null — constant size, panmixia, no structure, free recombination between loci, correct ancestral states — and rejection identifies a violation of the conjunction. A bottleneck reduces diversity and skews the spectrum toward singletons in the same direction a recent sweep does; growth does the same; structure with migration generates intermediate-frequency haplotypes that read as soft sweeps or as balancing selection. Harris, Sackman and Jensen (2018) put the consequence directly: "neutral demographic models which result in haplotype structures similar to soft sweeps (including mild bottlenecks, structured populations, and migration) will be classified as 'soft'", while "severe population bottlenecks may result in genomic patterns of variation which appear 'hard'". Three mitigations are in routine use and each fails differently.

*Outlier-based inference* ranks windows and takes the extreme tail, abandoning p-values. This is robust to any demography that shifts the whole genome, which is why genome-wide standardisation is standard. It guarantees a fixed number of hits whether or not any sweep occurred, and it is not robust to demography affecting regions differently, which recombination-rate and functional-density variation ensure.

*Demography-matched null simulation* fits a model, simulates under it, and calibrates against the simulated null. This converts the composite null into a stated model, which is progress, and makes the result conditional on that model — but the demographic fit was obtained from data containing the selection being tested for, and selection distorts the spectrum used to fit it.

*Within-population standardisation* estimates the null from the data, binned by the covariate driving the statistic: allele frequency for iHS, the genome-wide spectrum for SweepFinder. This is the most defensible, and is why composite-likelihood and binned-haplotype methods survive misspecification better than raw Tajima's D. It fails where the binning covariate is not the only one that matters, and recombination rate is reliably another.

## Deep learning for sweeps

Supervised classification replaces a statistic with a learned function and takes its labels from a simulator. The design space is the input representation.

**Summary-statistic images.** S/HIC (Schrider and Kern, 2016, *PLoS Genet.* 12:e1005928) computes 11 statistics in each of 11 sub-windows and classifies the central window as hard, soft, linked-to-hard, linked-to-soft or neutral — five classes specifically to handle the soft shoulder. Its features are each statistic's *relative* value across sub-windows, normalised to sum to one, and that normalisation rather than the classifier is the source of its demographic robustness: a history shifting a statistic genome-wide shifts every sub-window equally. diploS/HIC (Kern and Schrider, 2018, *G3* 8:1959) swaps in 12 statistics computable from unphased genotypes — the variance, skew and kurtosis of pairwise genotype distance, diplotype analogues of the haplotype statistics, genotypic Z<sub>nS</sub> and ω — into a three-branch dilated CNN, finding phased input more informative but only the unphased classifier immune to phasing switch error. partialS/HIC (Xue et al., 2020, *Mol. Biol. Evol.* 38:1168) extends to nine classes by splitting completed from partial sweeps; its figures are the honest ones — median multiclass accuracy 66.4% across eight *Anopheles* demographies, completed hard sweeps 96.0%, partial hard 74.6%, partial soft 45.3% with a 27.6% median rate of being called neutral. Flex-sweep (Lauterbur et al., 2023, *Mol. Biol. Evol.* 40:msad139) targets old sweeps with statistics computed over several window sizes and centres, and version 2.0 (Murga-Moreno and Enard, bioRxiv 10.64898/2026.08.06.743046) adds normalisation stratified by local recombination-rate bin, addressing one of the failure modes above directly.

**Raw alignment images.** Flagel, Brandvain and Schrider (2019, *Mol. Biol. Evol.* 36:220; bioRxiv 10.1101/336073) feed the genotype matrix itself to a CNN with a second branch for the segregating-site position vector. On a *Drosophila simulans*–*sechellia* introgression model their network classified 88.5% of test simulations correctly (95% CI 87.7–89.2%) against 82.5% (81.7–83.4%) for the 31-statistic method FILET. Their Discussion states that haplotype ordering affects accuracy, that sorting rows by genetic similarity helps, and that "using a permutation-invariant network architecture would obviate any need for this step". T-REx (Amin et al., 2023, *Mol. Biol. Evol.* 40:msad216) applies CP tensor decomposition to stacks of such images, and TrIdent (Arnab et al., 2025, *Mol. Biol. Evol.* 42:msaf094) an ImageNet-pretrained InceptionResNetV2 as a frozen feature extractor under penalised logistic regression, reporting 86.2% accuracy on CEU from 1,000 simulations per class against 88.30% for diploS/HIC on summary statistics: the pretrained network is more data-efficient, the hand-built statistics still more accurate.

**ARG features and sequence models.** SIA (Hejase et al., 2022, *Mol. Biol. Evol.* 39:msab332) takes the local gene tree from an inferred ARG, counts ancestral and derived lineages at 100 log-spaced timepoints plus total lineages in the two flanking trees, and feeds the 600-dimensional vector to an LSTM — the representation closest to what selection acts on, at the cost its Discussion names: accuracy for SIA and for CLUES both degraded with inferred rather than true genealogies, reflecting "the error and uncertainty at the ARG inference step". Popformer (Zong et al., bioRxiv 10.64898/2026.03.06.710163) applies axial attention over SNPs and over haplotypes with learned inter-SNP distance biases, pretrained by masked-token prediction on real 1000 Genomes windows and fine-tuned on stdpopsim simulations; its ablation is the informative result, since pretraining gave no benefit on simulated test sets over a randomly initialised encoder of the same architecture and helped only on a population (YRI) whose demography was not the one trained on.

Permutation invariance over haplotypes is the architectural point. Rows of a genotype matrix from an unstructured population are exchangeable, so a model treating row order as meaningful spends capacity learning an invariance that can be imposed. Chan et al. (2018, *NeurIPS*, arXiv:1802.06153) give the canonical construction — the same function applied to each row, a symmetric function across rows (theirs is the mean of the element-wise top decile), then a map to the output — and report that explicit invariance beat 2D convolutions with varying patch heights, and that the trained network stays above 90% accuracy on sample sizes from roughly 0.1× to 20× the training size, which no fixed-input CNN does.

```python
import jax, jax.numpy as jnp, optax
from jax import lax, random

N_CLASS = 4                       # neutral | hard | soft | linked

def init_params(key, n_sites, channels=(2, 32, 64, 64), kernel=5, hidden=128):
    keys = random.split(key, len(channels) + 2)
    conv = [{"w": random.normal(keys[i], (cout, cin, kernel))
                  * jnp.sqrt(2.0 / (cin * kernel)),
             "b": jnp.zeros((cout,))}
            for i, (cin, cout) in enumerate(zip(channels[:-1], channels[1:]))]
    pooled = 2 * channels[-1] * (n_sites // 2 ** (len(channels) - 1))
    return {"conv": conv,
            "w1": random.normal(keys[-2], (pooled, hidden)) * jnp.sqrt(2.0 / pooled),
            "b1": jnp.zeros((hidden,)),
            "w2": random.normal(keys[-1], (hidden, N_CLASS)) * jnp.sqrt(2.0 / hidden),
            "b2": jnp.zeros((N_CLASS,))}

def forward(params, geno, dist):
    """geno: (B, H, S) in {0,1}; dist: (B, S) scaled inter-SNP distances.

    Convolutions run along sites within each haplotype independently, weights
    shared across haplotypes, so no information crosses rows before the
    symmetric pool. The output is therefore exactly invariant to row order.
    """
    B, H, S = geno.shape
    x = jnp.stack([geno, jnp.broadcast_to(dist[:, None, :], (B, H, S))], axis=2)
    x = x.reshape(B * H, 2, S)
    for layer in params["conv"]:
        x = lax.conv_general_dilated(x, layer["w"], window_strides=(2,),
                                     padding="SAME",
                                     dimension_numbers=("NCH", "OIH", "NCH"))
        x = jax.nn.relu(x + layer["b"][None, :, None])
    C, L = x.shape[1], x.shape[2]
    x = x.reshape(B, H, C, L)
    k = max(1, H // 10)
    top = jnp.sort(x, axis=1)[:, -k:].mean(axis=1)   # element-wise top decile
    feat = jnp.concatenate([top, x.mean(axis=1)], axis=1).reshape(B, -1)
    h = jax.nn.relu(feat @ params["w1"] + params["b1"])
    return h @ params["w2"] + params["b2"]

def loss_fn(params, geno, dist, y):
    return optax.softmax_cross_entropy_with_integer_labels(
        forward(params, geno, dist), y).mean()

opt = optax.adam(1e-3)

@jax.jit
def train_step(params, opt_state, geno, dist, y):
    loss, grads = jax.value_and_grad(loss_fn)(params, geno, dist, y)
    updates, opt_state = opt.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, loss

B, H, S = 8, 40, 256
params = init_params(random.PRNGKey(0), S)
geno = (random.uniform(random.PRNGKey(1), (B, H, S)) < 0.3).astype(jnp.float32)
dist = random.uniform(random.PRNGKey(2), (B, S))
perm = random.permutation(random.PRNGKey(3), H)
assert jnp.allclose(forward(params, geno, dist),
                    forward(params, geno[:, perm], dist), atol=1e-4)
```

The assertion is the specification. A model asserted to be exchangeable and not tested for it usually is not, because a single convolution whose kernel spans more than one row destroys the property.

No architecture changes where the labels come from. Training data is simulator output, so the classifier inherits the simulator's demographic, selection, recombination and mutation models as a prior, and held-out test accuracy measures generalisation across draws from that same generative process. Train and test are not independent in the sense that matters (Ch. 14): the relevant split is between simulator and reality, and it cannot be made by partitioning simulations (Ch. 98). Three partial responses are in use — domain-adaptive training with a gradient-reversal domain discriminator, which Flex-sweep 2.0 implements and reports gave no improvement over an unadapted CNN because its normalisation had already absorbed the misspecification; wide priors on nuisance parameters; and validation against previously reported selected regions, which substitutes the literature's prior for the simulator's.

## Introgression detection

Gene flow between diverged populations leaves a site-pattern asymmetry that incomplete lineage sorting does not. For a rooted topology (((P1,P2),P3),P4), ILS produces the discordant patterns ABBA and BABA in equal expectation; gene flow between P2 and P3 produces an excess of ABBA, and Patterson's D normalises that excess by the total discordant count (Green et al., 2010, *Science* 328:710). D is genome-wide and says nothing about location; f<sub>d</sub> (Martin et al., 2015, *Mol. Biol. Evol.* 32:244) rescales the same numerator by the excess attainable if the donor frequency were the larger of p<sub>2</sub> and p<sub>3</sub> at each site, keeping the estimator bounded in small windows where D's denominator is noisy.

```python
import numpy as np

def abba_baba(p1, p2, p3, p4):
    return (1 - p1) * p2 * p3 * (1 - p4), p1 * (1 - p2) * p3 * (1 - p4)

def d_and_fd(p1, p2, p3, p4):
    """Patterson's D and Martin's f_d for (((P1,P2),P3),P4)."""
    abba, baba = abba_baba(p1, p2, p3, p4)
    num = np.sum(abba - baba)
    pd = np.maximum(p2, p3)                    # f_d donor frequency
    a_max, b_max = abba_baba(p1, pd, pd, p4)
    return num / np.sum(abba + baba), num / np.sum(a_max - b_max)
```

Both are ratios of sums over linked sites, so their standard errors come from a delete-*m* block jackknife with blocks longer than the LD scale; a per-site resampling scheme understates the variance.

D tests a topology-plus-symmetry null, not gene flow: among-lineage rate variation, and at deeper divergences multiple hits at the same site, break the symmetry with no gene flow at all, which D-plus (bioRxiv 10.64898/2026.10.01.755911) and a generalised ABBA-BABA for deeper phylogenies (bioRxiv 10.64898/2026.07.06.736715) attempt to separate. Tree-based alternatives — QuIBL on internal branch length distributions, HyDe on phylogenetic invariants — test the same asymmetry through gene-tree topology frequencies and inherit gene-tree estimation error instead.

Learned methods target the harder problem of locating tracts per haplotype. ArchIE (Durvasula and Sankararaman, 2020, *Sci. Adv.* 6:eaax5097) trains logistic regression on summary statistics of 50 kb haploid windows and is reference-free, needing no archaic genome; it reports about 68% power at about 7% false discovery rate under its best-fit demographic model, with the Results cautioning that the true history is likely more complex. IntroUNET (Ray et al., 2024, *PLoS Genet.* 20:e1010657) reformulates tract detection as semantic segmentation: an *l*×*n*×*m* tensor of populations by haplotypes by sites in, a per-allele introgression probability of the same shape out, through a UNet++, with row order handled by seriating the more diverse population and matching the second to it by Kuhn–Munkres linear assignment. Its results and caveats belong together: AUC about 0.99 unidirectional and 0.98 bidirectional on simulations, accuracy comparable to ArchIE on ghost introgression but a higher false-positive rate, raw outputs needing Platt scaling, false positives severe enough in windows without introgression that analysis was restricted to windows with prior evidence, and unmodelled background selection increasing false negatives. ArchaicSeeker 3.0 (Wang et al., bioRxiv 10.64898/2026.05.05.722798) uses a Mamba-2 selective state-space backbone over 4,096-SNP windows with overlap-aware reassembly, compressing an arbitrary number of reference haplotypes into six per-site match statistics plus a distance channel so input width is independent of panel size; it reports the strongest macro-averaged F1 against ArchaicSeeker 2.0, IBDmix, hmmix, DAIseg and Sprime across single-pulse, multi-pulse and continuous gene-flow scenarios, and that filtering targets toward common variation substantially reduces detection, so low-frequency and private alleles carry much of the signal. Its Discussion names the interpretive limit: segments are identified relative to the archaic references available, so ghost lineages or archaic-archaic admixture yield real archaic ancestry that a Neanderthal/Denisovan labelling cannot represent (Ch. 99).

Method disagreement is large and measurable. ArchaicSeeker 3.0's concordance analysis on 1000 Genomes Europeans reports a 33.09 Mb four-way intersection alongside method-specific components of 10.53 Mb (IBDmix only), 7.14 Mb (AS3 only), 5.83 Mb (AS2 only) and 5.12 Mb (hmmix only). Using one caller's map as truth to validate another is circular.

## Failure modes with no methodological fix

**Background selection.** Purifying selection at linked sites reduces diversity with no adaptive event, which is the longest-lived sweep signature. Schrider (2020, *Genetics*) applied S/HIC to background-selection simulations built from real annotation and found 4.7% of replicates called as sweeps against about 4% under neutrality for a constant-size human model (P = 0.51), and 5.8% against 6.2% under a European bottleneck (P = 0.78), concluding that "BGS is not substantially more likely than neutrality to produce false signatures of hitchhiking" and that the primary effect is an elevated false-negative rate. The *Drosophila* excess was significant but under 1% and confined to low-recombining regions, while a contrived arrangement with a dense cluster of selected sites flanked by neutral sequence was called a sweep 32.5% of the time — so the result concerns realistic functional-element layouts, not background selection in principle.

**Recombination-rate variation.** Every statistic here is a function of local recombination rate under strict neutrality — EHH statistics directly, spectrum statistics through the variance of the coalescent, classifiers through their inputs — so a scan not conditioning on it ranks low-recombination regions highest. Stratified normalisation requires a high-quality map, which exists for a handful of species, and such maps are themselves estimated from linkage disequilibrium and therefore distorted by the sweeps being searched for.

**Phasing error and ascertainment.** Switch errors truncate extended haplotypes and pull iHS, nSL and XP-EHH toward the null non-uniformly, since error rates depend on heterozygosity and reference-panel match, so attenuation is worst in the populations least represented in the panel. Genotyping arrays select variants discovered in a particular panel, depleting rare variants and distorting the spectrum in a way that mimics balancing selection and masks sweeps; spectrum-based statistics are uninterpretable on array data without an explicit ascertainment model.

**No ground truth.** No set of genomic regions is known to have experienced a sweep, so a scan's false-positive rate on real data cannot be measured. Validation reduces to agreement with published candidate lists produced by earlier methods carrying the same confounders, and to a few functionally characterised loci — lactase persistence, *EDAR*, *SLC24A5*, the *Gste* cluster in *Anopheles* — which are the genome's strongest signals and therefore the least informative about where the detection threshold sits. Every accuracy figure attached to any of these methods is an accuracy on simulations.
