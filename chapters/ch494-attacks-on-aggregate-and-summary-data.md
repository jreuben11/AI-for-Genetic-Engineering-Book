# Chapter 494 - Attacks on Aggregate and Summary Data

- [Membership inference from allele frequencies](#membership-inference-from-allele-frequencies)
- [Beacon attacks](#beacon-attacks)
- [Attribute inference from summary statistics and polygenic scores](#attribute-inference-from-summary-statistics-and-polygenic-scores)
- [Model inversion against trained models](#model-inversion-against-trained-models)
- [What this implies for release design](#what-this-implies-for-release-design)

Aggregation was the standard defence before 2008: release allele frequencies, effect sizes and p-values, withhold the genotypes. The attacks in this chapter show that aggregates over high-dimensional genomic data leak membership, and that the leakage grows with the number of statistics released rather than with their individual precision. The threat model here is not an argument against sharing summary data; it is the specification that the defences of Ch. 495 to Ch. 498 have to meet.

## Membership inference from allele frequencies

Homer et al. (*PLoS Genet.* 2008, 4:e1000167) showed that given a target's genotypes, a case-group allele frequency vector, and a reference population frequency vector, one can test whether the target was in the case group. The statistic is the summed per-SNP distance of the target's genotype from the reference frequency minus its distance from the case frequency: if the target contributed to the case group, their genotypes pull the case frequencies marginally toward themselves at every one of hundreds of thousands of SNPs, and the accumulated evidence is decisive even though no single SNP is informative.

```python
import numpy as np
from scipy.stats import norm

def homer_statistic(target_dosage, case_freq, ref_freq):
    """D > 0 is evidence the target is in the case group.

    target_dosage: alternate allele dosage in {0,1,2} per SNP, scaled to [0,1]
    case_freq, ref_freq: alternate allele frequencies at the same SNPs
    """
    y = np.asarray(target_dosage, dtype=float) / 2.0
    return float(np.sum(np.abs(y - ref_freq) - np.abs(y - case_freq)))

def power_vs_pool_size(n_snps, pool_size, effect_scale=1.0, alpha=0.05, draws=4000,
                       seed=0):
    """Attack power as a function of how many SNPs are released and how many
    people are pooled. Power rises with sqrt(n_snps) and falls with pool_size,
    so a fixed pool is defeated by releasing enough markers."""
    rng = np.random.default_rng(seed)
    # Null: target absent. Alternative: target contributes 1/pool_size of the pool.
    sd = effect_scale / np.sqrt(n_snps)
    shift = effect_scale / (pool_size * sd)
    crit = norm.ppf(1 - alpha)
    null = rng.standard_normal(draws)
    alt = rng.standard_normal(draws) + shift
    return {"fpr": float((null > crit).mean()), "power": float((alt > crit).mean()),
            "ncp": float(shift)}
```

The structural point is visible in the non-centrality parameter: it scales as $\sqrt{m}/N$ for $m$ released SNPs and pool size $N$. Doubling the pool halves the signal; quadrupling the number of released markers doubles it. Since genomic releases describe millions of markers and cohorts number in the thousands, the attacker wins by default unless the number of released statistics is bounded.

The policy response was immediate and blunt. In August 2008 NIH and the Wellcome Trust withdrew public access to aggregate GWAS allele frequency data and moved it behind controlled access, where most of it remains. That decision is still the operative precedent: the default for GWAS aggregate data is restricted, not open, and the cost in lost reuse has never been recovered.

## Beacon attacks

The GA4GH Beacon protocol exposes the minimum conceivable interface: for a given variant, *is it present in this cohort?* — a single bit. Shringarpure and Bustamante (*Am. J. Hum. Genet.* 2015, 97:631–646) showed that repeated bits reconstruct membership. Their likelihood-ratio test compares the observed pattern of yes/no responses under membership against non-membership; the log-likelihood ratio reduces to a linear function of the number of "yes" responses, so the count of yesses is the sufficient statistic and the test does not require allele frequencies at all.

The measured query budgets are small. In a simulated beacon of 1,000 individuals over 500,000 SNPs, about 5,000 queries give over 95% power at a 5% false-positive rate. Against a 1000 Genomes CEU beacon of 65 individuals, 250 SNPs suffice at the same operating point. For real beacons the paper estimates about 582 queries for the 174-sample Personal Genome Project beacon, about 8,469 for a 2,535-sample 1000 Genomes phase 3 beacon, and about 240,494 for a Kaviar-derived beacon of 72,000 exomes — with re-identification possible under 50,000 queries for every beacon examined except the three largest. Query count scales as $n \propto N^{a'+1}$ in beacon size $N$, which is why size is a real but expensive defence: genome-wide protection requires tens of thousands of participants.

Rare variants carry nearly all of the signal, since a singleton answered "yes" is close to conclusive. This gives the defences their shape: censor singletons, answer only for variants above a frequency threshold, restrict beacons to single populations and single genes or exomes rather than whole genomes, and require authentication so that queries are attributable. Rate limiting was explicitly judged ineffective — it slows an attacker without bounding what they learn. Later work frames the choice as an explicit privacy-utility optimization over which queries to answer (arXiv:2302.01763) and as a game between beacon operator and attacker (arXiv:2406.01811), both of which give better frontiers than uniform censoring. An encrypted-count variant computes beacon responses under fully homomorphic encryption with bounded noise added to counts (arXiv:2606.20315), which addresses the operator-trust problem as well.

## Attribute inference from summary statistics and polygenic scores

Beyond membership, aggregates support attribute inference: learning a target's genotype or phenotype rather than their presence in a cohort. GWAS summary statistics released at full precision over correlated markers permit reconstruction of individual-level information when combined with a linkage-disequilibrium reference panel, because effect-size estimates across LD blocks are over-determined given the panel (medRxiv 10.1101/2025.09.09.25335252). The attack improves with better reference panels, so its strength increases over time for data already released.

Polygenic risk scores are a compact leak of a different kind. A published score is a weighted sum over known weights, so disclosing a person's score constrains their genotypes at the scored loci, and disclosing several scores over overlapping variant sets constrains them considerably more; the information leakage from PRS disclosure has been quantified directly (bioRxiv 10.64898/2026.02.16.706191). Consumer reporting of PRS therefore discloses more than a risk estimate — it discloses a projection of the genome onto a publicly known basis, and the basis is published precisely so that scores are reproducible.

## Model inversion against trained models

A trained model is an aggregate. Three attack families have been demonstrated against genomic models.

**Membership inference against trained genomic models** succeeds at measurable rates, with power depending heavily on what auxiliary data the attacker holds — in particular on whether they have reference data from the same population and platform (arXiv:2611.18909). Attacks on generative genomic models work better when biologically informed, exploiting LD structure rather than treating the sequence as arbitrary tokens (arXiv:2511.07503).

**Memorization in genomic language models** has been measured directly: GLMs reproduce training sequences at rates above what a background model predicts, with memorization varying across models and concentrated in distinctive, low-frequency sequence (arXiv:2603.08913).

**Embedding inversion** is the most consequential for current practice, because sharing embeddings instead of sequences has become a standard workaround for data-access restrictions. Kreuer, Ouaari and Pfeifer tested inversion of mean-pooled zero-shot embeddings from DNABERT-2, Evo 2 and Nucleotide Transformer v2 (arXiv:2603.06950). A single length-conditioned query decoder reconstructed NTv2 sequences at mean Levenshtein similarity of 0.98 at 10 nucleotides falling to 0.68 at 100, and Evo 2 sequences from near 1.00 at 15 nucleotides to 0.67 at 100; DNABERT-2 was more resistant, 0.56 to 0.51, but still above the random baseline at short lengths. They then ran a Homer-style linkage attack on the embeddings themselves: at SNP-enriched length-25 loci with known coordinates, Evo 2 and NTv2 reached 99% identification at 32 loci and DNABERT-2 at 256 loci; with alignment-based coordinate recovery the 99% budgets were 64 and 128 loci for Evo 2 and NTv2. Mean pooling destroys enough to make long sequences hard to reconstruct exactly, and not nearly enough to prevent identification, which is the operation that matters. A mean-pooled embedding of a person's genomic windows is personal data.

## What this implies for release design

The common structure of every attack here is accumulation: each released statistic contributes a small amount of evidence, and the attacker sums over an unbounded number of them. Three consequences follow for anyone designing a release.

Count the statistics, not their individual sensitivity. A single allele frequency leaks almost nothing; a million of them identify a cohort member. Any analysis that evaluates per-statistic disclosure risk and does not account for composition across the release will conclude, incorrectly, that the release is safe.

Rare variants are the dominant channel. Frequency thresholds, singleton censoring and minimum-cell-count rules are blunt but they target the right thing.

Derived artefacts inherit the problem. Embeddings, model weights, polygenic scores and synthetic datasets are all functions of the training data and all leak it at measurable rates. Treating any of them as a privacy-preserving substitute requires measuring the leakage, not asserting it — the subject of Ch. 498.
