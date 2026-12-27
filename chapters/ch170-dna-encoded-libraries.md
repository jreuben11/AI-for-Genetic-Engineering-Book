# Chapter 170 - DNA-Encoded Libraries

- [The experiment](#the-experiment)
- [Counts are not affinities](#counts-are-not-affinities)
- [Machine learning on DEL data](#machine-learning-on-del-data)
  - [Loss functions for count data](#loss-functions-for-count-data)
  - [Denoising frameworks](#denoising-frameworks)
  - [Public benchmarks](#public-benchmarks)
  - [Does a DEL-trained model generalize?](#does-a-del-trained-model-generalize)
- [From DEL hit to compound](#from-del-hit-to-compound)
- [What DEL data is and is not good for](#what-del-data-is-and-is-not-good-for)

A DNA-encoded library attaches a unique DNA barcode to every member of a combinatorial chemical library, so that $10^8$–$10^{10}$ compounds can be screened in one tube and the binders identified by sequencing. For machine learning it is the only source of binding data generated at scale under a single protocol, which makes it the most interesting training set in the field and the most structurally peculiar.

## The experiment

**Synthesis** is split-and-pool. Divide the DNA-tagged starting material into $n_1$ wells, react each with a different building block, ligate a distinct DNA codon encoding that building block, pool, and repeat for cycles 2 and 3. After three cycles the library has $n_1 n_2 n_3$ members, each carrying a barcode that reads out its synthetic history. A 3-cycle library with 200 × 300 × 500 building blocks is 30 million members, built in a few hundred reactions.

The chemistry is constrained by the DNA: reactions must run in water or water/organic mixtures, at mild pH (DNA depurinates below ~pH 4) and moderate temperature, with no strong oxidants or reductants. This restricts DEL chemistry to a few dozen robust transformations — amide coupling, reductive amination, SNAr, Suzuki, click, sulfonylation, acylation, Boc deprotection. The consequence for modelling is important: **a DEL occupies a narrow, highly structured region of chemical space**, with every member carrying the scaffold topology its reaction sequence imposes.

**Selection** immobilizes the target protein (usually on beads, via a tag), incubates the library, washes away non-binders, elutes or heat-denatures to release the bound fraction, PCR-amplifies the barcodes and sequences them. The readout is a count per barcode. A matched control selection — beads with no protein, or protein with a competing ligand — supplies the background.

Formats worth distinguishing: on-bead versus in-solution selection; affinity-based versus activity-based; and newer variants that screen in more native contexts — microfluidic agarose microdroplets allow DEL screening closer to intracellular conditions (bioRxiv 10.64898/2026.02.15.706034), and automation of the split-and-pool step on magnetic anion-exchange resin removes the last manual stage of the workflow (bioRxiv 10.64898/2026.10.21.760614).

## Counts are not affinities

The read count for a barcode is a noisy, non-linear function of affinity convolved with everything else in the experiment. The noise sources, in rough order of severity:

- **Sampling noise.** A library of $10^9$ members sequenced to $10^7$ reads gives most members zero reads. Counts are sparse, over-dispersed, and Poisson at best.
- **PCR amplification bias.** Efficiency varies with barcode sequence and GC content; UMIs on the barcode mitigate this and are now standard.
- **Synthesis yield.** A member whose third-cycle reaction failed is present at low copy number or as a truncate, so its count is low independent of binding. Library quality control measures this in aggregate and not per member.
- **DNA-mediated and matrix binding.** Compounds that stick to the beads, the tag, or the linker enrich without binding the target.
- **Avidity.** Multiple copies of one member on one bead, or DNA duplex formation, create multivalent binding.
- **Truncates and side products.** The actual chemical entity may not be the intended one.

The standard analysis is enrichment over control. A defensible minimal version models the counts rather than ratios:

```python
import numpy as np
from scipy.stats import nbinom

def enrichment(counts_target, counts_control, n_target, n_control, prior=1.0):
    """Log enrichment with a pseudo-count, normalized by sequencing depth.
    Returns the log2 ratio and a crude Poisson standard error."""
    p = (counts_target + prior) / (n_target + prior)
    q = (counts_control + prior) / (n_control + prior)
    le = np.log2(p / q)
    se = np.sqrt(1.0 / (counts_target + prior) + 1.0 / (counts_control + prior)) / np.log(2)
    return le, se

def disynthon_aggregate(counts, codon1, codon2, codon3):
    """Aggregate counts over pairs of cycles. A real binder usually shows
    enrichment across a whole disynthon family, not at one trisynthon."""
    import pandas as pd
    df = pd.DataFrame({"c": counts, "a": codon1, "b": codon2, "d": codon3})
    return {"ab": df.groupby(["a", "b"])["c"].agg(["sum", "size", "mean"]),
            "ac": df.groupby(["a", "d"])["c"].agg(["sum", "size", "mean"]),
            "bc": df.groupby(["b", "d"])["c"].agg(["sum", "size", "mean"])}
```

**Disynthon aggregation is the single most useful analysis step.** A genuine binding motif appears as enrichment across an entire family sharing two building blocks, because the third position tolerates variation. A single highly enriched trisynthon with no supporting family is almost always noise. Hit-calling procedures in production compare each member's enrichment against multiple control selections and only call members whose enrichment is significant and family-supported.

Normalization methods continue to be developed (bioRxiv 10.64898/2026.01.20.700605), and the reason is that the standard log-enrichment with a pseudo-count is known to be inadequate for low-count regimes, which is most of the library.

## Machine learning on DEL data

### Loss functions for count data

Training a regressor on log-enrichment treats a zero-count member identically to a well-measured weak binder. The better formulation models the count-generating process. The reference approach (arXiv:2108.12471) uses an uncertainty-aware probabilistic loss: a negative-binomial or zero-inflated Poisson likelihood for the observed counts, with the model predicting the latent enrichment parameter, so that members with few reads contribute proportionally little gradient.

```python
import jax.numpy as jnp
from jax.scipy.special import gammaln

def negbinom_nll(log_mu, k, r):
    """Negative-binomial NLL. log_mu: predicted log mean count.
    k: observed counts. r: dispersion (fitted per library, not per compound)."""
    mu = jnp.exp(log_mu)
    return -(gammaln(k + r) - gammaln(r) - gammaln(k + 1.0)
             + r * jnp.log(r / (r + mu)) + k * jnp.log(mu / (r + mu)))

def del_loss(model_out, counts_target, counts_control, depth_ratio, r=2.0):
    """Model predicts log enrichment; expected target count follows from the
    control count and the depth ratio, so the control acts as an offset."""
    log_mu = model_out + jnp.log(jnp.maximum(counts_control, 0.5)) + jnp.log(depth_ratio)
    return negbinom_nll(log_mu, counts_target, r).mean()
```

### Denoising frameworks

DEL-Ranking (arXiv:2410.14946) reframes denoising as a ranking-correction problem: enforce consistency between the model's predicted ordering and the counts' ordering while correcting activity-level inconsistencies, on the view that counts carry ordinal rather than cardinal information. DEL-Fusion (arXiv:2409.05916) uses multimodal pretraining — atom, fragment and molecule-level views — before fitting counts. Both report gains over naive regression on held-out activity data, which is the right endpoint.

### Public benchmarks

DEL data is overwhelmingly proprietary. The public sets that enable method development:

- **KinDEL** (Insitro, arXiv:2410.08938): DEL screens against two kinases (DDR1 and MAPK14) with held-out on-DNA and off-DNA measured affinities for validation — the latter being the critical piece, since it tests whether a DEL-trained model predicts real binding.
- **BELKA** (Leash Biosciences): a large encoded library for chemical assessment, used as a public ML benchmark.
- **CA-DEL** (arXiv:2605.07439): an open multi-target, multi-modal benchmark for learning from DEL screens.

### Does a DEL-trained model generalize?

This is the open question the outline flags, and 2026 produced the most informative answer.

**Hermes** (Leash Biosciences, arXiv:2602.13503) trained a lightweight sequence-only transformer — ESM2 protein embeddings and ChemBERTa ligand embeddings, interleaved self- and cross-attention, attention pooling, MLP head, ensembled over 9 checkpoints — **exclusively on binarized DEL data**: the proprietary 6.5-million-member 3-cycle Kin0 library screened against up to 239 proteins, roughly two-thirds kinases, with hit-calling against multiple controls and stratified hard-negative sampling.

Results, as per-protein mean AUROC:

| Benchmark | Hermes | Boltz-2 | XGBoost on the same DEL data |
|---|---|---|---|
| DEL, held-out proteins (same library) | 0.683 | 0.639 | **0.745** |
| DEL, novel library (AMA020), mostly seen proteins | 0.562 | **0.608** | 0.504 |
| Public binders vs property-matched decoys | 0.662 (kinase) / 0.561 (other) | — | ~0.5 |
| MF-PCBA confirmed actives vs HTS inactives | 0.554 | **0.789** | 0.507 |

Read carefully, this says several things at once.

1. **DEL data alone does train a model that transfers above chance** to unseen proteins, unseen chemistry, and entirely different assay systems. That is the paper's claim and it is supported.
2. **The transfer is modest.** AUROC 0.55–0.68 is a weak classifier. Useful for enrichment in a large screen; not useful for deciding about a specific compound.
3. **Within-family targeting works.** Kinases, two-thirds of the training data, generalized better (0.733 vs 0.623 on the protein split), which argues for deliberately generating DEL data for an under-represented target family rather than for generic scale.
4. **An XGBoost baseline on ESM2 + ECFP4 beat the transformer on the same-library split (0.745)** and was at chance everywhere else. This is a clean separation: the same-library split is substantially memorization, and the transformer's advantage appears only where memorization is unavailable. Any DEL-ML result reported on a same-library, held-out-protein split should be read as mostly measuring enrichment density in that library.
5. **Boltz-2 wins on MF-PCBA by a wide margin (0.789)**, with the caveat the authors state: an unknown portion of MF-PCBA may be in Boltz-2's training data. Boltz-2's near-perfect BRD4 result on the novel-library split is attributed to direct leakage from public BRD4–benzimidazole structures.
6. **Speed is the practical differentiator.** Hermes runs at 28.2 samples/s/GPU (H200) against Boltz-2's ~0.04 samples/s/GPU (H100) — roughly 500–700× after accounting for hardware. For a $10^9$-compound screen that is the difference between feasible and not.

The complementary question — how large a DEL must be to train a high-resolution binding model — has been attacked by an energy-pixels argument (Insitro, arXiv:2611.17121), whose framing is the right one: finding a hit from a DEL is no longer hard; building a model good enough to design from is.

Independent assessment of generalizability for both ML and physics-based methods using DEL data (bioRxiv 10.64898/2026.04.18.719394) reaches a compatible position: generalization beyond the DEL's own chemistry is the limiting factor for every method class.

## From DEL hit to compound

A DEL hit is a barcode, not a molecule you can assay. The path from one to the other:

1. **Off-DNA resynthesis.** Make the compound without the DNA. Yields are variable and the structure may differ from the intended one, because on-DNA chemistry tolerances differ from off-DNA.
2. **Confirm the activity.** DEL enrichment and off-DNA potency correlate poorly. Confirmation rates of 10–50% are typical, and the failures are not random — compounds whose enrichment came from DNA-mediated binding or avidity fail systematically.
3. **The linker problem.** The DEL member carried its DNA at a specific attachment point, so the SAR observed in the selection is SAR *in the presence of a large polyanion at that vector*. The off-DNA compound lacks it, and the attachment position becomes a design variable the selection never tested. This is the structural reason DEL SAR does not transfer cleanly.
4. **Expand into make-on-demand space.** The productive use of a DEL hit is as a query against a catalogue (Ch. 156), not as a lead itself: find the catalogue analogues of the confirmed hit, which are made off-DNA by normal chemistry and are purchasable. DEL-initialized generative workflows against make-on-demand catalogues formalize this, and it is where DEL's combinatorial breadth pays off — the DEL identifies the motif, the catalogue supplies the optimizable series.

**JEDEL** (arXiv:2606.23745) runs the problem in reverse, generating synthesis-ready DELs from 3D pharmacophore representations of known actives — designing the library for the target rather than screening a general-purpose one.

## What DEL data is and is not good for

**Good for:**
- Finding binding motifs against a target with no known chemical matter, including targets refractory to conventional HTS.
- Supplying $10^6$–$10^9$ labelled examples under one protocol, for a target family, at a cost no other binding assay approaches.
- Training classifiers that enrich large virtual libraries, at inference speeds compatible with $10^9$ compounds.
- Mapping a target family: a DEL screened against 200 kinases gives a selectivity landscape that no other method produces (Ch. 172).

**Not good for:**
- Affinity. Counts are an ordinal, noisy, confounded proxy.
- Chemistry outside DEL-compatible reactions, which is most of medicinal chemistry.
- SAR that transfers off-DNA without confirmation.
- Training a model expected to generalize to non-DEL chemical space — the evidence says it transfers, weakly, and that the within-library numbers overstate it by a large factor.

**Evaluation requirements** for a DEL-ML claim: report a held-out *protein* split and a held-out *library* split separately, since they measure different things and the former is largely memorization; include an XGBoost-on-embeddings baseline trained on identical data, because that baseline separates memorization from learning; and validate against off-DNA measured affinities, not against held-out counts, since held-out counts share every bias of the training counts.
