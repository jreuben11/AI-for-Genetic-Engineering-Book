# Chapter 422 - Experimental Ground Truth

- [The assays](#the-assays)
- [How assay choice shapes the label distribution](#how-assay-choice-shapes-the-label-distribution)
- [Aggregating assays honestly](#aggregating-assays-honestly)
- [Cross-assay transfer is where the claim is tested](#cross-assay-transfer-is-where-the-claim-is-tested)

Every model in Part LIII is a fit to one of about six assays. The assays disagree, their label distributions differ by orders of magnitude in sensitivity and by construction in what they can detect at all, and the choice of assay therefore fixes what the model learns. Treating "validated off-target" as a single category across assays is the second-largest source of inflated performance in this field, after the split (Ch. 423).

## The assays

**GUIDE-seq** (Tsai et al., *Nature Biotechnology* 2015). Cells are nucleofected with a blunt double-stranded oligodeoxynucleotide (dsODN) tag alongside the nuclease. The tag integrates at DSBs by NHEJ; tag-containing loci are recovered by tag-specific amplification and sequenced. It measures breaks *in cells*, in native chromatin, which is its decisive advantage. Its limits are the integration efficiency of the tag (a break that is repaired precisely is never tagged), the requirement for a cell type that tolerates nucleofection of a dsODN, and sensitivity that falls off below roughly 0.1% indel frequency. Public GUIDE-seq panels are small: the Listgarten et al. (2018) compilation covers 22 guides with 56 validated events.

**CIRCLE-seq** (Tsai et al., *Nature Methods* 2017). Purified genomic DNA is sheared, circularized, and treated with Cas9 RNP *in vitro*; linearized circles are sequenced. Because it is cell-free and the background of uncut circles is removed by exonuclease, sensitivity is very high — it nominates more sites than GUIDE-seq, including many that are never cut in cells. It is blind to chromatin by construction. It is also the file nearly everyone trains on: the whole-dataset release contains 584,949 (guide, candidate-site) pairs with 7,371 validated cleavage events, a 1.26% positive rate, across exactly ten guides.

**CHANGE-seq** (Lazzarotto et al., *Nature Biotechnology* 2020). A tagmentation-based circularization scheme that scales CIRCLE-seq to higher throughput and lower input, run across a panel of guides and multiple primary cell contexts. Its contribution to the modelling literature is the pairing of cell-free nomination with matched *in-cellulo* validation, which quantified the effect of chromatin on genome-wide activity: the set of sites cut in cells is a chromatin-filtered subset of the sites cut in naked DNA, and the filtering is strong enough that a cell-free-trained site ranker systematically over-predicts in closed chromatin. This is the empirical basis for the accessibility channels in Ch. 419 and Ch. 420, and for cell-type-conditioned models such as those adding epigenetic tracks per cell type.

**SITE-Seq** (Cameron et al., *Nature Methods* 2017). Also biochemical: RNP treatment of high-molecular-weight genomic DNA, biotinylated adapter capture of cut ends, with an RNP dose titration. The dose series is the distinguishing feature — it separates sites cut only at saturating enzyme from sites cut at low dose, which is closer to the quantity a therapeutic programme cares about. Nine guides in the public release.

**Digenome-seq** (Kim et al., *Nature Methods* 2015). *In-vitro* digestion followed by whole-genome sequencing; off-target sites appear as vertical alignment patterns of 5′ ends at a fixed position. Conceptually the simplest and the most expensive per guide, since it requires genome-wide coverage per condition.

**DISCOVER-seq** (Wienert et al., *Science* 2019). ChIP-seq for MRE11, which is recruited to DSB ends by the repair machinery, so the readout is endogenous repair-factor occupancy rather than an exogenous tag. It works in tissues and in vivo, including in mouse liver after AAV delivery, which no tag-based method does. Sensitivity is lower and the signal is transient, so timing relative to editing matters.

**Targeted deep sequencing (rhAmpSeq, amplicon panels).** Not a nomination assay: a validation assay. Nominated sites are amplified and sequenced to 10⁴-10⁶× depth in the relevant cell type, which is the only way to put a quantitative indel frequency with a limit of detection on a specific site. Every therapeutic off-target package is ultimately a targeted panel; nomination assays exist to decide what goes on the panel (Ch. 488).

## How assay choice shapes the label distribution

Four consequences follow directly.

**Prevalence differs by an order of magnitude.** A cell-free assay nominates several hundred to a few thousand sites per guide; an in-cell assay nominates a few to a few dozen. Training a classifier on the union, with "validated" as the positive class, makes assay sensitivity the dominant feature. In the measured CIRCLE-seq cohort, per-guide validated burden has a median of 381 sites with a range of 169-2,513 — a spread that an in-cell assay would not reproduce.

**Label semantics differ.** GUIDE-seq read counts are tag integration events; CIRCLE-seq counts are cut circles; SITE-Seq counts are dose-dependent capture events; amplicon data are indel frequencies. These are on incompatible scales. Pooling them and computing a single correlation rewards separating assays as much as ranking sites within one, and produces a pooled coefficient that can exceed every within-assay coefficient (Ch. 421). Report within-assay.

**Chromatin presence or absence is a hard partition, not a covariate.** The cell-free assays contain no chromatin information even in principle, so a model trained on them cannot learn accessibility and will not transfer to cell-type-specific prediction regardless of capacity. Conversely an in-cell assay confounds accessibility with everything else about the cell type.

**Detection floor sets the negative class.** "Not validated" means "below this assay's limit of detection in this experiment", not "not cleaved". For a therapeutic claim the quantity needed is an upper bound on activity at a specified sensitivity, which requires the targeted panel and its stated LOD. A classifier trained with censored negatives and evaluated by AUC reports a number that is partly a function of sequencing depth.

## Aggregating assays honestly

The defensible formulations are hierarchical. Treat the assay as a grouping variable with its own scale and offset, fit a shared latent site-activity term, and report per-assay performance:

```python
import jax, jax.numpy as jnp, flax.linen as nn

class HierarchicalOffTarget(nn.Module):
    """Shared latent cleavage propensity; per-assay affine calibration.

    Latent z(x) is assay-independent; each assay a observes
        y_a ~ Normal(alpha_a + beta_a * z(x), sigma_a)
    so scales and offsets are absorbed rather than learned into z.
    """
    n_assays: int

    @nn.compact
    def __call__(self, x, assay_id):
        h = x
        for w, k in ((64, 3), (64, 5)):
            h = nn.relu(nn.Conv(w, (k,), padding="SAME")(h))
        z = nn.Dense(1)(h.mean(axis=1)).squeeze(-1)
        alpha = self.param("alpha", nn.initializers.zeros, (self.n_assays,))
        log_beta = self.param("log_beta", nn.initializers.zeros, (self.n_assays,))
        log_sigma = self.param("log_sigma", nn.initializers.zeros, (self.n_assays,))
        mu = alpha[assay_id] + jnp.exp(log_beta[assay_id]) * z
        return z, mu, jnp.exp(log_sigma[assay_id])

def gaussian_nll(mu, sigma, y):
    return (0.5 * ((y - mu) / sigma) ** 2 + jnp.log(sigma)).mean()
```

The latent `z` is the transferable quantity and the per-assay parameters are nuisance. Evaluate `z` by within-assay Spearman on held-out *guides*, assay by assay, and report every assay including the ones where it fails. A model whose `z` ranks well only in the assay that contributed most rows has learned that assay.

## Cross-assay transfer is where the claim is tested

If an off-target model captures mechanism rather than assay, it should transfer from a cell-free nomination assay to an in-cell one. Published attempts at that transfer are few and the results are poor; the honest summary is that cell-free-trained site rankers over-predict in cells by an amount that depends on chromatin state, and that a small in-domain calibration cohort repairs the calibration even when it cannot repair the ranking (Ch. 475: recalibrating a conformal quantile on ~50 target-domain labels restored nominal coverage in every panel tested, shifted inputs or not).

The operational recommendation that follows is unglamorous and well supported: nominate cell-free because it is sensitive and cheap, re-nominate in-cell in the relevant cell type if the programme is therapeutic, validate by targeted deep sequencing with a stated LOD, and use the computational model only to order the panel. The cohort-size arithmetic of Ch. 423 says why the model cannot carry more weight than that: the validated cohorts the field has are two orders of magnitude smaller than any distribution-free safety certificate requires.
