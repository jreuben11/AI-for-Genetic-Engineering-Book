# Chapter 148 - Predictive Oracles for Regulatory Activity

- [What an oracle must do for design](#what-an-oracle-must-do-for-design)
- [Regulatory logic from random sequence](#regulatory-logic-from-random-sequence)
- [Malinois and mammalian MPRA oracles](#malinois-and-mammalian-mpra-oracles)
- [Accessibility oracles and single-cell resolution](#accessibility-oracles-and-single-cell-resolution)
- [Improving oracles with synthetic perturbation supervision](#improving-oracles-with-synthetic-perturbation-supervision)
- [Building and using an oracle](#building-and-using-an-oracle)
- [The multi-scale cis-regulatory code](#the-multi-scale-cis-regulatory-code)

## What an oracle must do for design

A design loop needs a function from sequence to activity that is accurate, cheap, differentiable or at least queryable at scale, and valid off the natural distribution. The epigenome and track models of Ch. 120 and Ch. 124 satisfy the first three and fail the fourth: they are trained on reference genomic sequence, and designed sequences are not reference genomic sequence.

Massively parallel reporter assays fix that failure by measuring activity for sequences that do not occur in any genome, including random and synthetic ones. An MPRA synthesises a library of candidate elements upstream of a reporter with a barcode, transfects or integrates it, and sequences RNA and DNA barcodes to give each element an activity score as the RNA/DNA ratio. An oracle trained on MPRA data has training support in exactly the region a design loop explores.

## Regulatory logic from random sequence

The strongest demonstration that sequence-to-expression is learnable comes from training on random sequence at scale. Expression was measured for over 30 million random 80 bp promoters in complex medium and over 20 million in defined medium by a Sort-seq "gigantic parallel reporter assay" in *S. cerevisiae* (Vaishnav et al., *Nature* 2022) — each sequence upstream of a YFP reporter on a low-copy plasmid, cells sorted into 18 expression bins, promoters in each bin sequenced. Convolutional networks trained per medium reached Pearson $r = 0.960$ on *native* yeast promoter test sequences, about a 45% error reduction against the authors' earlier biochemical model.

Training on random sequence and testing on native sequence is the correct generalisation direction and the reason this result matters: a model trained on $10^7$ random sequences predicts natural promoters it has never seen, so it has learned the regulatory code rather than the identity of yeast promoters. The converse — training on natural sequence and testing on designs — is the direction every genomic track model is asked to generalise in, and it is the harder one.

The design experiment on the same model: a genetic algorithm from 100,000 random starting sequences, 10 generations, top 500 synthesised and tested. Designed sequences drove more extreme expression than over 99% of native sequences (99.6% for high, 99.3% for low), and about 20% exceeded the most extreme native sequence tested (23.5% high, 18.4% low). A model fitted to $5\times10^7$ measurements can design yeast promoters stronger than anything evolution produced in that organism — because evolution was not optimising for maximum expression.

## Malinois and mammalian MPRA oracles

For mammalian cells the reference oracle is Malinois (Gosai et al., *Nature* 2024), a deep convolutional network adapted from Basset: three convolutional layers with batch normalisation and max pooling, a fully connected layer, and branched linear output heads, with hyperparameters tuned by Bayesian optimisation. It was trained on 776,474 200-nucleotide sequences from one laboratory's MPRA pipeline across K562, HepG2 and SK-N-SH cells, reaching Pearson $r = 0.88$-$0.89$ against measured activity on held-out chromosomes 7 and 13.

Three design decisions in that model are worth transferring. The branched output head gives one head per cell type over a shared trunk, so the trunk learns general regulatory features and the heads learn cell-type-specific readout — which is what makes a differential specificity objective computable in one forward pass. Training on a single laboratory's pipeline avoids the inter-assay calibration problem (Ch. 15) at the cost of inheriting that pipeline's biases. And held-out *chromosomes* rather than held-out random sequences is the minimum defensible split, since MPRA libraries are tiled and neighbouring tiles overlap (Ch. 14).

$r = 0.88$-$0.89$ is high for this field and still means substantial per-sequence error. A design predicted to be in the top percentile may be in the top decile, which is why campaigns design thousands and test them rather than designing ten.

## Accessibility oracles and single-cell resolution

Where no MPRA exists for the target cell type — which is most cell types — accessibility models substitute. ChromBPNet gives base-resolution, bias-corrected accessibility with motif-level attributions (Ch. 124); CREsted (bioRxiv 2025.04.02.646812) provides end-to-end enhancer modelling, explanation and design across tissues and species from scATAC data; fine-tuned Borzoi extends track prediction to rare cell states (Ch. 149). Single-cell atlases are what make this possible: a cell type with a few thousand cells in an scATAC atlas can have an oracle, whereas MPRA in that cell type would require isolating and transfecting it.

The substitution is imperfect in a specific way. Accessibility is necessary but not sufficient for activity: an accessible region may be poised and inactive, and a designed sequence predicted to be accessible may not drive transcription. MPRA and accessibility oracles therefore disagree, and the disagreement is informative rather than noise — a design that both predict favourably is a better bet than one favoured by either alone (Ch. 154).

A further measured limitation: strong prediction of average effects conceals weaker prediction of context-specific effects, and accurate prediction of combined mutation effects does not imply accurate prediction of their interactions (Ch. 122). A design composed of several edits, each individually well predicted, is not thereby well predicted.

## Improving oracles with synthetic perturbation supervision

Sequence-to-function models are trained predominantly on reference-genome sequence, so they see few examples of what a mutation does. Supervising with synthetic MPRA perturbation data — measured effects of designed variants rather than natural sequence alone — improves variant-effect prediction (bioRxiv 10.64898/2026.11.02.763699). This closes the loop from the design side: the data a design campaign generates are exactly the data the oracle needs, and a campaign that does not feed its measurements back is discarding its most valuable product.

## Building and using an oracle

```python
import jax, jax.numpy as jnp, flax.linen as nn
import numpy as np

class BranchedCRE(nn.Module):
    """Shared convolutional trunk, one linear head per cell type. The branched head
    is what makes a differential specificity objective computable in one pass."""
    n_cell_types: int = 3
    widths: tuple = (300, 200, 200)
    kernels: tuple = (19, 11, 7)

    @nn.compact
    def __call__(self, x, train: bool = True):      # x: (B, L, 4) one-hot
        for w, k in zip(self.widths, self.kernels):
            x = nn.Conv(w, (k,), padding="SAME")(x)
            x = nn.BatchNorm(use_running_average=not train)(x)
            x = nn.relu(x)
            x = nn.max_pool(x, (3,), strides=(3,))
        x = x.reshape(x.shape[0], -1)
        x = nn.relu(nn.Dense(300)(x))
        x = nn.Dropout(0.2, deterministic=not train)(x)
        return nn.Dense(self.n_cell_types)(x)       # (B, n_cell_types)

def min_gap(pred, target_idx):
    """MinGap: on-target activity minus the highest off-target activity.
    This, not on-target activity, is the specificity objective. Maximising
    on-target alone produces sequences active everywhere."""
    on = pred[:, target_idx]
    off = jnp.max(jnp.delete(pred, target_idx, axis=1), axis=1)
    return on - off

def design_objective(pred, target_idx, w_activity=1.0, w_specificity=1.0):
    return w_activity * pred[:, target_idx] + w_specificity * min_gap(pred, target_idx)
```

```python
def reliability_check(oracle_fn, measured_seqs, measured_vals, designed_seqs):
    """Before trusting an oracle inside a design loop, establish where it holds.
    Compares the oracle's predictions on designs against the range it was fitted on;
    predictions outside that range are extrapolation, not predictions."""
    import numpy as np
    from scipy.stats import pearsonr, spearmanr
    p = np.asarray(oracle_fn(measured_seqs)); m = np.asarray(measured_vals)
    d = np.asarray(oracle_fn(designed_seqs))
    return {
        "pearson": float(pearsonr(p, m)[0]),
        "spearman": float(spearmanr(p, m)[0]),
        "train_range": (float(m.min()), float(m.max())),
        "frac_designs_above_train_max": float((d > m.max()).mean()),
        "frac_designs_in_top_decile_of_train": float((d > np.quantile(m, 0.9)).mean()),
    }
```

`frac_designs_above_train_max` is the diagnostic that matters. Designs predicted above anything the oracle was fitted on are extrapolations, and the design campaigns that work report what fraction of their output sits in that regime and treat it with suspicion (Ch. 143).

## The multi-scale cis-regulatory code

Activity depends on features at several scales simultaneously: individual motif affinity, motif number and arrangement (grammar), nucleosome positioning and local shape, the chromatin environment of the integration site, and three-dimensional contact with the target promoter. An MPRA oracle sees the first three because its library is episomal or integrated at a fixed site, and is blind to the last two by construction. A genomic track model sees the last two and generalises poorly to non-genomic sequence.

Neither class answers the question a gene therapy application asks — what will this element do when integrated at this locus in this tissue — which is why the campaigns in Ch. 149 end with transgenic validation. The oracle's role is to compress $10^{120}$ candidates to $10^3$ testable ones, not to predict the final answer.
