# Chapter 151 - Synthetic Promoter Engineering

- [Expert knowledge plus a learned model](#expert-knowledge-plus-a-learned-model)
- [Measured results](#measured-results)
- [Prokaryotic versus eukaryotic design](#prokaryotic-versus-eukaryotic-design)
- [Dynamic range and leakiness](#dynamic-range-and-leakiness)
- [Host portability](#host-portability)
- [Alternative generative formulations](#alternative-generative-formulations)

## Expert knowledge plus a learned model

A promoter has a part whose function is understood and a part that is not. The understood part is the core: in *E. coli*, the $\sigma^{70}$ -35 and -10 hexamers and the spacer length between them; in an inducible system, the operator sites that the regulator binds; in mammalian systems, a minimal core promoter plus response elements. The rest — the flanking sequence around and between these elements — measurably changes output by an order of magnitude or more, and no rule describes how.

DeepSEED (*Nat. Commun.* 2023, s41467-023-41899-y) exploits that split directly. The expert-defined elements are fixed as a *seed*, and a learned model designs everything around them.

**Architecture.** A conditional GAN with attention layers and residual convolution blocks takes the fixed seed motifs plus a latent vector and generates the flanking sequence, trained as a WGAN-GP with an added L1 loss. A separate DenseNet-LSTM predictor — a 1D convolution first layer, four dense blocks, a fully connected head — predicts promoter activity. A genetic algorithm then optimises the generator's latent input $z$ to maximise the predicted property.

Optimising in the generator's latent space rather than in sequence space is the structural choice worth transferring. Every point in latent space decodes to a sequence the generator considers plausible, so the search cannot leave the learned manifold — which is the same off-distribution control that Ch. 143 and Ch. 149 reach for by other means, obtained here for free from the parameterisation.

**What is fixed and what is designed.** For constitutive promoters the seed is the -10/-35 elements and their spacing; for IPTG-inducible promoters, the -10/-35 elements, spacer and lacO sites; for Dox-inducible mammalian promoters, the miniCMV core and tetO sites. The generator and genetic algorithm fill in everything else.

**Data.** For *E. coli*, the Johns et al. MPRA dataset of 165 bp regulatory sequences, filtered to functional promoters with defined -10/-35 elements. For mammalian Dox-inducible design, the generator trained on 150 bp HEK293 enhancer sequences from HACER (26,604 sequences) and the predictor on Ernst et al. RNA-seq data.

## Measured results

**Constitutive *E. coli*** (48 designs, 16 for each of three starting promoters). Average activity rose 1.42$\times$, 4.11$\times$ and 33.43$\times$ over random-flank controls for the three starting promoters, and 6.73$\times$ on average over an earlier whole-sequence design method.

The spread from 1.42$\times$ to 33.43$\times$ across three starting promoters is the result to take seriously. The method's value depends almost entirely on how much headroom the starting promoter's flanks leave, and a single average across starting points would conceal that. The appropriate control is the random-flank comparison used here, not a comparison against a natural promoter, since it isolates the contribution of the designed flanks from that of the seed.

**IPTG-inducible *E. coli*** (75 designs, 3 selected from each of 25 backbones). Induced expression reached 8.96$\times$, 6.54$\times$ and 47.96$\times$ that of direct lacO-substitution promoters with 2, 3 and 4 lacO sites; fold-change was 2.20$\times$ and 2.94$\times$ higher for the 3- and 4-lacO designs. Simply substituting lacO sites into a promoter cut induced expression by 52.8-97.1%, which is the problem the method solves: inserting an operator disrupts the flanking context the promoter needs, and redesigning the flanks around the inserted operator restores it.

The 2-lacO designs had *lower* fold-change than substitution promoters because of higher leaky expression — the general failure mode of optimising induced output without constraining the uninduced state. Dynamic range is a ratio, and a method that maximises the numerator will raise the denominator too unless told not to.

**Dox-inducible HEK293** (12 optimised 3-tetO designs, plus 18 combined 7-tetO designs). For 3-tetO designs, 75% exceeded the template in expression, up to 2.46$\times$, and 50% in fold-change, up to 1.41$\times$. For 7-tetO combinations, 77.8% improved induced activity (average 1.13$\times$, maximum 1.23$\times$) and 83.3% improved fold-change, up to 1.61$\times$.

Mammalian gains are much smaller than prokaryotic ones. The plausible reason is that mammalian promoter output depends on chromatin context, integration site and trans-factor availability (Ch. 147), so sequence explains less of the variance and the fraction a sequence model can optimise is correspondingly smaller.

## Prokaryotic versus eukaryotic design

| | Prokaryotic | Eukaryotic |
|---|---|---|
| Core elements | -35/-10 hexamers, spacer length | TATA / initiator / CpG island, or minimal core |
| Regulation | Operator sites, $\sigma$-factor choice | Response elements, chromatin state |
| Spacer | Length is a primary design variable | Less determinative |
| Context dependence | Plasmid copy number, host strain, growth rate | Integration site, chromatin, cell type |
| Measured design gains | Up to tens of fold over controls | ~1.1-2.5$\times$ over template |
| Dominant failure | Leakiness, host load | Silencing, position effects |

Spacer length deserves emphasis as a prokaryotic design variable because it is discrete, small-ranged (typically 15-19 bp with 17 optimal for $\sigma^{70}$) and strongly determinative, which makes it the cheapest thing to vary systematically and the one most often left at the template value.

## Dynamic range and leakiness

For an inducible promoter the objective is a ratio, and the two terms must be constrained separately:

```python
import numpy as np

def inducible_objective(pred_on, pred_off, min_on, max_off, w_fold=1.0, w_leak=5.0):
    """Fold-change with an explicit leakiness penalty and a floor on induced output.
    Optimising fold-change alone selects promoters that are off in both states;
    optimising induced output alone selects leaky ones (the 2-lacO failure)."""
    fold = np.log2((pred_on + 1e-6) / (pred_off + 1e-6))
    leak_penalty = w_leak * np.maximum(0.0, pred_off - max_off)
    on_penalty = w_leak * np.maximum(0.0, min_on - pred_on)
    return w_fold * fold - leak_penalty - on_penalty

def spacer_scan(seed_minus35: str, seed_minus10: str, flank_fn, predictor,
                lengths=range(15, 20)):
    """Spacer length is discrete, small-ranged and strongly determinative in
    prokaryotes. Scanning it costs five designs and is frequently skipped."""
    out = []
    for L in lengths:
        spacer = "N" * L
        seq = flank_fn(seed_minus35 + spacer + seed_minus10)
        out.append({"spacer_len": L, "predicted": float(predictor(seq)), "seq": seq})
    return sorted(out, key=lambda r: -r["predicted"])
```

## Host portability

A promoter characterised in one host rarely transfers. The determinants are the $\sigma$-factor repertoire and its sequence preferences, the host's transcription factor complement which may bind designed flanks adventitiously, codon and GC composition norms that affect whether the sequence is even stably maintained, and the RBS and 5' UTR interaction with the host's ribosome (Ch. 123).

Design strategies for portability: restrict to the consensus core elements of the broadest-host $\sigma$ factor; screen designed sequences against the target host's known transcription factor motifs to remove unintended sites; keep GC content within the host's range; and validate in each host rather than assuming transfer. The last is not avoidable — portability is the property least well predicted by any current model, because the training data for each host is a separate MPRA and no model spans them with calibration (Ch. 15).

## Alternative generative formulations

Multinomial diffusion over discrete nucleotides has been applied to synthetic *E. coli* promoter design (PMC11550136), replacing the GAN with a discrete diffusion generator (Ch. 139) and removing the adversarial training instabilities that make GAN-based sequence generators difficult to tune. The seeded-flank formulation is orthogonal to the choice of generator: any conditional generative model that accepts a fixed subsequence as a constraint can occupy the generator's role, including a masked gLM (Ch. 117) prompted with the seed in place.
