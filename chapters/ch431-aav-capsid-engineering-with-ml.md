# Chapter 431 - AAV Capsid Engineering with ML

- [The design spaces](#the-design-spaces)
- [Production fitness: the task that works](#production-fitness-the-task-that-works)
- [Multi-trait selection](#multi-trait-selection)
- [Generative and diffusion approaches](#generative-and-diffusion-approaches)
- [ML-assisted directed evolution](#ml-assisted-directed-evolution)
- [Where it stops](#where-it-stops)

AAV capsid engineering is the most successful application of machine learning to delivery, and the reason is experimental rather than algorithmic: a pooled capsid library gives a quantitative fitness label for every variant in one experiment, at a cost that does not scale with library size. The design space is a short peptide insertion or a set of surface substitutions, the label is a sequencing read ratio, and the loop closes in weeks.

## The design spaces

**Peptide insertion.** A 7-mer variable peptide inserted into the AAV9 VP1 capsid between residues 588 and 589 — the surface loop that determines receptor interaction in AAV2-class serotypes — gives 20⁷ ≈ 1.28 billion theoretical variants. This is the dominant design space because insertion is modular, the loop tolerates sequence variation, and the resulting capsids retain the parental serotype's manufacturability as a baseline.

**Surface substitution and diversification.** Mutating residues across the capsid surface, or shuffling between serotypes, explores a larger functional space at a much higher risk of losing assembly competence. Comprehensive mutational scans of AAV2 VP1 established that the capsid fitness landscape is sparse: most single mutants are viable, most multi-mutants are not, and viability is concentrated in regions the natural serotypes already occupy.

**De novo capsid design.** Generating full capsid protein sequences rather than editing one. Reinforcement-guided generative protein language models have been used for this, with the explicit objective of producing *diverse* viable capsids rather than near-neighbours of a parent — diversity being the thing directed evolution does badly, because it funnels toward one optimum. This is the newest and least validated of the three.

## Production fitness: the task that works

Production fitness — can the variant fold, assemble, package its genome and survive purification — is measured by comparing variant frequency in the packaged virus pool against the plasmid library. It is prerequisite to everything else: a capsid that does not assemble has no tropism to measure, and in a naive random library most variants fail here, so most of a tropism screen's sequencing budget is spent on dead variants.

The Fit4Function programme (Eid et al., *Nature Communications* 2024) is the clearest demonstration of what this enables. Starting from the AAV9 7-mer insertion space, the authors built modelling and assessment libraries of 74,500 variants each (sharing 10,000), trained a production-fitness model, then used it to construct a library whose members are all production-competent.

The production model is deliberately small: a two-layer regression LSTM (140 and 20 hidden units) over the 7-mer, trained on 24,000 variants with 5,000 for validation and 30,600 for test. Performance plateaued early — Pearson *r* = 0.899 ± 0.015 with 5,000 training variants against 0.924 ± 0.001 at 24,000. That plateau is the informative number: a 7-residue sequence-to-fitness map is learnable from a few thousand labels, and collecting ten times more labels buys 0.025 of correlation. Library budget is better spent on additional *functions* than on additional production labels.

```python
import jax, jax.numpy as jnp, flax.linen as nn

AA = "ACDEFGHIKLMNPQRSTVWY"

def encode_peptide(pep: str) -> jnp.ndarray:
    return jax.nn.one_hot(jnp.array([AA.index(c) for c in pep]), 20)   # (7, 20)

class PeptideFitness(nn.Module):
    """Two-layer recurrent regressor over a 7-mer insertion, Fit4Function style."""
    h1: int = 140
    h2: int = 20

    @nn.compact
    def __call__(self, x):                       # x: (B, 7, 20)
        cell1, cell2 = nn.LSTMCell(self.h1), nn.LSTMCell(self.h2)
        c1 = cell1.initialize_carry(jax.random.PRNGKey(0), (x.shape[0], 20))
        outs = []
        for t in range(x.shape[1]):
            c1, y = cell1(c1, x[:, t])
            outs.append(y)
        h = jnp.stack(outs, axis=1)
        c2 = cell2.initialize_carry(jax.random.PRNGKey(1), (x.shape[0], self.h1))
        for t in range(h.shape[1]):
            c2, y = cell2(c2, h[:, t])
        return nn.Dense(1)(y).squeeze(-1)
```

The architecture is unremarkable, which is the point. On a 7-residue space with tens of thousands of labels, a gradient-boosted model over position-specific amino-acid features and a small recurrent network perform comparably; the engineering value is in the library design the model enables, not in the model.

## Multi-trait selection

Fit4Function's second stage trained five functional models — binding and transduction of HEPG2 cells, binding and transduction of THLE-2 cells, and mouse liver biodistribution — on 90,000 of the 240,000 production-fit variants, holding out 150,000 for validation. The models were then applied *in silico* to 10 million candidate variants, and 30,000 predicted to exceed the 50th percentile on all six traits (five functions plus production) were synthesized as a MultiFunction library.

The measured hit rate is the result worth remembering: **88.4%** of the 30,000 MultiFunction variants met all six criteria, against an estimated **2.6%** in uniform sequence space and **7.0%** within the production-fit space. A 34-fold enrichment over random and 13-fold over production-filtering alone, achieved by composing single-trait models that were each only moderately accurate.

This is the central methodological lesson of multi-objective biological design, and it generalizes beyond capsids. Individually imperfect predictors compose well under a *conjunctive* criterion because the errors are partly independent: a variant must fail several models simultaneously to be a false positive. The same composition is why multi-objective screening has outperformed multi-objective optimization in this field — the screen only needs the models to rank, and the conjunction supplies the precision.

```python
def multifunction_screen(candidates, models, pctl_thresholds, measured_percentiles):
    """Conjunctive in-silico screen: keep variants predicted above threshold on all traits."""
    keep = []
    for v in candidates:
        x = encode_peptide(v)[None]
        preds = {name: float(m.apply(p, x)) for name, (m, p) in models.items()}
        if all(preds[k] >= measured_percentiles[k](pctl_thresholds[k]) for k in models):
            keep.append((v, preds))
    return keep
```

Seven individually validated MultiFunction variants transduced HEPG2 and THLE-2 cells 10-1000-fold better than AAV9 with comparable production yield, and six of the seven showed reduced brain, spinal cord and kidney targeting — a *selectivity* gain, not only a potency gain, which matters because off-target organ transduction is a dose-limiting toxicity.

## Generative and diffusion approaches

Three generative strategies appear in the recent literature.

**Viability-guided diffusion.** A diffusion model over capsid sequence, with sampling steered by a viability predictor. The guidance is what makes it usable: unconditional generation in capsid space produces mostly non-assembling sequences, and the viability classifier acts as the conjunctive filter of the previous section applied continuously during sampling rather than once at the end.

**Protein-language-model fitness prediction.** Zero-shot scoring of capsid variants by a general pLM, used to prioritize library members without any capsid-specific labels. This works for guiding library design when no viability data exist for a new serotype or a new insertion site, which is its stated use case — the practical value is cold-start, not beating a supervised model where labels exist.

**RL-guided generative pLMs.** A generative protein language model fine-tuned with reinforcement learning against viability and diversity objectives, producing *de novo* capsids that are diverse rather than clustered near a parent. Diversity is the genuine contribution here: directed evolution and model-guided library design both concentrate on one basin, which is fragile if that basin turns out to have an immunogenicity or manufacturability problem discovered late.

## ML-assisted directed evolution

The alternative to one-shot library design is round-over-round model-guided evolution (Ch. 458): measure a library, fit a model, design the next library in the model's predicted-good region, repeat. Recent work applying this to a novel AAV engineering objective — extracellular-vesicle-associated AAV manufacturing and encapsulation efficiency, a trait with no prior engineering history — reports large multiplicative gains over the parent across rounds. The pattern matches the broader directed-evolution-with-a-model literature: gains are real, they are multiplicative over a small number of rounds, and they are largest on objectives where the starting point is far from optimal because nobody has optimized the trait before.

What this method does not do is find a capsid with a property outside the library's reachable space. It is local search with a learned surrogate, and the surrogate is fit on the library.

## Where it stops

Three limits bound this whole enterprise.

**Species transfer.** Models trained on mouse and human-cell data in the Fit4Function programme did transfer to macaque: variants predicted to meet all six criteria were enriched in cynomolgus macaque liver, and in pooled studies in two rhesus macaques, six of the seven validated liver-targeted capsids transduced liver more efficiently than AAV9. That is a genuine and important positive transfer result, and it is specific to liver. The negative case is well known: mouse-selected BBB-crossing capsids act through Ly6a, a receptor primates lack, and did not transfer (Ch. 432). Whether transfer holds is a question about the receptor, not about the model.

**The label is not the clinic.** Pooled library readouts measure vector genome recovery, or at best transgene mRNA, in a tissue. They do not measure durable expression, immune response on repeat exposure, or toxicity, and they are measured in animals naive to AAV. A capsid optimized on these labels is optimized for the assay.

**Production fitness saturates.** The trait that models predict best is the trait that was already least limiting once library design accounts for it. The remaining hard objectives — human tissue tropism, immune evasion, dose reduction *in vivo* — are the ones with the fewest labels per experiment and the largest species gap.
