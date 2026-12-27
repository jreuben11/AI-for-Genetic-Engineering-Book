# Chapter 438 - Perturbation Response Prediction

- [Problem formulations](#problem-formulations)
- [Model families](#model-families)
- [A residual conditional model, concretely](#a-residual-conditional-model-concretely)
- [Perturbation representation](#perturbation-representation)
- [Structural limits](#structural-limits)

Given a cell state and a perturbation, predict the perturbed state. This is the central supervised task of the virtual cell programme, and the one with the most architectural variety and the least settled evidence. This chapter covers the model families and what each is structurally able to express; Ch. 439 covers what they measurably achieve.

## Problem formulations

The task admits several formulations, and papers often compare models fitted to different ones.

**Pseudobulk delta regression.** Predict the mean expression change Δ ∈ ℝ^G induced by perturbation *p* in context *c*. Discards single-cell heterogeneity, which is often the point: the quantity a design loop uses is usually the mean effect.

**Distribution matching.** Predict the full distribution of single-cell states under perturbation, scored by an optimal-transport or energy distance against the observed population. Retains heterogeneity, requires a generative model, and is the formulation for which the Virtual Cell Challenge is scored.

**Paired-cell transition.** Given a specific control cell, predict its counterfactual perturbed state. Not identifiable from data — the same cell is never observed both ways — so this is always implicitly a distributional problem solved with a matching heuristic.

**Set-to-set transition.** Given a set of control cells and a perturbation, predict a set of perturbed cells. This is STATE's formulation, and it is the one that best matches the experiment: a Perturb-seq well contains a population before and after, with no cell-level correspondence.

## Model families

**Graph-based with gene-relationship priors.** GEARS (Roohani, Huang and Leskovec, *Nature Biotechnology* 2024) represents each perturbation by its position in a gene-gene knowledge graph (co-expression and Gene Ontology relations) and propagates a learned perturbation embedding over that graph to predict post-perturbation expression. The prior graph is what allows prediction for a perturbation with no training examples: an unseen gene inherits structure from its graph neighbours. GEARS defined the unseen-perturbation task and its combinatorial variants (predicting a double knockout given singles, and given neither single). It is also the model whose evaluation prompted the delta-gap analysis (Ch. 439), so its reported performance should be read in that light.

**Set-based transition models.** STATE comprises a state-transition model operating on sets of cells and a cell-state embedding model, trained across many contexts. Operating on sets rather than individual cells matches the experimental structure and lets the model represent the fact that a perturbation changes a population's composition, not only each cell's mean. In VCBench's unseen-cell tests, STATE was one of the models that benefited from being given external cell embeddings under both random and embedding-based splits, indicating its architecture can use cell-state information for extrapolation.

**Latent-variable and conditional generative models.** CPA (Compositional Perturbation Autoencoder) decomposes the latent code into a basal cell-state component and additive perturbation and covariate components, which makes composition of perturbations and of dose explicit and makes the model interpretable; SAMS-VAE adds sparse mechanism shift structure, representing a perturbation as a sparse intervention on latent factors, which encodes a genuine causal hypothesis about what a perturbation does. PerturbNet learns a mapping from perturbation representation to a cellular latent distribution. BioLORD and scLAMBDA use disentangled or language-model-derived perturbation representations and were among the stronger performers in VCBench's unseen-cell and unseen-chemical scenarios.

**Optimal transport.** Treating the control and perturbed populations as two distributions and learning the transport map between them (CellOT and neural-OT successors) is the formulation that most directly matches the unpaired nature of the data. It handles heterogeneous responses well and extrapolates to unseen perturbations only through whatever perturbation conditioning is added on top.

**Diffusion and flow matching.** scDiVa, scDFM, PerturbDiff and synergy-aware residual flow-matching formulations learn a conditional generative model of the perturbed state, often as a *residual* on the control state so the model spends capacity on the effect rather than the baseline. The residual parameterization is the important idea and it addresses the delta gap directly: a model that generates Δ cannot inflate its score by reproducing the baseline. Velocity-field formulations that learn a flow over cell states have been analysed for what they can and cannot represent, with the finding that they capture the direction of a perturbation's effect better than its destination.

**Autoregressive.** MaxToki and similar models treat the gene-value sequence autoregressively, generating the perturbed profile token by token, importing the language-model recipe wholesale.

**Cellular world models.** AlphaCell, Lingshu-Cell and related systems frame the task explicitly as a world model — a learned simulator of cell dynamics under action — which is the right framing for a design loop, since a world model is what an optimizer plans against. The framing is more advanced than the measured performance.

**Adapters over foundation models.** PertAdapt and similar approaches add a lightweight perturbation-conditioned adapter to a frozen single-cell foundation model, testing whether the pretrained representation carries transferable structure that a small supervised head can exploit. This isolates the contribution of pretraining, which makes it a useful experimental design independent of its performance.

**Retrieval.** Zo-1 and target-aligned retrieval methods dispense with pretraining and predict an unseen perturbation's effect by retrieving measured responses to related perturbations and combining them. Retrieval sets a strong bar precisely because gene perturbation effects cluster by pathway: the nearest measured perturbation is often an excellent predictor, and a model must beat it to justify itself.

## A residual conditional model, concretely

The design that the benchmarking literature supports — residual parameterization, delta-space loss, set-level prediction — is implementable compactly:

```python
import jax, jax.numpy as jnp, flax.linen as nn

class ResidualPerturbModel(nn.Module):
    """Predict the effect, not the state. Conditioning: perturbation + context.

    Operates on a set of control cells and returns the predicted perturbed set,
    which matches the structure of a Perturb-seq well.
    """
    n_genes: int
    d: int = 512

    @nn.compact
    def __call__(self, ctrl_cells, pert_emb, ctx_emb):
        # ctrl_cells: (B, N, G) log-normalised control population
        # pert_emb:   (B, Dp) perturbation representation (graph, pLM, or learned)
        # ctx_emb:    (B, Dc) cell-context representation
        pooled = ctrl_cells.mean(axis=1)                       # (B, G) population mean
        h = nn.relu(nn.Dense(self.d)(pooled))
        cond = nn.relu(nn.Dense(self.d)(jnp.concatenate([pert_emb, ctx_emb], -1)))
        # FiLM conditioning: the perturbation modulates the state representation.
        gamma, beta = jnp.split(nn.Dense(2 * self.d)(cond), 2, axis=-1)
        h = nn.LayerNorm()(h) * (1 + gamma) + beta
        h = nn.relu(nn.Dense(self.d)(h))
        delta_mean = nn.Dense(self.n_genes)(h)                 # (B, G) predicted effect
        # Per-cell residual: heterogeneity of response around the mean effect.
        per_cell = nn.Dense(self.n_genes)(
            nn.relu(nn.Dense(self.d)(jnp.concatenate(
                [ctrl_cells, jnp.broadcast_to(cond[:, None], ctrl_cells.shape[:2] + (self.d,))],
                axis=-1))))
        return delta_mean, ctrl_cells + delta_mean[:, None] + per_cell

def delta_aligned_loss(delta_pred, delta_obs, state_pred, state_obs, lam=3.0):
    """State reconstruction plus an explicit delta term.

    The delta term is what prevents the model from scoring well by
    reproducing the control baseline; lam ~3 is the reported working range.
    """
    l_state = jnp.mean((state_pred - state_obs) ** 2)
    dp = delta_pred - delta_pred.mean(axis=-1, keepdims=True)
    do = delta_obs - delta_obs.mean(axis=-1, keepdims=True)
    cos = jnp.sum(dp * do, -1) / (jnp.linalg.norm(dp, axis=-1) * jnp.linalg.norm(do, axis=-1) + 1e-9)
    l_delta = jnp.mean(1.0 - cos) + jnp.mean((delta_pred - delta_obs) ** 2)
    return l_state + lam * l_delta
```

Delta-aligned training of this kind raises delta Pearson on the Replogle K562 benchmark from 0.076 to 0.179 for a GEARS-class model (λ = 3.0), surpassing the mean-training-delta baseline on direction accuracy (0.680 vs. 0.567) and gene recovery (1.52 vs. 1.19), and the resulting representations transfer zero-shot across cell lines substantially better — reaching delta Pearson 0.328 on 741 shared genes transferring from Replogle K562 to unseen Norman A549, against 4.7× a trivial baseline and 2.1× standard GEARS. The objective, not the architecture, is doing the work.

## Perturbation representation

How a perturbation is encoded determines whether unseen perturbations are predictable at all, and analysis of the delta gap localizes about 2.8× of the remaining gap to perturbation representation geometry rather than to decoder capacity. Four encodings are in use:

- **One-hot.** No generalization to unseen perturbations by construction.
- **Knowledge-graph position** (GEARS). Generalizes through graph neighbours; inherits the graph's biases and its incompleteness.
- **Protein-language-model embedding of the perturbed gene's product.** Generalizes to any gene with a sequence, which is all of them, and encodes functional similarity learned from sequence rather than from curation.
- **Measured-response retrieval.** Represent a perturbation by the responses to its nearest measured neighbours. Strongest where a relevant neighbour was measured; no help where it was not.

For chemical perturbations the representation is a molecular one (Track C), and dose and time must be encoded explicitly — CPA's additive-latent design handles dose naturally, which is one reason it performs comparatively well on chemical benchmarks.

## Structural limits

Two limits are not addressed by any model family here. Pretraining and supervised fitting both learn from observational covariance plus whatever interventions are in the training set; a perturbation outside the measured intervention set is predicted by similarity, not by mechanism, so the models extrapolate along the manifold of measured perturbations and not off it (Ch. 478). And a low-rank decoder bottleneck bounds the reliability of foundation-model perturbation predictions: when the decoder's effective rank is below the dimensionality of the response space, per-prediction reliability is limited regardless of aggregate accuracy, which matters directly when predictions are used to prioritize experiments rather than to report a benchmark number.
