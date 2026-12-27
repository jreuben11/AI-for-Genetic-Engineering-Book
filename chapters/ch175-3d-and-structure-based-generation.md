# Chapter 175 - 3D and Structure-Based Generation

- [The four paradigms](#the-four-paradigms)
- [Equivariant diffusion for pockets](#equivariant-diffusion-for-pockets)
  - [Decomposed priors](#decomposed-priors)
  - [Other diffusion variants](#other-diffusion-variants)
- [Flow matching](#flow-matching)
  - [FLOWR and FLOWR.root](#flowr-and-flowrroot)
- [Bayesian flow networks](#bayesian-flow-networks)
- [Evaluation](#evaluation)
- [Where this belongs in practice](#where-this-belongs-in-practice)

Pocket-conditioned generation produces atoms and coordinates inside a binding site, so the model proposes a molecule and its pose together. The appeal is that the generator reasons about complementarity directly rather than through a docking surrogate. The difficulty is that it must produce physically real geometry, which is a much harder output constraint than chemical validity, and which the first three generations of these models did not satisfy (Ch. 178).

## The four paradigms

The survey literature has converged on a taxonomy by *how the molecule is constructed*:

1. **Autoregressive atom-by-atom.** Place atoms sequentially, conditioned on the pocket and the partial molecule. 3DSBDD samples from an atom probability field parameterized by a GNN with an auxiliary stop network; Pocket2Mol improves the encoder and sampling by choosing a focal atom and then generating the next coordinate directly with an equivariant network, which gives the finest-grained coordinate control of any method and — measurably — the lowest strain energy among the first generation (Ch. 178).
2. **Diffusion over coordinates and types.** Denoise a point cloud of atoms jointly with their categorical types. TargetDiff and DiffSBDD are the reference implementations, both SE(3)-equivariant conditional DDPMs. Bonds are not generated: atoms come out as a point cloud and connectivity is inferred post hoc by distance-based bond perception (OpenBabel), which is a significant and under-discussed source of error — the molecule you evaluate is not quite the one the model produced.
3. **Flow matching.** Learn a continuous transport from a prior to the data distribution, with categorical features handled by discrete flow matching. Straighter probability paths than diffusion, hence fewer sampling steps, and bonds generated explicitly as a categorical variable. FLOWR, FlowMol3, MolFORM and prior-guided variants.
4. **Fragment- or motif-based construction.** Assemble from a vocabulary of chemically sensible units rather than atoms (Ch. 177). Every intermediate is a valid molecule, geometry is inherited from the fragments, and the action space is small.

A fifth category, scalable autoregressive 3D generation with set transformers over neighbourhoods (NEAT-POCKET, arXiv:2609.05097), targets throughput rather than a new formulation.

## Equivariant diffusion for pockets

The generative process diffuses atom positions $x \in \mathbb{R}^{N\times 3}$ and types $h \in \mathbb{R}^{N\times d}$ jointly, conditioned on pocket atoms $(x_P, h_P)$:

$$q(z_t \mid z_0) = \mathcal{N}\!\left(\alpha_t z_0,\ \sigma_t^2 I\right), \qquad p_\theta(z_{t-1} \mid z_t, \text{pocket}) = \mathcal{N}\!\left(\mu_\theta(z_t, t, \text{pocket}),\ \tilde\sigma_t^2 I\right)$$

with the denoiser an SE(3)-equivariant GNN (EGNN or a tensor-field network). Translation invariance is imposed by working in the zero-centre-of-mass subspace of the ligand (or of the complex), since a distribution over $\mathbb{R}^{3N}$ cannot be translation-invariant and normalizable at once.

```python
import jax, jax.numpy as jnp
from flax import linen as nn

class EGNNLayer(nn.Module):
    """E(n)-equivariant graph layer: invariant features h, equivariant coords x."""
    hidden: int = 256

    @nn.compact
    def __call__(self, h, x, edge_index, edge_attr=None):
        src, dst = edge_index
        diff = x[src] - x[dst]
        d2 = (diff ** 2).sum(-1, keepdims=True)
        inp = [h[src], h[dst], d2]
        if edge_attr is not None:
            inp.append(edge_attr)
        m = nn.silu(nn.Dense(self.hidden)(jnp.concatenate(inp, -1)))
        m = nn.silu(nn.Dense(self.hidden)(m))

        # Coordinate update: a scalar weight times the (equivariant) difference
        # vector, normalized so that gradients do not blow up at short range.
        w = nn.Dense(1, use_bias=False,
                     kernel_init=nn.initializers.normal(1e-3))(m)
        dx = jax.ops.segment_sum(w * diff / jnp.sqrt(d2 + 1.0),
                                 dst, num_segments=h.shape[0])
        x = x + dx

        agg = jax.ops.segment_sum(m, dst, num_segments=h.shape[0])
        h = h + nn.Dense(h.shape[-1])(
            nn.silu(nn.Dense(self.hidden)(jnp.concatenate([h, agg], -1))))
        return h, x

def zero_com(x, mask):
    """Project onto the zero-centre-of-mass subspace; required for a
    translation-invariant likelihood on the ligand coordinates."""
    m = mask[..., None]
    return x - (x * m).sum(-2, keepdims=True) / jnp.maximum(m.sum(-2, keepdims=True), 1)
```

Two design decisions dominate performance and are easy to get wrong. The coordinate-update weight must be initialized near zero, or the first training steps explode the geometry. And the ligand must be re-centred after every coordinate update, or the sampler drifts out of the pocket.

### Decomposed priors

DecompDiff (arXiv:2403.07902) observes that ligand atoms play different structural roles — arms occupying sub-pockets versus a scaffold connecting them — and that a single isotropic prior over the whole ligand ignores this. It places **decomposed priors**: separate Gaussian priors per sub-pocket arm plus a scaffold prior, derived from pocket geometry. Reported improvement in both affinity proxies and the geometric realism of the output; the mechanism is that the prior does the spatial allocation that the denoiser would otherwise have to learn. **DecompOpt** builds optimization on the same decomposition, modifying arms independently, which is a natural fit to medicinal-chemistry R-group thinking.

### Other diffusion variants

- **PILOT** adds multi-objective importance guidance during sampling.
- **DiffGui** incorporates explicit guidance from interaction and property terms.
- **PocketVE** (arXiv:2609.08101) uses a variance-exploding noise schedule for stability and property guidance.
- **MLIPDiff** (arXiv:2610.33315) guides denoising with a machine-learned interatomic potential (Ch. 193), which is the most direct available fix for implausible geometry — the guidance term is a real energy gradient rather than a heuristic.
- **Sheaf-based geometric transport** (arXiv:2612.11198) generalizes the equivariant message passing with a sheaf structure over the pocket graph.

## Flow matching

Flow matching learns a velocity field $v_\theta(z, t)$ transporting a prior $p_0$ to the data distribution $p_1$ along a prescribed probability path. With a linear (optimal-transport) interpolation $z_t = (1-t) z_0 + t z_1$, the regression target is simply $z_1 - z_0$:

$$\mathcal{L}_{\text{CFM}} = \mathbb{E}_{t,z_0,z_1}\left\| v_\theta(z_t, t) - (z_1 - z_0) \right\|^2.$$

Sampling integrates the ODE $\dot z = v_\theta(z,t)$ from $t=0$ to $1$, which with straight paths needs an order of magnitude fewer steps than a diffusion sampler.

Categorical features (atom type, bond order, charge, hybridization) use **discrete flow matching**: interpolate on the simplex, or use a continuous-time Markov chain whose rates the network predicts. Generating bonds explicitly rather than perceiving them from distances is the practical advantage over coordinate-only diffusion.

```python
def cfm_loss(params, model, x1, h1, pocket, key):
    """Conditional flow matching with a Gaussian prior and linear paths.
    x: coordinates (continuous), h: one-hot features (simplex interpolation)."""
    k1, k2, k3 = jax.random.split(key, 3)
    t = jax.random.uniform(k1, (x1.shape[0], 1, 1))
    x0 = zero_com(jax.random.normal(k2, x1.shape), mask=jnp.ones(x1.shape[:-1]))
    xt = (1 - t) * x0 + t * x1
    u_x = x1 - x0                                        # target velocity

    h0 = jax.random.dirichlet(k3, jnp.ones(h1.shape[-1]), h1.shape[:-1])
    ht = (1 - t) * h0 + t * h1
    u_h = h1 - h0

    v_x, v_h = model.apply({"params": params}, xt, ht, t, pocket)
    return jnp.mean((v_x - u_x) ** 2) + jnp.mean((v_h - u_h) ** 2)
```

**Perturbed flow matching** and **reflow** (Ch. 160) straighten the paths further, reducing the sampling step count toward one or two.

### FLOWR and FLOWR.root

FLOWR (Pfizer/AstraZeneca, arXiv:2504.10564) combines continuous and categorical flow matching with equivariant optimal transport for de novo, interaction-conditioned and fragment-based ligand generation in one framework.

**FLOWR.root** (arXiv:2510.02578) extends it into a joint generation-and-affinity foundation model, and is worth describing in detail because its construction and its honest negative result are both instructive.

*Architecture*: an SE(3)-equivariant flow-matching backbone with a full-atom pocket encoder (7 Å cutoff, equivariant self-attention) and a ligand decoder with equivariant self-attention plus cross-attention to the pocket. Three heads: a structure head (coordinates, atom types, bond orders, partial charges, hybridization), a **multi-affinity head with four separate predictors** for pIC₅₀, pK$_i$, pK$_d$ and pEC₅₀ — explicitly refusing to treat heterogeneous affinity labels as interchangeable, which is the correct response to the data-heterogeneity problem of Ch. 167 — and a pLDDT-style confidence head.

*Training*: three stages. (1) ~1.5 billion small-molecule conformations (ZINC3D, PubChem3D, Enamine REAL, OMol25) plus ~2.5 million mixed-fidelity protein–ligand complexes (PLINDER, BindingMOAD, BindingNet, SAIR, KIBA-3D, Kinodata-3D). (2) Refinement on curated high-fidelity co-crystal data (SPINDR, HiQBind). (3) Project-specific adaptation by LoRA. Losses include explicit bond-length (MSE) and bond-angle (Huber) supervision — geometry taught directly rather than hoped for.

*Generation modes*: de novo pocket-conditional; interaction- and pharmacophore-conditional; scaffold hopping and elaboration; fragment growing and local replacement. The last two use a **mixed isotropic–anisotropic prior**: instead of a zero-centre-of-mass Gaussian, the prior is placed at the replacement site with a covariance built from the reference atoms' spatial extent and the preferred growth direction. This is the clean way to localize generation, and it generalizes DecompDiff's insight.

*Steering*: inference-time importance sampling — propagate several particles, weight them by a reward at intermediate steps, resample — so objectives can be imposed without retraining.

*Reported results*: PoseBusters validity 0.97 ± 0.22 on CrossDocked2020 and 0.97 ± 0.10 on SPINDR (test-set reference 0.99 ± 0.04), mean strain energies of 67 and 50 kcal mol⁻¹ against FLOWR's 88 and PILOT's 110; unconditional GEOM-DRUGS validity 0.94 ± 0.02 with a median relaxation energy of 3.65 kcal mol⁻¹ and median relaxation RMSD 0.07 Å. On the FEP+/OpenFE industry benchmark the affinity head reports RMSE 0.93 ± 0.05 kcal mol⁻¹ and Pearson 0.86 ± 0.02, above FEP+ (0.76), OpenFE (0.66) and Boltz-2 (0.62).

*The result that matters most*: **in a zero-shot setting on four proprietary pharmaceutical projects, FLOWR.root and Boltz-2 both showed negligible or negative correlation.** LoRA fine-tuning on project data recovered strong performance (Project 1: $R^2 = 0.73 \pm 0.11$, Pearson $0.86 \pm 0.05$); on the PDE10A benchmark, LoRA-fine-tuned FLOWR.root reached RMSE 0.31 and Spearman 0.96 on a random split. Read against Ch. 167, this is the same conclusion from a different direction: these models are priors that project data calibrates, not zero-shot potency predictors, and a public-benchmark correlation above FEP+ does not transfer to an unseen project. The authors state this themselves and design for it.

Independent leakage-controlled evaluation puts a number on the gap. On PLABench's ChEMBL35 set, built by removing every test ligand within ECFP4 Tanimoto 0.85 of any training molecule, FLOWR.root's affinity head reaches Pearson $r = 0.392$ against the 0.86 it reports on the FEP+/OpenFE benchmark, and the same audit found 14 of 123 CASP16 Autotaxin ligands already present in its training data (Ch. 167). FLOWR.root is still the best method in that evaluation; the point is the size of the correction.

## Bayesian flow networks

BFNs operate on the *parameters* of the data distribution rather than on noisy samples: a sender transmits increasingly informative noisy observations, and a receiver network updates a Bayesian posterior over the data. For molecules this is attractive because discrete variables (atom types, bonds) live naturally in parameter space (a categorical's probability vector) rather than being awkwardly embedded in a continuous diffusion.

Applications to structure-based design: controllable 3D generation via BFNs with gradient integration (arXiv:2508.21468), SculptDrug's spatial condition-aware BFN (arXiv:2511.12489), and fused BFNs for dual-target design (arXiv:2608.01007). The formulation is cleaner than continuous diffusion for mixed discrete–continuous data; whether it is better in practice is not yet established, since the published comparisons share the evaluation problems described below.

## Evaluation

Reported "better Vina score than the reference ligand" is the field's characteristic claim and should be read as described in Ch. 173: a size artefact unless ligand efficiency is also reported. The evaluation that distinguishes methods is geometric and physical, and it is Ch. 178's subject.

The additional axes that recent work has opened:

- **Selectivity.** Generative models for SBDD are conditioned on one pocket and ignore off-targets by construction. A 2026 analysis of the selectivity of generative SBDD models (arXiv:2610.24124) measures this directly, and selectivity-aware generation — conditioning on a target and anti-targets jointly — is now a distinct problem (Ch. 180, Ch. 172).
- **Developability.** Pocket-conditioned diffusion with property-aware optimization for developable molecules (arXiv:2607.12349) adds ADMET-relevant objectives to the generation, which the pure-affinity formulation omits.
- **Alignment.** RL-based alignment of denoising generative models for SBDD (arXiv:2612.15018) and denoising policy optimization for pocket-aware diffusion (arXiv:2605.17693) adapt the preference-optimization machinery to this setting, where gradient guidance is known to distort geometry.

## Where this belongs in practice

A fair summary of the state as of late 2026: the geometry problem that PoseCheck exposed has been substantially addressed by the flow-matching generation with explicit geometric supervision — FLOWR.root's 0.97 PoseBusters validity and ~50 kcal mol⁻¹ strain energy against the first generation's 1240 kcal mol⁻¹ medians is a real two-orders-of-magnitude improvement, not a metric change. What has not been established is that pocket-conditioned de novo generation finds better molecules than screening a $10^{11}$-compound catalogue, because almost nobody has run the comparison prospectively (Ch. 181).

The uses that are defensible now:

- **Fragment growing and linker design in a known pocket** with a known anchor — the anisotropic-prior mode. Here the model is interpolating near its training distribution, the geometry is constrained by the anchor, and the output is directly actionable (Ch. 177).
- **Interaction-conditioned generation**: specify the hydrogen bonds and hydrophobic contacts to preserve, and generate molecules that make them. This encodes medicinal-chemistry knowledge as a constraint rather than relying on the model to rediscover it.
- **Scaffold hopping** under a pharmacophore constraint.
- **Hypothesis generation** for a pocket with no known ligands, where any chemically sensible starting point is worth having — with the output treated as a query against a tangible catalogue rather than as a synthesis target.

The requirement in all cases: physics-based refinement and validity filtering before anything reaches a chemist (Ch. 178), and synthesizability assessed by route search rather than by SA score (Ch. 179).
