# Chapter 176 - Flexible-Size and Trans-Dimensional Generation

- [Why fixed size is a problem](#why-fixed-size-is-a-problem)
- [Generative molecular morphing via unbalanced optimal transport](#generative-molecular-morphing-via-unbalanced-optimal-transport)
- [Jump diffusion and trans-dimensional flows](#jump-diffusion-and-trans-dimensional-flows)
- [Steering trans-dimensional flows with RL](#steering-trans-dimensional-flows-with-rl)
- [Where flexible size matters](#where-flexible-size-matters)

Diffusion and flow models over atom coordinates operate on a fixed-dimensional state space, so the number of atoms must be decided before generation begins. Standard practice samples it from a pocket-size-conditioned empirical distribution and then holds it fixed. This is a modelling artefact with real consequences: the optimal ligand size for a pocket is not known in advance, and fixing it forecloses the part of the design space where size is the decision.

## Why fixed size is a problem

Three consequences, in increasing severity:

- **Mis-specified size wastes the sample.** Sampling 32 atoms for a pocket that accommodates 24 produces a molecule that either clashes or extends into solvent; sampling 18 for a pocket that accommodates 30 leaves affinity on the table.
- **The size distribution is inherited from training.** CrossDocked2020's ligands have a particular size profile; a model that samples $N$ from it cannot propose a fragment-sized ligand for a fragment campaign or a larger ligand for an extended site, regardless of what the pocket wants.
- **Size cannot be optimized.** If the objective is ligand efficiency, or a potency–property trade-off in which size is the trade variable, a fixed-$N$ model cannot move along that axis. Every objective where the answer is "a smaller molecule that makes the same contacts" is outside the model's reach.

The simple workaround — generate at several $N$ and pick — is $O(|N|)$ samplers and does not let an objective *drive* the size choice.

## Generative molecular morphing via unbalanced optimal transport

Optimal transport moves one probability distribution onto another at minimum cost, and requires equal total mass. **Unbalanced** optimal transport (UOT) relaxes the mass constraint by penalizing mass creation and destruction with a divergence term instead of enforcing equality:

$$\mathrm{UOT}(\mu,\nu) = \min_{\pi \ge 0} \int c(x,y)\,d\pi(x,y) + \lambda_1 D(\pi_1 \| \mu) + \lambda_2 D(\pi_2 \| \nu),$$

with $\pi_1,\pi_2$ the marginals of the transport plan and $D$ typically a KL divergence. Atoms are treated as mass: the plan may leave some source atoms unmatched (deletion) and create unmatched target atoms (insertion), at a cost set by $\lambda$.

Applied to molecules, this gives **morphing**: a continuous interpolation between two molecules of different sizes, in which the atoms that correspond are transported and the rest are created or destroyed. The transport plan is itself informative — it is an atom-level correspondence between two molecules, which is the same object a matched-molecular-pair analysis (Ch. 157) constructs combinatorially.

The design use is interpolation under a geometric constraint: morph a known ligand toward a target shape or pharmacophore, with the mass penalty controlling how much of the original is retained.

```python
import numpy as np

def sinkhorn_unbalanced(C, a, b, eps=0.05, tau=1.0, n_iter=500):
    """Unbalanced Sinkhorn with KL marginal penalties.
    C: cost matrix between source and target atoms (e.g. squared distance plus a
       large penalty for incompatible atom types).
    a, b: source and target atom masses (usually ones).
    tau = lambda / (lambda + eps): tau -> 1 recovers balanced OT."""
    K = np.exp(-C / eps)
    u = np.ones_like(a)
    v = np.ones_like(b)
    for _ in range(n_iter):
        u = (a / np.maximum(K @ v, 1e-30)) ** tau
        v = (b / np.maximum(K.T @ u, 1e-30)) ** tau
    return u[:, None] * K * v[None, :]          # transport plan

def atom_cost_matrix(xyz_a, z_a, xyz_b, z_b, type_penalty=10.0):
    d2 = ((xyz_a[:, None, :] - xyz_b[None, :, :]) ** 2).sum(-1)
    mismatch = (z_a[:, None] != z_b[None, :]).astype(float) * type_penalty
    return d2 + mismatch
```

## Jump diffusion and trans-dimensional flows

A trans-dimensional generative process lets the dimension of the state change during generation. Two formulations are in use.

**Jump diffusion** augments a continuous diffusion on $\mathbb{R}^{3N}$ with a jump process that inserts or deletes atoms, so the generative SDE is

$$dz = f(z,t)\,dt + g(t)\,dW_t + \text{jumps},$$

where the jump intensity $\lambda_\theta(z,t)$ and the insertion/deletion proposal are learned. The reverse process must account for both the continuous score and the jump rates; the training objective combines a denoising score-matching term with a term for the jump intensities, which is the trans-dimensional analogue of reversible-jump MCMC's acceptance ratio.

**Trans-dimensional flows** do the same for flow matching: the velocity field is defined on a disjoint union $\bigsqcup_N \mathbb{R}^{3N}$, with learned transition rates between the $N$-blocks. Sampling integrates the ODE within a block and jumps between blocks at the learned rates.

**Prior-guided flow matching with learnable atom number** (arXiv:2509.01486) takes a lighter approach that captures most of the benefit: make $N$ an explicit learned variable conditioned on pocket features, rather than drawing it from a marginal empirical distribution, and shape the prior accordingly. Cheaper than full trans-dimensional machinery, and sufficient when the objective is simply "get the size right for this pocket" rather than "optimize over size".

```python
import jax.numpy as jnp

def jump_rates(h_lig, h_pocket, params, model):
    """Learned insertion and deletion intensities per state.
    Returns (lambda_insert, lambda_delete) >= 0."""
    feat = jnp.concatenate([h_lig.mean(axis=-2), h_pocket.mean(axis=-2)], axis=-1)
    raw = model.apply({"params": params}, feat)
    return jnp.exp(raw[..., 0]), jnp.exp(raw[..., 1])

def sample_with_jumps(key, state, model, params, n_steps=100, dt=0.01):
    """Euler-Maruyama with Poisson-thinned insertion/deletion events."""
    for step in range(n_steps):
        key, k_flow, k_jump, k_which = jax.random.split(key, 4)
        v = model.velocity(params, state, t=step * dt)
        state = state.integrate(v, dt)

        lam_i, lam_d = jump_rates(state.h_lig, state.h_pocket, params, model)
        p_event = 1.0 - jnp.exp(-(lam_i + lam_d) * dt)
        if jax.random.uniform(k_jump) < p_event:
            if jax.random.uniform(k_which) < lam_i / (lam_i + lam_d):
                state = state.insert_atom(key)      # sample position and type
            else:
                state = state.delete_atom(key)      # sample which atom
    return state
```

The practical difficulty is that insertion must place an atom somewhere sensible — a uniformly sampled position inside the pocket is almost always a clash — so the insertion proposal is itself a conditional generative model, and the quality of the whole method rests on it.

## Steering trans-dimensional flows with RL

A flexible-size generator can adapt size to the objective, which is exactly the capability that makes out-of-distribution design possible — and that makes steering necessary, since the model's prior over size comes from its training set.

RL on trans-dimensional flows (arXiv:2612.07744) addresses the specific difficulty: policy-gradient methods assume a fixed action space, while here the trajectory's dimension changes, so the likelihood ratio between the policy and the reference spans spaces of different dimension. The formulation treats the jump events as additional actions with their own log-probabilities, so the trajectory likelihood factorizes over continuous steps and jumps together, and standard policy-gradient or trajectory-balance objectives apply.

What this buys: a reward that depends on size — ligand efficiency, a molecular-weight ceiling, a fragment-regime constraint — can actually drive generation rather than being imposed by filtering. The risk is the usual one amplified: a reward that rewards size (any raw docking score, Ch. 173) will drive the model to grow without bound, and a size-dependent reward in a size-flexible model is the purest form of reward hacking available. Ligand efficiency, or a hard atom-count constraint, is mandatory in this setting rather than merely advisable.

## Where flexible size matters

- **Fragment campaigns.** Generating in the 12–18 heavy-atom regime requires a model whose size prior is not drug-sized, and growing a fragment requires adding atoms (Ch. 171, Ch. 177).
- **Ligand-efficiency optimization.** The objective is explicitly a function of size.
- **Scaffold hopping with size change**, where the replacement core has a different atom count.
- **Pockets outside the training distribution** — very small, very large, or shaped unlike the training set's — where the inherited size distribution is simply wrong.
- **Degraders and other bRo5 modalities** (Ch. 200), whose size is far outside the ligand distribution any CrossDocked-trained model has seen.

For ordinary de novo generation against a drug-sized pocket, a pocket-conditioned size prior (the `learnable atom number` approach) captures most of the available benefit at a fraction of the complexity, and full trans-dimensional machinery is justified when size is itself the design variable.
