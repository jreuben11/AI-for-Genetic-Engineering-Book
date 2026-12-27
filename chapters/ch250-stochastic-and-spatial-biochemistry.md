# Chapter 250 - Stochastic and Spatial Biochemistry

- [The chemical master equation](#the-chemical-master-equation)
- [Exact and approximate simulation](#exact-and-approximate-simulation)
- [Noise in gene expression](#noise-in-gene-expression)
- [Space](#space)
- [Crowding](#crowding)

The ODE models of Ch. 248 assume concentrations are continuous and the compartment is well mixed. Both assumptions fail at copy numbers of tens, which is the regime of transcription factors, plasmids, promoters and most signalling complexes, and at length scales where diffusion is slower than reaction. This chapter covers the formalisms that replace them and the computational cost of each.

## The chemical master equation

For a well-mixed system with molecule-count state $n \in \mathbb{N}^m$ and reactions with stoichiometric vectors $s_j$ and propensities $a_j(n)$, the probability $P(n,t)$ evolves by

$$\frac{\partial P(n,t)}{\partial t} = \sum_j \left[a_j(n - s_j)\,P(n - s_j, t) - a_j(n)\,P(n,t)\right].$$

This is a linear ODE on a state space of size $\prod_i (N_i + 1)$, exact for elementary mass-action kinetics in a well-mixed volume. Propensities follow from combinatorics, not concentrations:

$$a_j = c_j \prod_i \binom{n_i}{\alpha_{ij}},$$

so a dimerization $2A \to B$ has $a = c\, n_A(n_A-1)/2$, which is *not* the rate-law translation $k[A]^2$ — they differ by the $-1$, which matters at small $n_A$ and is a standard source of wrong noise statistics. The conversion between a deterministic rate constant and its stochastic counterpart is $c = k/(N_A V)^{\mathrm{order}-1}$ for order $> 1$, times the factorial correction for identical reactants.

Analytic solutions exist for a handful of cases: birth-death gives a Poisson stationary distribution, the two-state (telegraph) promoter model gives a beta-Poisson, and monomolecular networks are solvable in closed form. Everything else is simulated or truncated.

**Finite state projection** (Munsky and Khammash) truncates the state space to a finite set $J$, adds an absorbing sink, and integrates the resulting linear system. The absorbed probability is an exact, computable upper bound on the truncation error — the only method here that gives certified accuracy. It is practical for a few species with bounded counts and dies combinatorially beyond that.

**Moment closure** derives ODEs for $\langle n \rangle$, $\langle n n^\top \rangle$ and higher moments. For nonlinear propensities the hierarchy does not close: the mean equation depends on the covariance, the covariance on the third moment. Closure assumes a form (normal, lognormal, derivative matching) for the moment being discarded. It is cheap and it fails, sometimes dramatically, for bimodal distributions — exactly the systems where stochasticity is the point. Check closure against SSA before trusting it.

## Exact and approximate simulation

**The direct method** (Gillespie's SSA) draws a waiting time $\tau \sim \mathrm{Exp}(a_0)$ with $a_0 = \sum_j a_j$ and a reaction index with probability $a_j/a_0$. It is exact in the sense that trajectories are drawn from the CME's path measure. Cost is one step per reaction *event*, so it scales with the number of firings, not with simulated time — a system with a fast equilibrated pair can consume the entire budget on reactions that cancel.

**The next reaction method** (Gibson and Bruck) keeps an indexed priority queue of absolute firing times and a dependency graph, so each step updates only propensities that changed. It reduces per-step cost from $O(n_{\mathrm{rxn}})$ to $O(\log n_{\mathrm{rxn}})$ for sparse networks and reuses random numbers; it is the right default for large sparse networks.

**Tau-leaping** fires each reaction a Poisson-distributed number of times over an interval $\tau$ chosen so propensities change little. It trades exactness for speed and can drive counts negative; the binomial and post-leap-check variants prevent that. Use the leap condition on relative propensity change, and fall back to exact steps when the leap size drops below a few firings.

**Chemical Langevin and hybrid methods.** When all species are abundant, the CLE $dn = \sum_j s_j a_j dt + \sum_j s_j \sqrt{a_j}\, dW_j$ is a valid diffusion approximation. Real systems are mixed: an mRNA at 5 copies and a metabolite at $10^6$. Hybrid partitioning simulates the discrete subset exactly and the abundant subset by ODE or SDE, with the coupling handled by recomputing discrete propensities from the continuous state. The partition must be dynamic, because abundance changes during the trajectory.

The following vectorizes tau-leaping across thousands of independent trajectories on a GPU, which is how ensemble statistics are actually obtained; `lax.scan` over fixed steps keeps it compilable.

```python
import jax
import jax.numpy as jnp
from functools import partial

# Two-state promoter with bursty translation:
#   G_off -> G_on (k_on), G_on -> G_off (k_off),
#   G_on -> G_on + M (k_tx), M -> 0 (d_m), M -> M + P (k_tl), P -> 0 (d_p)
# state = [G_off, G_on, M, P]
NU = jnp.array([[-1, 1, 0, 0], [1, -1, 0, 0], [0, 0, 1, 0],
                [0, 0, -1, 0], [0, 0, 0, 1], [0, 0, 0, -1]], dtype=jnp.int32)
K = jnp.array([0.05, 0.5, 20.0, 0.2, 5.0, 0.05])

def propensities(n):
    g_off, g_on, m, p = n
    return jnp.stack([K[0] * g_off, K[1] * g_on, K[2] * g_on,
                      K[3] * m, K[4] * m, K[5] * p])

@partial(jax.jit, static_argnums=(2,))
def tau_leap(key, n0, n_steps, tau=0.01):
    def step(carry, _):
        n, key = carry
        key, sub = jax.random.split(key)
        a = propensities(n)
        fires = jax.random.poisson(sub, a * tau, shape=a.shape)
        n_new = n + (fires[:, None] * NU).sum(axis=0)
        n_new = jnp.maximum(n_new, 0)                 # post-leap clamp
        return (n_new, key), n_new
    (_, _), traj = jax.lax.scan(step, (n0, key), None, length=n_steps)
    return traj

n0 = jnp.array([1, 0, 0, 0], dtype=jnp.int32)
keys = jax.random.split(jax.random.PRNGKey(0), 4096)
trajs = jax.vmap(tau_leap, in_axes=(0, None, None))(keys, n0, 20000)

P = trajs[:, -1, 3].astype(jnp.float32)
print("protein mean", P.mean(), "Fano", P.var() / P.mean())
```

The clamp at zero biases the result; it is acceptable only when leaps rarely hit it. Monitor the clamp frequency and reduce $\tau$ if it is non-negligible. For publication-grade statistics on a stiff network, use an exact method with a Rust inner loop:

```rust
// Next-reaction-method core. Dependency graph `dep[j]` lists reactions whose
// propensity changes when j fires. Returns the state trajectory at sample times.
pub fn nrm(
    nu: &[Vec<i64>], dep: &[Vec<usize>],
    prop: impl Fn(&[i64], usize) -> f64,
    mut state: Vec<i64>, t_end: f64, rng: &mut impl rand::Rng,
) -> Vec<(f64, Vec<i64>)> {
    use std::collections::BinaryHeap;
    use std::cmp::Reverse;
    use ordered_float::OrderedFloat;

    let m = nu.len();
    let mut a: Vec<f64> = (0..m).map(|j| prop(&state, j)).collect();
    let mut heap: BinaryHeap<Reverse<(OrderedFloat<f64>, usize)>> = (0..m)
        .map(|j| {
            let t = if a[j] > 0.0 { -rng.r#gen::<f64>().ln() / a[j] } else { f64::INFINITY };
            Reverse((OrderedFloat(t), j))
        })
        .collect();
    let mut t = 0.0;
    let mut out = vec![(t, state.clone())];

    while let Some(Reverse((OrderedFloat(t_next), j))) = heap.pop() {
        if t_next > t_end { break; }
        t = t_next;
        for (i, d) in nu[j].iter().enumerate() { state[i] += d; }
        out.push((t, state.clone()));
        // Rescale pending times for affected reactions (Gibson-Bruck reuse).
        for &k in &dep[j] {
            let a_old = a[k];
            a[k] = prop(&state, k);
            let t_k = if a[k] > 0.0 {
                if k == j { t - rng.r#gen::<f64>().ln() / a[k] }
                else if a_old > 0.0 { t + (a_old / a[k]) * (t_next - t) }
                else { t - rng.r#gen::<f64>().ln() / a[k] }
            } else { f64::INFINITY };
            heap.push(Reverse((OrderedFloat(t_k), k)));
        }
    }
    out
}
```

The time-rescaling branch is the whole point of the method and the usual place a reimplementation goes wrong: a reaction whose propensity changed keeps its *remaining* time, scaled by the propensity ratio, rather than drawing a fresh exponential.

## Noise in gene expression

Two decompositions organize the measurements.

**Intrinsic versus extrinsic.** Two distinguishable reporters under identical promoters in the same cell share extrinsic fluctuations (ribosome and polymerase pools, cell size, cell-cycle phase) and differ by intrinsic ones. With reporters $c_1, c_2$,

$$\eta^2_{\mathrm{int}} = \frac{\langle (c_1 - c_2)^2 \rangle}{2 \langle c_1 \rangle \langle c_2 \rangle}, \qquad \eta^2_{\mathrm{ext}} = \frac{\langle c_1 c_2 \rangle - \langle c_1\rangle\langle c_2\rangle}{\langle c_1 \rangle \langle c_2 \rangle}.$$

Elowitz et al. (*Science* 2002) established the design and the result that both terms are substantial in *E. coli*, with the balance shifting toward extrinsic at high expression. Any claim that a circuit reduces noise must say which component it reduces; most negative-feedback designs reduce intrinsic noise and leave extrinsic noise untouched, because feedback cannot correct a fluctuation in the machinery that implements it.

**Bursting.** Transcription from a two-state promoter arrives in bursts of mean size $b = k_{\mathrm{tx}}/k_{\mathrm{off}}$ at frequency $k_{\mathrm{on}}$. For protein, the stationary distribution is approximately gamma with shape $k_{\mathrm{on}}/d_p$ and scale $b\, k_{\mathrm{tl}}/d_m$, giving

$$\mathrm{Fano} = \frac{\sigma^2}{\mu} \approx 1 + \frac{k_{\mathrm{tl}}}{d_m}\left(\text{burst contribution}\right),$$

so a Fano factor above one is the signature of bursting and a Fano factor of one is Poissonian (constitutive) expression. Single-molecule measurements across the *E. coli* proteome (Taniguchi et al., *Science* 2010) found protein noise following an inverse relation with abundance down to a floor set by extrinsic variation, and weak single-cell mRNA–protein correlation at a given time, because mRNA lifetimes are minutes and protein lifetimes are a cell cycle.

For circuit design this fixes the achievable precision: an output at 100 copies with Poissonian statistics has a 10% coefficient of variation before any regulatory noise is added, and bursty expression at the same mean has considerably more. Designs requiring tight analogue output use high-copy, low-burst expression or explicit feedback (Ch. 266), and designs exploiting noise — bet-hedging, stochastic differentiation — do the opposite.

## Space

Three levels of spatial model, in increasing cost.

**Reaction–diffusion PDEs** over concentration fields,

$$\partial_t c_i = D_i \nabla^2 c_i + f_i(c),$$

solved by finite difference, finite element or spectral methods. Valid where copy numbers are large in every voxel. Turing instability analysis (Ch. 288) lives here.

**The reaction–diffusion master equation** discretizes space into voxels of side $h$ and treats diffusion as first-order hopping between neighbours at rate $D/h^2$, with reactions firing inside voxels. It is a CME on an extended state space and is simulated by the same SSA machinery, with the next-subvolume method as the standard accelerator. Implementations: MesoRD, URDME, and Lattice Microbes, which runs the RDME on GPUs and underlies the whole-cell models of Ch. 280.

The RDME has a well-characterized pathology. As $h \to 0$, the probability that two molecules occupy the same voxel vanishes faster than the bimolecular propensity $\propto 1/h^3$ compensates, and in three dimensions bimolecular reactions are lost entirely in the limit (Isaacson). The model is therefore only sensible for $h$ above a lower bound set by the reaction radius — roughly, $h$ must exceed the Smoluchowski reaction radius by a factor of several, and must stay below the reaction–diffusion length scale $\sqrt{D/k}$. When no such $h$ exists, the system is reaction-limited at molecular scale and needs a particle method. Convergent RDME variants add the missing short-range kinetics explicitly.

**Particle-based methods** track individual molecules. Brownian-dynamics implementations (Smoldyn, ReaDDy) propagate positions by $\Delta x \sim \mathcal{N}(0, 2D\Delta t)$ and react pairs within a binding radius calibrated to reproduce the macroscopic rate constant; MCell uses ray-marching on triangulated surfaces, which is why it dominates synaptic and membrane-geometry modelling. Green's-function reaction dynamics (eGFRD) is exact for the Smoluchowski model and takes exact jumps between protective domains, which makes it fast at low density and slow at high density — the opposite scaling to Brownian dynamics.

Choose by the question: PDE for patterning at tissue scale, RDME for whole-cell with thousands of species, particle methods when geometry at the tens-of-nanometres scale or single-molecule trajectories are the object.

## Crowding

The cytoplasm is 20–40% macromolecule by volume. Three consequences, all measurable and all absent from dilute-solution models.

**Excluded volume shifts equilibria toward compact states.** Association reactions that reduce total excluded volume gain free energy; scaled-particle theory predicts enhancement factors of one to two orders of magnitude for protein–protein association at physiological crowding, and measurements broadly confirm the direction if not always the magnitude.

**Diffusion is slowed and becomes anomalous.** Mean-squared displacement follows $\langle r^2 \rangle \propto t^\alpha$ with $\alpha < 1$ over intermediate times in crowded media; GFP in *E. coli* cytoplasm diffuses roughly an order of magnitude slower than in dilute buffer, with the reduction increasing sharply with particle size. A model using buffer diffusion coefficients in a cellular geometry will underestimate every diffusion-limited timescale.

**Rate constants change in opposite directions depending on the rate-limiting step.** Diffusion-limited reactions slow down (transport is impeded); reaction-limited association speeds up (excluded volume raises the effective concentration). The net effect on a given reaction is not predictable from crowding fraction alone and must be measured or simulated.

Practically: use *in vivo*-measured diffusion coefficients where they exist, treat crowding-corrected rate constants as another uncertain parameter in the ensemble of Ch. 248, and reserve explicit crowder particles for questions where the spatial organization of crowding — nucleoid exclusion, ribosome distribution, phase-separated condensates — is itself the subject.
