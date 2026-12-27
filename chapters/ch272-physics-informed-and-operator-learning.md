# Chapter 272 - Physics-Informed and Operator Learning

- [Physics-informed neural networks](#physics-informed-neural-networks)
  - [Where PINNs break](#where-pinns-break)
  - [What PINNs are for in this track](#what-pinns-are-for-in-this-track)
- [Operator learning](#operator-learning)
  - [Where operator surrogates pay](#where-operator-surrogates-pay)
  - [Limits to state](#limits-to-state)

Two approaches that look adjacent to the universal differential equations of Ch. 271 and solve different problems. A physics-informed neural network learns the *solution* and penalizes violation of the equations. An operator network learns the *solution map* from inputs to solutions, so that a family of problems can be solved by a forward pass.

## Physics-informed neural networks

A network $u_\phi(t, z)$ approximates the solution field directly. The loss combines data with the equation residual evaluated at collocation points:

$$\mathcal{L} = \underbrace{\frac{1}{N_d}\sum_i \lVert u_\phi(t_i, z_i) - u_i \rVert^2}_{\text{data}} + \lambda_r \underbrace{\frac{1}{N_r}\sum_j \lVert \mathcal{N}[u_\phi](t_j, z_j) \rVert^2}_{\text{residual}} + \lambda_b \underbrace{(\text{IC/BC terms})}_{}$$

with $\mathcal{N}$ the differential operator, evaluated by automatic differentiation of the network. No numerical solver appears, which is the method's defining feature: it converts solving into optimizing.

The distinction from a UDE is structural rather than stylistic. A PINN enforces the governing equations as a **soft** constraint on a learned solution — the trained network satisfies them to whatever residual the optimizer reached. A UDE embeds the learned component inside the governing equations and obtains the dynamics by numerical integration, so the equations hold as a **hard** constraint by construction. A PINN whose residual loss has not converged is a function that approximately satisfies something; a UDE always satisfies its retained equations exactly.

### Where PINNs break

**Spectral bias.** Networks fit low frequencies first and high frequencies slowly or never. For an oscillatory biochemical system or a sharp reaction front, the solution's high-frequency content is the signal, and a PINN converges to a smoothed version that has low residual almost everywhere and is wrong where it matters. Fourier feature embeddings of the input coordinates mitigate this and introduce a bandwidth hyperparameter that must bracket the solution's content.

**Gradient pathology.** The data, residual and boundary terms produce gradients of wildly different magnitude, and the term with the largest gradient dominates training. The standard analysis (Wang, Teng and Perdikaris, *SIAM Journal on Scientific Computing* 2021) diagnoses this from the statistics of the back-propagated gradients per term and prescribes adaptive loss weighting — rescaling $\lambda_r$ and $\lambda_b$ each epoch so that the gradient magnitudes match. Without it, reported PINN failures are frequently optimization failures misattributed to the method.

**Causality violation.** A PINN fits the whole space-time domain simultaneously, with no notion that later times depend on earlier ones. It can reduce the residual by settling on a solution branch inconsistent with the initial condition, and for systems with multiple attractors it does. Causal training weights the residual at time $t$ by a factor decaying in the accumulated residual before $t$, which forces the network to get early times right before it is credited for later ones.

**Stiffness and scale.** This is the binding constraint in biochemistry. A system with species at nanomolar and millimolar, and rate constants spanning six orders of magnitude, produces per-equation residuals that differ by the same factors. Minimizing the sum means minimizing the largest, and the others are ignored. Two repairs, both necessary rather than optional:

1. **Non-dimensionalize** before writing the residual: scale each state by a characteristic concentration and time by a characteristic rate, so the residuals are $O(1)$ by construction.
2. **Normalize each equation's residual** by its own characteristic magnitude, estimated from the terms rather than guessed.

```python
import jax
import jax.numpy as jnp
import equinox as eqx
import optax

jax.config.update("jax_enable_x64", True)


class ScaleAwarePINN(eqx.Module):
    """PINN for a stiff biochemical ODE system, in non-dimensional coordinates.

    States are learned in log space (positivity for free) and scaled by
    characteristic concentrations; the residual of each equation is divided by
    that equation's own characteristic rate, so no single species dominates.
    """
    net: eqx.nn.MLP
    ff_B: jnp.ndarray                # random Fourier features for time
    c_scale: jnp.ndarray             # characteristic concentration per species
    r_scale: jnp.ndarray             # characteristic rate per equation
    t_scale: float

    def __init__(self, key, n_species, c_scale, r_scale, t_scale,
                 n_features=32, width=64, depth=4, bandwidth=10.0):
        k1, k2 = jax.random.split(key)
        self.ff_B = jax.random.normal(k1, (n_features,)) * bandwidth
        self.net = eqx.nn.MLP(2 * n_features, n_species, width, depth,
                              activation=jnp.tanh, key=k2)
        self.c_scale = jnp.asarray(c_scale)
        self.r_scale = jnp.asarray(r_scale)
        self.t_scale = t_scale

    def features(self, t):
        tau = t / self.t_scale
        arg = 2.0 * jnp.pi * self.ff_B * tau
        return jnp.concatenate([jnp.sin(arg), jnp.cos(arg)])

    def __call__(self, t):
        """Returns concentrations, positive by construction."""
        log_u = self.net(self.features(t))
        return self.c_scale * jnp.exp(log_u)

    def residual(self, t, rhs, theta):
        """Scaled residual: (du/dt - f(u)) / characteristic rate, per equation."""
        u, du_dt = jax.jvp(self.__call__, (t,), (1.0,))
        return (du_dt - rhs(u, theta)) / self.r_scale


def gradient_normalized_loss(model, t_data, u_data, t_coll, rhs, theta, sigma):
    """Returns the loss terms separately so their gradient norms can be balanced."""
    pred = jax.vmap(model)(t_data)
    data = jnp.mean(((pred - u_data) / sigma) ** 2)
    res = jnp.mean(jax.vmap(lambda t: model.residual(t, rhs, theta))(t_coll) ** 2)
    return data, res


def balanced_step(model, opt_state, opt, batch, weights, alpha=0.9):
    """Adaptive loss weighting: rescale the residual weight each step so that the
    mean gradient magnitudes of the data and residual terms match."""
    def data_only(m):
        return gradient_normalized_loss(m, *batch)[0]

    def res_only(m):
        return gradient_normalized_loss(m, *batch)[1]

    g_data = eqx.filter_grad(data_only)(model)
    g_res = eqx.filter_grad(res_only)(model)
    norm = lambda g: jnp.sqrt(sum(jnp.sum(x ** 2) for x in
                                  jax.tree_util.tree_leaves(eqx.filter(g, eqx.is_array))))
    nd, nr = norm(g_data), norm(g_res)
    w_hat = nd / (nr + 1e-12)
    w = alpha * weights["res"] + (1.0 - alpha) * w_hat

    total = jax.tree_util.tree_map(
        lambda a, b: a + w * b,
        eqx.filter(g_data, eqx.is_array), eqx.filter(g_res, eqx.is_array))
    updates, opt_state = opt.update(total, opt_state, eqx.filter(model, eqx.is_array))
    return eqx.apply_updates(model, updates), opt_state, {"res": w}
```

The moving average on the weight is what makes this stable; recomputing it exactly each step makes the loss non-stationary and the optimizer oscillates.

### What PINNs are for in this track

PINNs are competitive for **inverse problems with a spatial field** — estimating a diffusion coefficient map or a source distribution from sparse measurements, where a conventional approach needs a PDE solve per iteration and the PINN needs none. They are also useful when the data are scattered in space and time with no grid, since collocation needs no mesh.

They are not competitive with a good stiff solver for forward simulation of a biochemical ODE system. A Kvaerno or CVODE integration takes milliseconds and is accurate to tolerance; a PINN takes minutes to train and is accurate to whatever the residual reached. Use a solver for the forward problem.

## Operator learning

An operator network learns a map between function spaces, $\mathcal{G}: a \mapsto u$, where $a$ might be an initial condition, a parameter field, or a boundary condition, and $u$ the resulting solution. Trained on pairs from a conventional solver, it then answers new instances by a forward pass.

**DeepONet** factorizes the map into a branch network encoding the input function at fixed sensor locations and a trunk network encoding the query coordinate, combined by an inner product — a learned basis expansion with learned coefficients.

**Fourier neural operators** parameterize the integral kernel in Fourier space. Each layer applies a pointwise linear map plus a spectral convolution: transform, multiply the lowest $k_{\max}$ modes by learned complex weights, transform back. Truncating modes is what makes the operator resolution-independent — the learned weights act on frequencies, not grid points, so a model trained at one discretization evaluates at another.

```python
import torch
import torch.nn as nn


class SpectralConv1d(nn.Module):
    """FNO spectral layer: pointwise multiplication of the lowest modes by learned
    complex weights. Mode truncation is what gives discretization invariance and
    also bounds the frequencies the operator can represent."""

    def __init__(self, in_ch, out_ch, n_modes):
        super().__init__()
        self.n_modes = n_modes
        scale = 1.0 / (in_ch * out_ch)
        self.weight = nn.Parameter(
            scale * torch.rand(in_ch, out_ch, n_modes, dtype=torch.cfloat))

    def forward(self, x):                      # x: (batch, channels, grid)
        n = x.size(-1)
        x_ft = torch.fft.rfft(x)
        out_ft = torch.zeros(x.size(0), self.weight.size(1), n // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        k = min(self.n_modes, x_ft.size(-1))
        out_ft[:, :, :k] = torch.einsum("bik,iok->bok",
                                        x_ft[:, :, :k], self.weight[:, :, :k])
        return torch.fft.irfft(out_ft, n=n)


class FNO1d(nn.Module):
    """Surrogate for a 1-D reaction-diffusion solve: maps (initial field, parameter
    field) to the solution at a fixed horizon."""

    def __init__(self, in_ch=3, width=64, n_modes=16, n_layers=4):
        super().__init__()
        self.lift = nn.Conv1d(in_ch, width, 1)
        self.spec = nn.ModuleList([SpectralConv1d(width, width, n_modes)
                                   for _ in range(n_layers)])
        self.pw = nn.ModuleList([nn.Conv1d(width, width, 1)
                                 for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv1d(width, 128, 1), nn.GELU(),
                                  nn.Conv1d(128, 1, 1))

    def forward(self, u0, param, grid):
        x = torch.stack([u0, param, grid], dim=1)       # (batch, 3, grid)
        x = self.lift(x)
        for s, w in zip(self.spec, self.pw):
            x = torch.nn.functional.gelu(s(x) + w(x))
        return self.proj(x).squeeze(1)


def relative_l2(pred, true):
    return (torch.linalg.vector_norm(pred - true, dim=-1)
            / torch.linalg.vector_norm(true, dim=-1)).mean()
```

The `grid` channel is not decoration: without an explicit coordinate input the operator cannot represent position-dependent behaviour, and a model trained without it fails on any problem whose solution is not translation-equivariant.

### Where operator surrogates pay

The economics are the point. Training an FNO requires on the order of $10^3$–$10^4$ conventional solves. It pays when the number of downstream solves exceeds that, which happens in four situations from this track:

- **Parameter sweeps and bifurcation scans** over a spatial model (Ch. 288).
- **Inverse design** loops that evaluate thousands of candidate parameter fields.
- **Uncertainty propagation** and MCMC, which need $10^5$–$10^6$ forward solves and are otherwise infeasible for a PDE model.
- **Real-time or interactive** use, such as steering a tissue simulation (Ch. 287).

It does not pay for a one-off simulation, and it does not pay when the parameter distribution the surrogate will be queried on differs from the training distribution.

### Limits to state

**Training distribution bounds validity.** An operator trained on initial conditions from one random-field distribution degrades on conditions outside it, and the degradation is not signalled. Report the training distribution; reject or flag out-of-distribution queries.

**Resolution bounds frequency.** Mode truncation and the training grid together cap the spatial frequencies the operator represents. Zero-shot evaluation at finer resolution returns a smooth interpolation, not newly resolved fine structure — the super-resolution property means the model evaluates at any grid, not that it recovers unresolved physics.

**No conservation.** An operator surrogate does not conserve mass, and for a long rollout the drift compounds. Where conservation matters, either project the output onto the conserved manifold or correct it, and report the residual.

**Autoregressive rollout compounds error.** A surrogate trained for a single time step and applied iteratively diverges. Train for the horizon that will be used, or use a surrogate for the quantity of interest rather than for the full field (Ch. 267).
