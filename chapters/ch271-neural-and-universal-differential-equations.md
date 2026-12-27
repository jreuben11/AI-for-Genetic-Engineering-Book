# Chapter 271 - Neural and Universal Differential Equations

- [Neural ODEs](#neural-odes)
- [Universal differential equations](#universal-differential-equations)
- [Structure preservation](#structure-preservation)
- [A reaction-network UDE with a monotone learned rate](#a-reaction-network-ude-with-a-monotone-learned-rate)
- [Sizing the network](#sizing-the-network)
- [Where UDEs sit relative to the alternatives](#where-udes-sit-relative-to-the-alternatives)

Two points on a spectrum. A neural ODE parameterizes the entire vector field with a network. A universal differential equation retains the known terms of the vector field and learns only the uncertain ones. The difference is not a matter of degree: the retained terms carry conservation, thermodynamic direction and dimensional structure that the learned terms cannot reconstruct.

## Neural ODEs

$$\dot{x} = \mathrm{NN}(x, t; \phi), \qquad x(t_0) = x_0.$$

Training is by gradient descent on a trajectory loss with gradients from the adjoint (Ch. 269). The formulation gives continuous-time dynamics with memory cost independent of the number of solver steps, and it underpins continuous normalizing flows and latent-ODE sequence models.

For biology it has three structural problems.

**No conservation.** Nothing constrains the learned field to respect mass balance, so total atoms drift. In a model with a conserved moiety this shows as a slow drift in the total, which looks like a solver artefact and is not.

**No positivity.** The learned field can carry a state through zero into negative concentration, and the solver will follow it.

**Trajectories cannot cross.** The flow of an autonomous ODE is a homeomorphism, so two trajectories in the same state space never intersect. A dataset in which the same measured state is followed by different futures — which happens whenever a relevant variable is unobserved — cannot be fitted by an autonomous neural ODE at all. Augmented neural ODEs add latent dimensions to restore the needed freedom, at the price of latent states with no interpretation.

A neural ODE is therefore appropriate when the dynamics are genuinely unknown, the data are abundant, and the goal is forecasting rather than mechanism.

## Universal differential equations

$$\dot{x} = f(x, \theta) + U(x; \phi) \quad \text{(residual form)}, \qquad \dot{x} = f\big(x, \theta, U(x;\phi)\big) \quad \text{(structured form)}.$$

Rackauckas and colleagues introduced the framework and its software; the structured form is the one that matters for biology, because the universal approximator sits *inside* a term whose role is fixed — a reaction rate, a yield coefficient, a transport flux — and the stoichiometry then maps it to state derivatives. The mechanistic parameters $\theta$ and the network parameters $\phi$ are estimated jointly.

The natural formulation for biochemistry is over chemical reaction networks. A reaction with rate $c(X; p)$ has that rate replaced by $U(X;\phi)$; the resulting object is still an ODE system derived from the network, with every flux entering through the stoichiometric matrix. Loman and Baker (arXiv:2510.14140) make the case that this is the right setting: reaction networks arise across systems biology, epidemiology, pharmacology and population dynamics, and the state-dependent rates in them — Hill functions above all — are precisely the components chosen from convenient parametric families with limited mechanistic justification. Replacing a Hill function with a learned function removes an assumption rather than adding one.

Work on biochemically informed neural ODEs (arXiv:2605.24170) makes the same structural point from the other direction: writing the dynamics as a stoichiometric system in which a network supplies the process rates, rather than letting a network produce state derivatives directly, is what makes the learned object a set of interacting processes rather than an unconstrained field.

## Structure preservation

A residual-form UDE inherits the neural ODE's pathologies. Three repairs, in increasing order of strength.

**Penalize.** Add a loss term for negative states or for conservation violation. Cheap, and it constrains the fitted trajectory rather than the model — the trained model can still produce negative states on a new initial condition.

**Transform.** Emit $\mathrm{softplus}$ or $\exp$ of the network output when the quantity is a non-negative rate, or integrate in log-concentration coordinates so positivity is automatic. Log coordinates break down when a species legitimately reaches zero.

**Constrain structurally.** Emit through the stoichiometric matrix (so conservation is a property of $S$), or transform the network's outputs so they sum to zero across the species a reaction connects. The latter is what made a hybrid model of STAT5 nuclear export fit real data in the Philipps et al. study, and it also removed most of the need for weight-decay regularization — the constraint had already eliminated the flexibility regularization exists to control.

Dedicated work on non-negative UDEs (arXiv:2406.14246) addresses the problem directly for systems-biology applications, and structure-preserving UDEs for epidemic dynamics (arXiv:2611.23291) make the general argument: generic additive corrections violate properties that the model class is defined by, and the repair belongs in the architecture rather than in the loss.

When the mechanistic part includes algebraic constraints — a conservation relation solved algebraically, a quasi-steady-state species, a thermodynamic equality — the object is a neural DAE rather than a neural ODE, and the index of the DAE determines whether it can be integrated at all. `SiNDAE` (arXiv:2612.08296) provides simultaneous training for neural differential-algebraic systems, which is the collocation-style alternative to differentiating through an implicit solve.

## A reaction-network UDE with a monotone learned rate

The example below retains a two-state self-activation network, replaces the activation rate with a universal approximator, and imposes monotonicity architecturally. Monotonicity is enforced by non-negative weights with a monotone activation, which makes the composed function monotone in its input by construction. Loman and Baker found that constraints of exactly this kind can negate almost the entire identifiability penalty of introducing the learned component.

```python
import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax as dfx
import optax

jax.config.update("jax_enable_x64", True)


class MonotoneRate(eqx.Module):
    """Monotone non-negative scalar function of one input.

    Non-negative weights plus a monotone activation compose to a monotone map;
    softplus on the output makes it a valid non-negative reaction rate.
    Weights are stored unconstrained and passed through softplus, so the
    constraint holds at every point of the optimization, not just at the end.
    """
    w: list
    b: list
    scale: jnp.ndarray

    def __init__(self, key, width=16, depth=2):
        keys = jax.random.split(key, 2 * depth + 2)
        dims = [1] + [width] * depth + [1]
        self.w = [jax.random.normal(keys[i], (dims[i + 1], dims[i])) * 0.5 - 1.0
                  for i in range(len(dims) - 1)]
        self.b = [jnp.zeros(dims[i + 1]) for i in range(len(dims) - 1)]
        self.scale = jnp.array(0.0)

    def __call__(self, x):
        h = jnp.atleast_1d(x)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            h = jax.nn.softplus(w) @ h + b          # non-negative weights
            if i < len(self.w) - 1:
                h = jax.nn.softplus(h)              # monotone, smooth
        return jax.nn.softplus(self.scale) * jax.nn.softplus(h[0])


class SelfActivationUDE(eqx.Module):
    """X -(A(X))-> X ,  X -(d)-> 0 ,  with a second species Y coupling in.

    Reactions:  0 -> X at rate A(Y);  X -> 0 at rate d*X;
                X -> Y at rate k;     Y -> 0 at rate dy*Y.
    A(Y) is the learned rate; everything else is mechanistic.
    Stoichiometry is fixed, so the learned rate cannot break mass bookkeeping.
    """
    rate: MonotoneRate
    log_theta: jnp.ndarray          # log of (d, k, dy)

    S = jnp.array([[1.0, -1.0, -1.0,  0.0],
                   [0.0,  0.0,  1.0, -1.0]])

    def __init__(self, key, theta0):
        self.rate = MonotoneRate(key)
        self.log_theta = jnp.log(jnp.asarray(theta0))

    def fluxes(self, state):
        x, y = state
        d, k, dy = jnp.exp(self.log_theta)
        return jnp.array([self.rate(y), d * x, k * x, dy * y])

    def __call__(self, t, state, args):
        return self.S @ self.fluxes(state)


def simulate(model, y0, ts):
    sol = dfx.diffeqsolve(
        dfx.ODETerm(model), dfx.Kvaerno5(), t0=float(ts[0]), t1=float(ts[-1]),
        dt0=1e-3, y0=y0, saveat=dfx.SaveAt(ts=ts),
        stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-10),
        adjoint=dfx.RecursiveCheckpointAdjoint(checkpoints=64),
        max_steps=10**6)
    return sol.ys


def loss_fn(model, y0, ts, obs, sigma, lam):
    pred = simulate(model, y0, ts)
    nll = 0.5 * jnp.sum(((obs - pred) / sigma) ** 2)
    net_params = jnp.concatenate([w.ravel() for w in model.rate.w])
    return nll + lam * jnp.sum(net_params ** 2) / net_params.size


@eqx.filter_jit
def step(model, opt_state, opt, y0, ts, obs, sigma, lam):
    loss, grads = eqx.filter_value_and_grad(loss_fn)(model, y0, ts, obs, sigma, lam)
    updates, opt_state = opt.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    return eqx.apply_updates(model, updates), opt_state, loss


def fit(key, y0, ts, obs, sigma, lam=1.0, n_steps=20000, lr=5e-3):
    model = SelfActivationUDE(key, theta0=jnp.array([1.0, 1.0, 1.0]))
    opt = optax.adam(lr)
    opt_state = opt.init(eqx.filter(model, eqx.is_array))
    for _ in range(n_steps):
        model, opt_state, loss = step(model, opt_state, opt, y0, ts, obs, sigma, lam)
    return model, float(loss)
```

Three details carry the design. Mechanistic parameters are stored as logs, because biochemical parameters span orders of magnitude and an unbounded linear-space optimizer wastes its budget. The regularization penalty is normalized by the number of network parameters, so the weight $\lambda$ has a comparable meaning across network sizes — the Philipps et al. study used exactly this normalization and found $1 < \lambda < 10$ optimal at 5–10% noise and $0.1 < \lambda < 1$ at 20–35%. And the monotonicity constraint lives in the parameterization rather than in a penalty, so it cannot be traded off against fit.

## Sizing the network

The empirical finding across the systems-biology evaluations is that network architecture barely matters. Successful fits occurred across a wide range of widths, depths and activation functions, with no consistent preference; increasing network size slightly increased optimization time and conferred no benefit. The operative constraint is only that the network be flexible enough to represent the missing dynamics, which for a one- or two-input rate function is satisfied by two hidden layers of a dozen units.

Two settings did show a tendency. Higher initial Adam learning rates were more often successful. And input normalization was mildly *counterproductive* — the usual machine-learning reflex — because when input species span orders of magnitude, those magnitude differences carry information that normalization removes.

The corollary is that effort belongs in the optimization strategy and the constraints, not in architecture search. Ch. 273 covers the first; the constraints are above.

## Where UDEs sit relative to the alternatives

| Model | Conservation | Extrapolation | Data needed | Mechanistic output |
|---|---|---|---|---|
| Mechanistic ODE | Exact | Follows structure | Least | Parameters, if identifiable |
| Structured UDE | Exact (through $S$) | Structural directions only | Moderate | Parameters plus a learned function |
| Residual UDE | Not guaranteed | Weaker | Moderate | A correction term of unclear status |
| Neural ODE | None | In-distribution only | Most | None |

The structured UDE is the only row that keeps conservation while admitting that a functional form is unknown. The cost is in the identifiability of what it learns, which is Ch. 276, and in the optimization, which is harder than for either neighbour: the objective landscape is multimodal, single-start optimization fails, and even 10,000 multi-start runs under favourable data did not show convergence of either the training objective or the mechanistic parameters.
