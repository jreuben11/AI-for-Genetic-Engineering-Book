# Chapter 270 - The Hybrid Modelling Case

- [Two failure modes](#two-failure-modes)
- [Grey-box lineage](#grey-box-lineage)
- [What the structure buys, quantified](#what-the-structure-buys-quantified)
- [When the prior hurts](#when-the-prior-hurts)
- [Where the learned component goes](#where-the-learned-component-goes)
- [The case, stated honestly](#the-case-stated-honestly)

Mechanistic models encode what is known and fail where knowledge is wrong or missing. Machine-learning models encode nothing and need data that biology does not supply. Hybrid models retain the mechanistic skeleton and learn the uncertain parts, which is the right structure in principle and carries specific, measured costs in practice.

## Two failure modes

A mechanistic ODE model is a strong prior: few parameters, hard constraints from stoichiometry and thermodynamics, and extrapolation that follows from the structure rather than from the training distribution. When the structure is right it is extremely data-efficient. When a rate law is wrong — a Hill function assumed where the real mechanism saturates differently, a reaction omitted — the model is *precise and biased*: it fits the data by distorting the parameters it does have, and reports those distorted values as mechanistic quantities with narrow confidence intervals. This is the worse failure, because it is invisible in the fit.

A neural network trained on the same time course has no structural bias and no structural support. It interpolates the training regime, extrapolates arbitrarily, conserves nothing, and gives no mechanistic quantity to interpret. With $10^2$ noisy observations — the normal size of a systems-biology dataset — it is also simply out-fitted by the mechanistic model.

The hybrid position: keep the conservation laws, the known reactions and the measured parameters; replace the uncertain functional forms with universal approximators; estimate both simultaneously. The known structure supplies the inductive bias that the data cannot, and the learned component absorbs the misspecification that would otherwise corrupt the mechanistic parameters.

## Grey-box lineage

The construction is older than its current name. Process systems engineering formulated it as *grey-box* or *hybrid semi-parametric* modelling for bioreactors in the early 1990s: Psichogios and Ungar (*AIChE Journal* 1992) coupled a neural network estimating unmeasured specific growth rates to first-principles mass balances for a fed-batch fermenter, and showed better interpolation, far better extrapolation and lower data requirements than a pure network. Thompson and Kramer, van Can and colleagues and Oliveira developed the architecture taxonomy and the training methods over the following decade, and the field has continued as a distinct literature; a recent review recapitulates it in the universal-differential-equation vocabulary (*Universal Differential Equations for Hybrid Modeling in Process Systems Engineering*, arXiv:2612.39845).

Two architectures from that literature, and the distinction still matters:

**Serial (structured).** The network estimates a quantity that then enters the conservation equations — a specific rate, a kinetic coefficient, a yield. The balance equations are untouched, so mass and energy conservation hold exactly whatever the network outputs.

**Parallel (residual).** The network corrects the mechanistic model's output or its derivative additively: $\dot{x} = f_{\mathrm{mech}}(x,\theta) + \mathrm{NN}(x;\phi)$. More flexible, and the correction is unconstrained, so it can and does drive states negative and break conservation.

```python
import jax
import jax.numpy as jnp
import equinox as eqx

jax.config.update("jax_enable_x64", True)

S = jnp.array([[-1.0,  0.0],          # substrate consumed by growth
               [ 1.0, -1.0],          # biomass produced, decays
               [ 0.0,  1.0]])         # product from decay


class SerialHybrid(eqx.Module):
    """The network emits reaction rates; the stoichiometric matrix maps them to
    state derivatives. Conservation is structural: no network output can create
    an element, because every flux enters through S."""
    net: eqx.nn.MLP

    def __init__(self, key, n_states=3, n_rxn=2, width=16, depth=2):
        self.net = eqx.nn.MLP(n_states, n_rxn, width, depth,
                              activation=jax.nn.softplus, key=key)

    def __call__(self, t, x, args):
        v = jax.nn.softplus(self.net(x))        # rates are non-negative
        return S @ v


class ParallelHybrid(eqx.Module):
    """The network adds an unconstrained correction to a mechanistic derivative.
    Nothing prevents the correction from violating mass balance or positivity."""
    net: eqx.nn.MLP
    theta: jnp.ndarray

    def __init__(self, key, theta0, n_states=3, width=16, depth=2):
        self.net = eqx.nn.MLP(n_states, n_states, width, depth,
                              activation=jnp.tanh, key=key)
        self.theta = theta0

    def mechanistic(self, x):
        mu_max, Ks, kd = self.theta
        s, b, p = x
        mu = mu_max * s / (Ks + s)
        return jnp.array([-mu * b, mu * b - kd * b, kd * b])

    def __call__(self, t, x, args):
        return self.mechanistic(x) + self.net(x)


def mass_balance_residual(model, xs, element_matrix):
    """Elemental closure check: E @ S @ v must vanish for every state visited.
    Returns the worst violation across the trajectory."""
    def resid(x):
        dx = model(0.0, x, None)
        return element_matrix @ dx
    return jnp.max(jnp.abs(jax.vmap(resid)(xs)))
```

For a serial model `mass_balance_residual` returns zero to machine precision by construction, provided the element matrix is a left null vector of `S`. For a parallel model it returns whatever the network happens to output, and tracking it during training is the cheapest diagnostic that the correction has become unphysical.

## What the structure buys, quantified

The claimed advantages are data efficiency, extrapolation and interpretability. The systems-biology evidence qualifies each.

**Data efficiency and the noise floor.** Philipps, Schmid and Hasenauer (bioRxiv 2024.11.29.626122) evaluated hybrid models on a seven-state oscillatory glycolysis model across twenty data settings — 8, 16, 31, 46 and 61 observations per observable crossed with 5%, 10%, 20% and 35% measurement noise — with 10,000 optimization starts per setting. Noise and sparsity, not network capacity, determined success: higher noise degraded fit and prediction regardless of network size or hyperparameters, and sparsity bit hardest in the low-data regime (8 versus 16 points). Under poor data the hybrid models recovered *damped* rather than sustained oscillations; quantitatively informative oscillatory predictions appeared only in the best settings (5% noise with 61 points per observable). Hybrid structure does not rescue a dataset that is too noisy or too sparse; it raises the floor and the floor is still above typical biological data.

**Extrapolation is directional.** A hybrid extrapolates in the directions the mechanism constrains and not in the directions the network covers. A model whose network learns a saturating uptake term will extrapolate correctly to a new dilution rate, because the balance equations handle that, and incorrectly to a substrate concentration outside the training range, because the network has no basis there. State the extrapolation claim per direction.

**Interpretability is not automatic.** The same study found that the mechanistic parameters estimated inside a hybrid model frequently did not match the known values, even when the fit was good — the network absorbs part of the mechanistic contribution, and the resulting parameter estimates are different local optima of a landscape the network has reshaped. Interpretation requires the identifiability analysis of Ch. 276, not merely the presence of a mechanistic term.

## When the prior hurts

The hybrid premise assumes the retained mechanism is correct. When it is not, the hybrid inherits the bias and spends the network's capacity compensating for it. Diagnostic work on scientific machine learning across problem classes (*SciML in the Wild: A Diagnostic Study of When Structural Priors Help and When They Hurt*, arXiv:2607.09684) finds the expected pattern: structural priors help where the prior is approximately right and the data are limited, and hurt where the prior is wrong, with the harm increasing as the data become more informative — because a flexible model would have learned the truth that the prior is preventing.

The corollary for biology is specific. A retained reaction with the wrong stoichiometry, a wrong compartment assignment, or a wrong conservation relation is worse inside a hybrid than outside one, because the network will fit the data around it and the error becomes unattributable. Audit the retained skeleton — stoichiometry, conservation, thermodynamic direction (Ch. 249) — before adding any learned component.

## Where the learned component goes

Four placements, in increasing order of how much structure they discard, with the trade-offs the systems-biology study measured:

| Placement | What is learned | Keeps | Cost |
|---|---|---|---|
| A kinetic term inside one reaction | One rate function | Stoichiometry, all other reactions | Smallest; most interpretable |
| One species' full derivative | That species' entire right-hand side | Everything else | Loses that species' balance |
| Augmentation species | Extra latent states with learned dynamics | The original model intact | Latent states can go negative and are uninterpretable |
| The observable mapping | Measurement model, not dynamics | The whole ODE system | Cheapest to train; says nothing about mechanism |

The last is worth noting for its cost profile: with the network in the observable mapping rather than inside the differential equation, optimization averaged under one minute per model against roughly 12 and 45 minutes for networks embedded in the dynamics, because gradients no longer propagate through the solver. Where the uncertainty is genuinely in the measurement — an unknown ratio or a nonlinear readout — that is where the network belongs, and putting it there is a hundredfold cheaper.

Constraining the learned component is the single most effective intervention. In the same study, imposing mass conservation on a network approximating a nuclear export reaction — transforming the network's outputs so that they sum to zero at the level of the stoichiometric matrix — produced a usable fit on real STAT5 dimerization data and made generic weight-decay regularization largely unnecessary, because the constraint had already removed the flexibility that regularization exists to control.

## The case, stated honestly

Hybrid modelling is the right default when a partial mechanism is available and trusted, the missing part is a functional form rather than a whole subsystem, and the data are too sparse for a free-form model. It delivers conservation guarantees that no purely learned model provides, and it localizes the uncertainty to a named term that can be interrogated.

It does not deliver: reliable recovery of the missing mechanism under realistic noise (Ch. 274 and Ch. 276), mechanistic parameter estimates that can be read off without identifiability analysis, or an advantage over the mechanistic model by information criteria — in the STAT5 case the hybrid improved the negative log-likelihood from 138.22 to 86.88 and lost decisively on both AIC (479.76 versus 294.44) and BIC (766.0 versus 311.28), because it carried 153 estimated parameters against 9 on 48 data points. A likelihood improvement from a hybrid is not evidence that the hybrid is the better model, and the comparison has to be made.
