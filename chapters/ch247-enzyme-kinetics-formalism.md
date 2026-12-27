# Chapter 247 - Enzyme Kinetics Formalism

- [Mass action and elementary steps](#mass-action-and-elementary-steps)
- [The two Michaelis–Menten derivations](#the-two-michaelismenten-derivations)
- [Generic rate laws for networks](#generic-rate-laws-for-networks)
- [Cooperativity](#cooperativity)
- [Inhibition and activation](#inhibition-and-activation)
- [Identifiability from standard assays](#identifiability-from-standard-assays)
- [Where the parameters come from](#where-the-parameters-come-from)
- [What this formalism cannot represent](#what-this-formalism-cannot-represent)

Every dynamical model of a cell is built from rate laws, and almost every rate law in the literature is a Michaelis–Menten form or a decorated variant of it. The formalism is a set of approximations to mass-action kinetics, each with a validity domain, and the parameters it exposes are not all identifiable from the assays that are routinely used to measure them. Both facts propagate into every downstream model in this track.

## Mass action and elementary steps

A reaction network is a set of species $X_i$ with concentrations $x_i$ and reactions $R_j$ with stoichiometric column $s_j$. Under mass action, an elementary reaction with reactants consumed at multiplicities $\alpha_{ij}$ proceeds at

$$v_j = k_j \prod_i x_i^{\alpha_{ij}}$$

and the system is $\dot{x} = S v(x)$ with $S$ the stoichiometric matrix. Mass action is exact for elementary steps in a well-mixed dilute solution. Everything else in this chapter is a reduction of a mass-action network in which fast variables have been eliminated.

The canonical enzyme mechanism is

$$E + S \underset{k_{-1}}{\overset{k_1}{\rightleftharpoons}} ES \overset{k_{\mathrm{cat}}}{\longrightarrow} E + P$$

with conservation $e_T = [E] + [ES]$. In full this is a two-dimensional nonlinear system; the reductions below collapse it to one.

## The two Michaelis–Menten derivations

**Rapid equilibrium** (Michaelis and Menten, 1913) assumes $k_{\mathrm{cat}} \ll k_{-1}$, so $ES$ equilibrates with free enzyme and substrate at dissociation constant $K_S = k_{-1}/k_1$. Then $v = k_{\mathrm{cat}} e_T [S]/(K_S + [S])$.

**Quasi-steady state** (Briggs and Haldane, 1925) assumes $d[ES]/dt \approx 0$, giving the same functional form with

$$K_M = \frac{k_{-1} + k_{\mathrm{cat}}}{k_1}.$$

$K_M$ equals $K_S$ only in the rapid-equilibrium limit. Treating a fitted $K_M$ as a binding affinity is a standard error; for a diffusion-limited enzyme where $k_{\mathrm{cat}} \gg k_{-1}$, $K_M$ exceeds $K_S$ by orders of magnitude and reports on turnover, not affinity.

The validity condition for the standard QSSA is not $e_T \ll s_T$ but the sharper

$$\frac{e_T}{K_M + s_T} \ll 1,$$

derived by Segel and Slemrod from a singular-perturbation analysis. This is exactly the condition that fails *in vivo*: intracellular enzyme concentrations are frequently comparable to substrate concentrations, and many metabolites sit near or below the $K_M$ of their consuming enzymes. The *total* QSSA (tQSSA) repairs this by writing the rate in terms of total rather than free substrate $\bar{s} = [S] + [ES]$:

$$v = \frac{k_{\mathrm{cat}}}{2}\left[(e_T + K_M + \bar{s}) - \sqrt{(e_T + K_M + \bar{s})^2 - 4 e_T \bar{s}}\right],$$

which reduces to the standard form when $e_T \ll K_M + \bar{s}$ and remains accurate when it does not. Simulations of signalling cascades built from standard-QSSA modules and from tQSSA modules diverge qualitatively — the standard form can produce spurious ultrasensitivity when enzyme sequestration is the real mechanism. Use tQSSA whenever a module's enzyme is not in large excess, which in phosphorylation cascades is most of the time.

**Reversibility.** Irreversible rate laws violate thermodynamics wherever a reaction operates near equilibrium, and they make the model's steady state depend on an arbitrary choice of direction. The reversible form

$$v = \frac{V_f [S]/K_{MS} - V_r [P]/K_{MP}}{1 + [S]/K_{MS} + [P]/K_{MP}}$$

is constrained by the Haldane relation

$$K_{\mathrm{eq}} = \frac{V_f K_{MP}}{V_r K_{MS}},$$

which ties four kinetic parameters to one thermodynamic quantity (Ch. 249). Imposing Haldane relations removes one free parameter per reaction and is the cheapest way to stop a fitted model from manufacturing free energy.

## Generic rate laws for networks

Measuring a mechanism-specific rate law for every reaction in a pathway is not feasible. Three generic families are in production use.

**Convenience kinetics** (Liebermeister and Klipp) generalizes reversible Michaelis–Menten to arbitrary stoichiometry with independent binding, yielding for a reaction with substrates $S_i$ and products $P_j$

$$v = E \cdot \frac{k_f^{\mathrm{cat}} \prod_i \tilde{s}_i - k_r^{\mathrm{cat}} \prod_j \tilde{p}_j}{\prod_i (1 + \tilde{s}_i) + \prod_j (1 + \tilde{p}_j) - 1},$$

with $\tilde{s}_i = [S_i]/K_{M,i}$. It is thermodynamically consistent when parameterized through *modular rate law* conventions, which split each $K_M$ into a geometric mean and a ratio and express the ratios in terms of reaction Gibbs energies so that Wegscheider cycle conditions hold by construction.

**Linlog and power-law (S-system / GMA)** forms linearize around a reference state in log space. They fit well near the reference and extrapolate badly; their use is for metabolic control analysis around a measured operating point, not for simulation across conditions.

**Modular rate laws** (common modular, direct binding, simultaneous binding, power-law modular) differ in the denominator's treatment of partially saturated states. The common modular rate law is the default in parameter-balancing workflows and in the SBtab/parameter-balancing toolchain, which takes heterogeneous literature parameters plus thermodynamic constraints and returns a consistent parameter set with posterior uncertainties.

## Cooperativity

The Hill equation

$$\frac{v}{V_{\max}} = \frac{[S]^h}{K^h + [S]^h}$$

is a two-parameter empirical fit, not a mechanism. $h$ is bounded above by the number of binding sites and equals it only in the infinitely cooperative limit; haemoglobin has four sites and $h \approx 2.8$. A fitted $h$ between 1 and $n$ carries no information about which sites are occupied in which order.

**MWC** (Monod, Wyman, Changeux) posits a concerted transition between a tense state T and a relaxed state R, both present as $n$-mers, with allosteric constant $L = [T_0]/[R_0]$ and affinity ratio $c = K_R/K_T < 1$. The fractional saturation is

$$\bar{Y} = \frac{\alpha(1+\alpha)^{n-1} + L c \alpha (1 + c\alpha)^{n-1}}{(1+\alpha)^n + L(1+c\alpha)^n}, \qquad \alpha = [S]/K_R.$$

MWC produces positive homotropic cooperativity only; it cannot generate negative cooperativity, and its three parameters $(L, c, n)$ are poorly identified from a single binding curve because $L$ and $c$ trade off.

**KNF** (Koshland, Némethy, Filmer) allows sequential, induced-fit transitions with subunit-interaction energies and can produce negative cooperativity. It has more parameters and is correspondingly harder to constrain. Structural data distinguishes the two far more effectively than kinetic data does: a concerted quaternary shift visible in two crystal or cryo-EM states supports MWC in a way a Hill coefficient never will.

For circuit design (Ch. 266), what matters is the achievable effective Hill coefficient and the dynamic range, both of which are measurable; the mechanism is secondary.

## Inhibition and activation

With inhibitor $I$ at concentration $i$, define $\alpha = 1 + i/K_i$ (effect on free enzyme) and $\alpha' = 1 + i/K_i'$ (effect on the ES complex). Then

$$v = \frac{V_{\max}[S]}{\alpha K_M + \alpha'[S]}.$$

- Competitive: $\alpha' = 1$. $K_M^{\mathrm{app}}$ rises, $V_{\max}$ unchanged.
- Uncompetitive: $\alpha = 1$. Both fall by $\alpha'$; the $K_M/V_{\max}$ ratio is preserved.
- Mixed: both differ. Noncompetitive is the special case $\alpha = \alpha'$.

The mode is diagnosed from the pattern of double-reciprocal lines (common $y$-intercept for competitive, parallel for uncompetitive), but Lineweaver–Burk fitting itself is obsolete: the transformation makes the error structure heteroscedastic and the fit is dominated by the least precise low-$[S]$ points. Fit the untransformed rate equation by weighted nonlinear least squares and use the reciprocal plot only for display.

$\mathrm{IC}_{50}$ depends on substrate concentration and is not a constant of the inhibitor. The Cheng–Prusoff conversion for competitive inhibition,

$$K_i = \frac{\mathrm{IC}_{50}}{1 + [S]/K_M},$$

requires knowing the mode; applying it to an uncompetitive inhibitor gives the wrong answer in the wrong direction. Tight-binding inhibitors with $K_i$ at or below $e_T$ violate the free-inhibitor approximation entirely and require the Morrison quadratic.

## Identifiability from standard assays

The initial-rate assay measures $v$ at a handful of $[S]$. What it can constrain depends on the range covered.

- If all $[S] \ll K_M$, the rate is $\approx (k_{\mathrm{cat}}/K_M) e_T [S]$ and only the *specificity constant* $k_{\mathrm{cat}}/K_M$ is identifiable. $k_{\mathrm{cat}}$ and $K_M$ are individually unconstrained along a hyperbola. A great deal of published $K_M$ data is of this kind and reports a lower bound dressed as an estimate.
- If all $[S] \gg K_M$, only $V_{\max} = k_{\mathrm{cat}} e_T$ is identifiable, and $k_{\mathrm{cat}}$ only if $e_T$ is independently known and the preparation is fully active. Specific activity reported per mg of total protein conflates $k_{\mathrm{cat}}$ with the active fraction.
- Separate identification requires $[S]$ spanning roughly $0.2 K_M$ to $5 K_M$, which presupposes knowing $K_M$ before designing the assay. Iterate.

Progress-curve analysis fits the integrated rate law to a single time course and is far more information-dense per experiment, but it is confounded by product inhibition, enzyme inactivation and substrate depletion into a regime where the QSSA fails. Both effects bias $K_M$ upward if unmodelled.

The following fits a reversible Michaelis–Menten rate law to initial-rate data in JAX and then computes a profile likelihood for $K_M$, which is the diagnostic that distinguishes a well-determined parameter from one lying in a flat valley.

```python
import jax
import jax.numpy as jnp
from jax.scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

def rate(theta, S, P, e_T, K_eq):
    """Reversible MM with the Haldane relation imposed: V_r is derived."""
    log_kcat_f, log_KmS, log_KmP = theta
    kcat_f, KmS, KmP = jnp.exp(log_kcat_f), jnp.exp(log_KmS), jnp.exp(log_KmP)
    kcat_r = kcat_f * KmP / (K_eq * KmS)          # Haldane
    num = kcat_f * S / KmS - kcat_r * P / KmP
    den = 1.0 + S / KmS + P / KmP
    return e_T * num / den

def nll(theta, S, P, v_obs, sigma, e_T, K_eq):
    pred = rate(theta, S, P, e_T, K_eq)
    return 0.5 * jnp.sum(((v_obs - pred) / sigma) ** 2)

def profile(S, P, v_obs, sigma, e_T, K_eq, theta_hat, grid):
    """Profile likelihood over log K_mS: re-optimize the other two at each point."""
    def inner(log_KmS):
        def obj(free):
            theta = jnp.array([free[0], log_KmS, free[1]])
            return nll(theta, S, P, v_obs, sigma, e_T, K_eq)
        res = minimize(obj, jnp.array([theta_hat[0], theta_hat[2]]), method="BFGS")
        return res.fun
    return jnp.array([inner(g) for g in grid])

# Synthetic assay spanning only [S] << Km: the non-identifiable regime.
key = jax.random.PRNGKey(0)
S = jnp.array([1.0, 2.0, 5.0, 10.0, 20.0]) * 1e-6     # M
P = jnp.zeros_like(S)
truth = jnp.log(jnp.array([50.0, 400e-6, 800e-6]))     # kcat 50/s, KmS 400 uM
e_T, K_eq, sigma = 1e-9, 1e3, 2e-9
v_obs = rate(truth, S, P, e_T, K_eq) + sigma * jax.random.normal(key, S.shape)

fit = minimize(lambda t: nll(t, S, P, v_obs, sigma, e_T, K_eq),
               jnp.log(jnp.array([10.0, 100e-6, 100e-6])), method="BFGS")
grid = jnp.log(jnp.logspace(-5.5, -2.0, 40))
prof = profile(S, P, v_obs, sigma, e_T, K_eq, fit.x, grid)
# prof - prof.min() stays below the chi2(1) 95% threshold of 1.92 across
# four orders of magnitude in KmS: the parameter is practically unidentifiable,
# while kcat/KmS is pinned.
```

The threshold $\Delta \mathrm{NLL} = \chi^2_{1,0.95}/2 = 1.92$ defines the confidence interval; an interval that does not close on one side is the signature of practical non-identifiability, treated systematically in Ch. 253.

## Where the parameters come from

BRENDA (curated from primary literature, with assay conditions) and SABIO-RK (reaction kinetics with explicit experimental context) are the two standing repositories. Both are heterogeneous in temperature, pH, ionic strength, construct and substrate analogue, and aggregating them without covariates produces a parameter distribution whose spread is mostly assay variance.

Across the curated corpus the median enzyme is unimpressive: $k_{\mathrm{cat}} \approx 10\ \mathrm{s^{-1}}$, $K_M \approx 10^{-4}\ \mathrm{M}$, and $k_{\mathrm{cat}}/K_M \approx 10^5\ \mathrm{M^{-1}s^{-1}}$, some four orders below the diffusion limit (Bar-Even et al., *Biochemistry* 2011). Central-carbon enzymes sit above these medians and secondary-metabolism enzymes below. The practical consequence for proteome-constrained models (Ch. 251) is that a default $k_{\mathrm{cat}}$ drawn from the corpus median will be wrong by one to two orders of magnitude for any particular reaction, and the resulting enzyme-cost prediction inherits that error.

*In vitro* $k_{\mathrm{cat}}$ also systematically overestimates *in vivo* apparent catalytic rate $k_{\mathrm{app}}^{\max}$, computed as flux per enzyme copy across conditions; the two correlate but with substantial scatter, and the discrepancy is attributed to incomplete substrate saturation, post-translational modification, inactive fractions and unmodelled regulation. Learned $k_{\mathrm{cat}}$ predictors (DLKcat, TurNuP, and successors trained on sequence plus substrate structure) reach correlations useful for filling gaps in genome-scale reconstructions but do not resolve the *in vitro*/*in vivo* gap, because their training labels are *in vitro*.

## What this formalism cannot represent

The rate laws above assume a well-mixed compartment, no molecular crowding, no channelling between sequential active sites, and parameters constant in time. Each assumption fails somewhere: crowding changes effective rate constants and association equilibria (Ch. 250), metabolons channel intermediates past the bulk pool, and covalent modification changes $V_{\max}$ on the timescale of the simulation. A kinetic model that fits a time course under one condition and fails under another has usually hit one of these, not a parameter error, and no amount of refitting will fix it.
