# Chapter 291 - Physiological and Organ-Scale Models

- [The PBPK structure](#the-pbpk-structure)
- [Deep uncertainty in virtual screening](#deep-uncertainty-in-virtual-screening)
- [Organ-scale models](#organ-scale-models)
- [Calibrating against microphysiological systems](#calibrating-against-microphysiological-systems)
- [Whole-body metabolism](#whole-body-metabolism)
- [What the data constrain](#what-the-data-constrain)

Above the tissue is the body. Physiologically based pharmacokinetic models, organ-scale electromechanical models and whole-body metabolic models all describe a human as a small number of compartments connected by flow, and all of them are now used to support decisions — dosing, device programming, candidate selection — rather than only to explain. That shift raises the identifiability question in its sharpest form, because a prediction used for a decision carries an error bar whether or not anyone computes it.

## The PBPK structure

The same structure appears in drug development as the first-in-human dose projection and drug–drug interaction tool (Ch. 408), and as the pharmacokinetic end of a QSP model (Ch. 301).

A PBPK model is a system of material balances over organ compartments connected by blood flow. For a perfusion-limited tissue $i$ — one where distribution is fast relative to delivery, so the tissue is well-mixed with its outflowing blood —

$$V_i \frac{dC_i}{dt} = Q_i\left(C_{\text{art}} - \frac{C_i}{K_{p,i}/B\!:\!P}\right) - \text{CL}_{\text{int},i}\, f_{u,i} \frac{C_i}{K_{p,i}}$$

where $Q_i$ is blood flow, $K_{p,i}$ the tissue-plasma partition coefficient, $B\!:\!P$ the blood-to-plasma ratio, $f_u$ the unbound fraction and $\text{CL}_{\text{int}}$ intrinsic clearance, nonzero only in eliminating organs. A permeability-limited tissue splits into vascular, interstitial and cellular subcompartments with a permeability-surface-area product between them. The venous compartment collects flow-weighted outflow from every tissue, the arterial compartment receives it back through the lung, and the system closes.

A tissue draining into the portal vein is a structural exception: its effluent enters the liver rather than the venous pool, so the liver's arterial supply is its total flow minus the portal contribution, and an orally dosed or hepatically extracted drug sees first pass only if the compartment graph is wired that way. Omitting the portal edge inflates predicted oral exposure by the hepatic extraction ratio.

The *system* parameters — tissue volumes, blood flows, tissue composition — are tabulated for reference individuals and scalable by age, sex and body composition, and the enzyme abundances that set $\text{CL}_{\text{int}}$ are tabulated the same way, which is what makes extrapolation to children or to hepatic impairment a change of parameters rather than a refit. The *drug* parameters are the problem: $K_p$ for every tissue, $f_u$, $\text{CL}_{\text{int}}$, $B\!:\!P$, $\log D$, $pK_a$. Of these, $K_p$ is not measured per tissue in practice; it is predicted from tissue composition by a mechanistic partitioning model, of which the two canonical families are Rodgers and Rowland (which treats ionization explicitly, with acidic phospholipid binding for cations) and Schmitt (which can be calibrated to a library of measured partitioning). The $K_p$ model is an embedded sub-model with its own assumptions, and in an early-discovery workflow the properties it consumes are themselves QSAR predictions from structure.

```python
# PBPK forward solve over perfusion-limited compartments, assembled from a
# table rather than hand-written per organ, so the same code serves any
# compartment set; a permeability-limited tissue enters as the vascular /
# interstitial / cellular split described above, with its own PS products.
# Stiff because flows and volumes span orders of magnitude.
import jax
import jax.numpy as jnp
import diffrax as dfx
from functools import partial

# Reference adult, ~70 kg: volumes (L) and blood flows (L/h). Cardiac output
# is the sum of the systemic flows less the gut's portal contribution, which
# reaches the liver rather than the arterial pool; the lung carries all of it.
REFERENCE_ADULT = {
    "lung":    (0.5,  312.0), "liver":   (1.8,  90.0),
    "kidney":  (0.31,  66.0), "gut":     (1.2,  60.0),
    "muscle":  (29.0,  45.0), "adipose": (14.5, 15.0),
    "brain":   (1.45,  42.0), "rest":    (10.0, 54.0),
}
V_VEN, V_ART, Q_CO = 3.4, 1.7, 312.0


def build_rhs(V, Q, Kp, BP, CLint, fu, Q_co, V_ven, V_art, portal=None):
    """V, Q, Kp, CLint: (n_tissue,). CLint is zero in non-eliminating organs.

    State layout: [C_tissue (n), C_ven, C_art]. Concentrations are total
    tissue concentrations; the effluent blood concentration of tissue i is
    C_i / (Kp_i / BP). portal: (gut_index, liver_index) to route the gut's
    effluent through the liver instead of the venous pool.
    """
    n = V.shape[0]

    def rhs(t, y, infusion):
        Ct, Cven, Cart = y[:n], y[n], y[n + 1]
        C_eff = Ct / (Kp / BP)                     # blood leaving each tissue
        clearance = CLint * fu * Ct / Kp           # zero where CLint == 0
        C_in = jnp.full(n, Cart)
        to_ven = Q * C_eff
        if portal is not None:
            g, h = portal                          # static Python ints
            C_in = C_in.at[h].set(
                (Q[g] * C_eff[g] + (Q[h] - Q[g]) * Cart) / Q[h])
            to_ven = to_ven.at[g].set(0.0)         # gut drains to the liver
        dCt = (Q * (C_in - C_eff) - clearance) / V
        # venous pool collects every tissue's effluent; lung returns to artery
        dCven = (jnp.sum(to_ven) - Q_co * Cven + infusion(t)) / V_ven
        dCart = Q_co * (Cven - Cart) / V_art       # no pulmonary elimination
        return jnp.concatenate([dCt, jnp.array([dCven, dCart])])

    return rhs


# rhs and infusion are Python callables, not JAX types: they must be static.
@partial(jax.jit, static_argnums=(0, 3), static_argnames=("n_save",))
def simulate(rhs, y0, t1, infusion, n_save=200):
    ts = jnp.linspace(0.0, t1, n_save)
    sol = dfx.diffeqsolve(
        dfx.ODETerm(rhs), dfx.Kvaerno5(), t0=0.0, t1=t1, dt0=1e-4, y0=y0,
        args=infusion, saveat=dfx.SaveAt(ts=ts),
        stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-12),
        adjoint=dfx.RecursiveCheckpointAdjoint(checkpoints=64),
        max_steps=10**7)
    return ts, sol.ys


def pk_statistics(ts, C_tissue, fu_tissue, threshold):
    """Cmax,u, AUCu and time above threshold for one tissue's unbound curve."""
    Cu = C_tissue * fu_tissue
    auc = jnp.trapezoid(Cu, ts)
    above = Cu > threshold
    # contiguous-interval length via trapezoid on the indicator
    t_above = jnp.trapezoid(above.astype(Cu.dtype), ts)
    return jnp.max(Cu), auc, t_above
```

An intravenous bolus enters as an initial condition on the venous compartment, $C_{\text{ven}}(0) = \text{dose}/V_{\text{ven}}$, rather than through `infusion`, which carries infusions and absorption from a gut depot.

## Deep uncertainty in virtual screening

Farahat, Flaherty, Fox and Akpa quantified what happens when PBPK models are driven by QSAR-predicted properties rather than measured ones. The design is the model to follow: validate fidelity first on compounds with measured inputs, then propagate parameter uncertainty matched to published property-prediction error, then ask whether the predictions still discriminate between candidates.

Four PBPK models were validated against 1 854 experimental datapoints for partition coefficients and volume of distribution — one modified Rodgers-Rowland-Lukacova model of the authors', a second Rodgers-Rowland-based model from Mathew et al., and the calibrated and uncalibrated variants of the Schmitt-based Pearce model. All four achieved broadly similar fidelity with measured inputs. Then $10^4$ pseudomolecules were generated by correlated sampling (a Gaussian copula fitted to the Obach dataset's property distributions) over relative molecular mass, $f_u$, $\text{CL}_{\text{int}}$, $\log D$ and $pK_a$, each perturbed by a distribution matched to published QSAR mean absolute error — $f_u$ 0.075, $\log D$ 0.467, $pK_a$ 0.42, $\log(\text{CL}_{\text{int}})$ 0.25 — and $10^3$ Monte Carlo realizations run through each model, $4\times10^7$ simulations in all.

The coefficient of variation of predicted PK statistics ranged from $10^{-6}$ to 31 depending on molecule and model. That range is the headline: for some molecule-model pairs the prediction is insensitive to realistic input error, and for others the standard deviation is thirty times the mean.

Clustering molecules by the 24 pairwise Wasserstein distances between model prediction distributions (four models pairwise, four PK outcomes) split the set cleanly: 751 molecules (7.5%) with discordant predictions and 9 249 (92.5%) concordant. Within-cluster concordance correlation coefficients were 0.95 [0.61, 1.00] for the concordant cluster against 0.76 [0.029, 1.00] for the discordant one, worst for $V_{ss}$ (0.51) and time above 0.1 µM (0.40). The discordant cluster is a specific region of chemical space: exclusively bases (78%) and zwitterions (22%), more lipophilic ($D_{KS} = 0.67$, Cohen's $d = 1.67$) and more highly protonated (acceptor $pK_a$: $D_{KS} = 0.70$, $d = 1.92$) than the rest. Twenty-eight percent of the 862 real Obach compounds (240) map into it.

Within that cluster, comparing the two Rodgers-Rowland-based models separates structural from parametric causes. Of the 240 compounds, 108 had nominal predictions agreeing within two-fold and 132 did not. Disagreement in nominal predictions coincided with greater discordance under uncertainty (Cohen's $d = -1.6$, $D_{KS} = 0.77$), so most of the discordance is structural — the two models make different assumptions about how lipophilicity and ionization determine partitioning, within the same nominal framework. But parameter uncertainty *also* drove divergence for the compounds whose nominal predictions agreed ($d = 0.94$, $D_{KS} = 0.35$), so the whole region is more susceptible to input error regardless.

Two design lessons follow, and they generalize beyond PBPK. First, **do not binarize model terms on molecule properties**. The Mathew model classifies a molecule as cationic and then heavily weights acidic phospholipid interaction, and effectively excludes plasma and interstitial protein binding for molecules classified as both protonated and lipophilic and highly bound. Those switches make its predictions depend almost entirely on $\log D$-$pK_a$ interaction, with variance in $V_{ss}$ reaching $10^{16}$ L²/kg² for some pseudomolecules. Second, **calibration buys fidelity at the cost of flexibility**. Calibrating the Pearce model brought its median $V_{ss}$ variance into line with the others (95% interval 0.16–0.17 L²/kg²) and made the variance nearly uniform across chemical space, but also produced outliers with variance around $10^{-3}$ L²/kg² — predictions essentially insensitive to input properties. The calibration reduces $K_{pu}$ in adipose by about 93% and raises it in liver by about 42%, so for lipophilic molecules it gate-keeps the relevance of hepatic metabolism: it moves compound out of non-metabolic hold-up and into the liver, which is what makes the dynamics respond to $\text{CL}_{\text{int}}$ at all.

```python
# Sobol' sensitivity with CORRELATED inputs (Kucherenko estimator). With
# correlated properties -- and logD, pKa, fu and CLint are correlated across
# drug-like space -- the ordinary first-order and total indices no longer
# decompose the variance, because correlation is itself a channel of
# interaction. S_i^TC sums parameter i's main effect and its correlative
# interactions; S_i^TU sums its main effect and the correlation-independent
# interactions. Sum of S^TC above 1 therefore signals correlation effects.
import numpy as np


def sobol_correlated(f, sampler, i, n=2**14, rng=None):
    """Return (S_TC, S_TU) for input i.

    f: callable on an (n, d) array of inputs -> (n,) scalar output.
    sampler: callable(n, rng) -> (n, d) draws from the JOINT (correlated)
        input distribution.
    sampler also needs conditionals; supply them as attributes:
      sampler.cond_i(x_i, rng)   -> draws of x_~i given x_i
      sampler.cond_not_i(x_ni, rng) -> draws of x_i given x_~i
    """
    rng = np.random.default_rng() if rng is None else rng
    X = sampler(n, rng)
    y = f(X)
    var = y.var(ddof=1)

    # S_TC: resample everything EXCEPT i from the conditional given x_i.
    Xa = X.copy()
    Xa[:, np.arange(X.shape[1]) != i] = sampler.cond_i(X[:, i], rng)
    s_tc = 1.0 - 0.5 * np.mean((y - f(Xa)) ** 2) / var

    # S_TU: resample i alone from the conditional given x_~i.
    Xb = X.copy()
    Xb[:, i] = sampler.cond_not_i(X[:, np.arange(X.shape[1]) != i], rng)
    s_tu = 0.5 * np.mean((y - f(Xb)) ** 2) / var
    return s_tc, s_tu
```

The sensitivity result decides where effort should go. For the Mathew model, $V_{ss}$ variance arose almost entirely from parameter interactions, which means no amount of improvement in any single QSAR predictor would narrow its predictions — the uncertainty is structural, expressed through interaction. For the authors' model and the Pearce model, reducing error in $f_u$ or $\log D$ directly reduces variance in all PK outcomes, so better property prediction would help. Choosing a PBPK abstraction therefore determines whether improving the upstream machine-learning models is worth doing at all.

Stated limitations bound the result: the analysis included large molecules and non-hepatically-cleared compounds that violate model assumptions, though molecular mass did not map consistently onto poor prediction — of 101 compounds above 600 Da only 16 had more than ten-fold error, and of the 62 compounds with more than ten-fold error many are DNA-intercalating chemotherapeutics whose disposition is target-mediated.

## Organ-scale models

PBPK treats an organ as a stirred tank. Organ-scale models resolve its anatomy and physics, and cardiac electromechanics (Ch. 601) is the mature case: monodomain or bidomain electrophysiology with a cell-level ionic model at every node, coupled to active contraction, passive hyperelasticity and a circulatory boundary condition. Going from a scan to a mesh with material properties and loads is the subject of Ch. 537. Coupled electrophysiology-biomechanics-haemodynamics now runs on GPU finite-element environments, which moves the field from single-beat studies to the many-beat, many-parameter runs that calibration needs.

The ionic model is a model choice with consequences rather than a detail. Comparing ten Tusscher-Panfilov and Tomek ionic models in stratified 3D ventricles shows that rate-dependent behaviour of the whole digital twin depends strongly on which ionic model and which transmural heterogeneity representation is used — so a patient-specific calibration performed under one ionic model does not transfer.

The binding constraint on clinical use is not solver speed but the imaging and calibration burden: a patient-specific cardiac twin conventionally needs advanced imaging and computationally intensive per-patient fitting (Ch. 604). Physics-based generative models for cardiac twins attack that by learning a prior over anatomies (Ch. 536) and parameters so that a twin can be instantiated from sparser data.

The circulatory system itself is modelled as a one-dimensional network: closed-loop arterial, venous and portal-venous trees with heart and pulmonary circulation and a capillary micro-circulation, solved with multicore parallel schemes (Ch. 602). The 1D reduction is a Chapter 267 reduction and it is good for wave propagation and pressure-flow relations; it is not a substitute for 3D flow where geometry matters. Multiscale particle-transport frameworks that couple whole-body pharmacokinetic scope to vessel-level resolution exist precisely because neither scale alone answers signalling-molecule transport questions.

A single-cell PBPK variant pushes the compartment idea the other way, resolving disposition at cellular scale within a tissue compartment, which connects this chapter to the agent-based tissue models of Chapter 285.

## Calibrating against microphysiological systems

Organ-on-chip systems promise drug parameters measured in human tissue rather than extrapolated from animals, and the question is whether chip measurements scale to human pharmacokinetics. Sherfey, Rajan and colleagues report the most complete published test for small molecules: a multi-tissue chip interconnecting primary human liver, kidney proximal tubule and skeletal muscle microphysiological systems by closed-loop recirculating basal medium with continuous oxygenation, each tissue functional for at least 15 days, with the kidney monolayer gated on a transepithelial electrical resistance of at least 100 Ω·cm².

Nineteen drugs spanning all Extended Clearance Classification System classes were dosed in six non-interacting cocktails and sampled at 1, 4, 8, 24, 48, 72, 96 and 120 h. On-chip measurements — unbound intrinsic hepatic clearance from 3.01 (rosuvastatin) to 321 µL/min/million cells (diclofenac), kidney basal-to-apical permeability from 0.0002 (raloxifene) to 0.004 cm/min (penicillin G), steady-state efflux ratio from 0.44 (repaglinide) to 4.34 (fluvastatin), muscle lysate-to-media ratio from 0.014 (rosuvastatin) to 2.8 (desipramine) — were scaled to clinical parameters and then fed into PK-Sim PBPK models with the predefined metabolic and renal processes replaced.

| Predicted parameter | Within 2-fold | Within 3-fold |
|---|---|---|
| Hepatic clearance $\text{CL}_H$ | >30% | >60% (average fold error 4) |
| Renal clearance $\text{CL}_R$ | >30% | — |
| Total clearance $\text{CL}_T$ | >40% | >60% |
| Volume of distribution $VD_{ss}$ | >45% | >55% |

Predicted human hepatic clearance spanned 0.26 (alprazolam) to 19.8 mL/min/kg (zidovudine) and $VD_{ss}$ 0.06 (rosuvastatin) to 12.98 L/kg (desipramine). Clinical concentration-time profiles were then predicted prospectively, without calibration to *in vivo* data, for midazolam (hepatic), metformin (renal) and verapamil (mixed).

The chip reproduced qualitative mechanism correctly where it matters: midazolam depleted in the basal compartment within 48 h with no concentration differential across the kidney, indicating hepatic clearance with no active transport; verapamil showed passive transport with apical-to-basal reabsorption feeding metabolism; bosentan and rosuvastatin showed low metabolic clearance with active apical secretion; metformin accumulated apically through basolateral hOCT2 uptake with minimal hepatic clearance; tolbutamide needed more than 120 h to deplete 30%, which is the regime single-tissue flow-through systems cannot reach.

Read the accuracy honestly. Thirty to forty-five percent within two-fold and sixty percent within three-fold, with an average fold error of 4 on hepatic clearance, is a working predictor and not a replacement for measurement; renal clearances of metformin, rosuvastatin and zidovudine were underpredicted. And $VD_{ss}$ was predicted not mechanistically but through **an empirical scaling factor** fitted to the observed correlation between muscle lysate-to-media ratio and clinical $VD_{ss}$ — a one-parameter regression standing in for whole-body distribution, which cannot extrapolate outside the chemical space it was fitted on. The authors name hepatobiliary clearance as outside the current platform, note the absence of a gut compartment for bioavailability, and point to kidney transporter proteomics as the characterization renal predictions need.

## Whole-body metabolism

The third organ-scale family models metabolism rather than disposition: a whole-body network in which organs exchange metabolites through the circulation, with each organ's internal metabolism represented at some level of detail. Physiology-based whole-body models of human metabolism built on a generalized formalism for writing large metabolic networks systematically are the current form, and they sit between the constraint-based formulations of Chapter 264 and the kinetic models of Chapter 248: large enough to carry inter-organ exchange, small enough to be dynamic.

Circadian metabolism is where the scale problem bites, because existing whole-body models are either too large to integrate over a day with time-varying inputs or too coarse to carry organ-specific regulation. Thermodynamic flux balance analysis — adding thermodynamic feasibility constraints (Ch. 249) to a time-resolved constraint-based formulation — is one route to simulating time-dependent interactions across organs without a full kinetic model.

Physiology-informed digital twins of individual organs (a liver twin for longitudinal simulation of function and early disease progression) occupy the same position: more mechanism than a statistical risk model, less than a whole-cell model, and calibrated against the longitudinal clinical measurements that exist rather than the parameters one would want.

## What the data constrain

*System parameters* — organ volumes, blood flows, tissue composition — are well measured and scalable. They are not the problem.

*Drug parameters measured experimentally* give PBPK models that are genuinely predictive at the clinical stage, which is why regulators accept them there. All four models in the deep-uncertainty study achieved similar fidelity on measured inputs.

*Drug parameters predicted from structure* change the regime entirely. The prediction's coefficient of variation spans seven orders of magnitude across molecules and models, and for a specific and identifiable region of chemical space — protonated, lipophilic bases and zwitterions, about a quarter of real drug datasets — the models disagree with each other on $V_{ss}$ at a concordance of 0.51. No single model is credible across broad virtual screens, and the honest output of such a screen is a rank with a stated instability rather than a predicted exposure.

*Partition coefficients* are the weakest link, and their weakness is structural rather than numerical: the $K_p$ sub-model's handling of ionization and lipid binding determines the answer for exactly the molecules where it matters most.

*Chip-derived parameters* are measured in human cells, which removes the species-extrapolation error, and they predict clearance to within three-fold for most compounds. Distribution is a different matter: it is currently carried by an empirical scaling factor, so a chip-derived $VD_{ss}$ should be read as an interpolation within the calibration set.

*Organ-scale electromechanical parameters* are identified, where they are identified at all, from imaging and from pacing protocols, and the identification is conditional on the ionic model chosen. A cardiac twin's rate-dependent predictions should be reported with the ionic model named, because changing it changes them.
