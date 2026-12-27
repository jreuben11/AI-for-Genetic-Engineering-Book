# Chapter 301 - Quantitative Systems Pharmacology

- [The scope ladder](#the-scope-ladder)
- [The target engagement chain](#the-target-engagement-chain)
- [Calibrating against clinical data](#calibrating-against-clinical-data)
- [Identifiability, not size, is the constraint](#identifiability-not-size-is-the-constraint)
- [Where QSP sits in drug development](#where-qsp-sits-in-drug-development)

Population pharmacokinetics describes what the body does to a drug with compartments that are fitted, not identified: a two-compartment model with first-order elimination has no claim to anatomical reality and does not need one, because its purpose is to interpolate exposure within the range of doses studied. Quantitative systems pharmacology (QSP) replaces those compartments with state variables that stand for real quantities — receptor occupancy, pathway flux, cell counts, cytokine concentrations — so that the model can be asked questions outside the range of doses studied. The entire difference between the two, and every strength and failure that follows, comes from that substitution.

## The scope ladder

A QSP model is built by choosing where to stop at each end. At the pharmacokinetic end, the options run from a one-compartment model through a physiologically based (PBPK) structure with perfusion-limited tissue compartments and measured organ volumes and blood flows (Ch. 291 for that structure, Ch. 408 for its use in drug development). At the pharmacodynamic end, from a direct effect on a single biomarker through a signalling cascade, a cell-population model, and a tissue-level description.

The choice is made by what the model has to predict. A model that must extrapolate to a population whose organ function differs — paediatrics, renal impairment, pregnancy — needs PBPK, because those differences enter as measurable physiological parameters. A model that must extrapolate across doses needs an explicit target-binding layer, because saturation of target binding is what makes exposure–response nonlinear. A model that must extrapolate from one indication to another needs the pathway, because that is what the two indications share. Adding a layer the question does not require adds parameters that the data cannot identify (Ch. 253), and the model becomes less reliable, not more detailed.

## The target engagement chain

The organizing structure of nearly every QSP model is a chain: dose → plasma exposure → tissue exposure → target occupancy → proximal pharmacodynamic marker → distal biomarker → clinical endpoint. Each arrow is a separate sub-model, calibrated against a different dataset, and each has its own failure.

Target-mediated drug disposition (TMDD) is the canonical module for a biologic: drug binds target, the complex is internalized, and because the target is present at concentrations comparable to the drug, binding is itself a clearance route. The resulting nonlinearity in exposure with dose is the single most important reason PK/PD models for antibodies cannot be purely empirical.

```python
import jax.numpy as jnp
import diffrax


def tmdd_biomarker(t, y, args):
    """TMDD with a downstream signalling and biomarker layer.

    States: L free drug (nM), R free target (nM), P drug-target complex (nM),
            S proximal pathway output (fraction of baseline),
            B distal biomarker (assay units).

    The chain is explicit so each arrow can be checked against its own data:
    L against PK samples, P or 1 - R/R0 against an occupancy assay, S against
    a pharmacodynamic readout, B against the trial's biomarker endpoint.
    """
    L, R, P, S, B = y
    p = args
    dL = -p["kel"] * L - p["kon"] * L * R + p["koff"] * P
    dR = p["ksyn"] - p["kdeg"] * R - p["kon"] * L * R + p["koff"] * P
    dP = p["kon"] * L * R - (p["koff"] + p["kint"]) * P

    occupancy = P / (P + R + 1e-12)
    drive = 1.0 - p["emax"] * occupancy / (p["ec50_occ"] + occupancy)
    dS = p["ks"] * (drive - S)
    dB = p["kb_in"] * S - p["kb_out"] * B
    return jnp.array([dL, dR, dP, dS, dB])


def simulate(params, dose_nM, t_eval, max_steps=100_000):
    """Stiff solver with a tight tolerance: kon for a therapeutic antibody is
    ~1e5-1e6 /M/s while kdeg is ~1/day, so binding equilibrates many orders of
    magnitude faster than turnover and an explicit solver will not converge.
    """
    R0 = params["ksyn"] / params["kdeg"]
    y0 = jnp.array([dose_nM, R0, 0.0, 1.0, params["kb_in"] / params["kb_out"]])
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(tmdd_biomarker),
        diffrax.Kvaerno5(),
        t0=float(t_eval[0]), t1=float(t_eval[-1]), dt0=1e-4, y0=y0, args=params,
        stepsize_controller=diffrax.PIDController(rtol=1e-8, atol=1e-10),
        saveat=diffrax.SaveAt(ts=t_eval), max_steps=max_steps,
    )
    return sol.ys
```

## Calibrating against clinical data

The decisive practical fact about QSP calibration is that the data are aggregate. A published trial reports arm means with standard deviations or confidence intervals at scheduled visits, responder fractions at a threshold, and sometimes a Kaplan–Meier curve; individual patient trajectories are rarely available outside the sponsor. A QSP model is therefore fitted to summary statistics of a population, not to subjects, which means the objective compares simulated distributions to reported moments and quantiles.

```python
import jax
import jax.numpy as jnp


def aggregate_objective(params, cohort_params, dose_nM, t_obs,
                        obs_mean, obs_sd, obs_responder_frac, threshold,
                        state_index=4):
    """Fit a QSP model to published summary statistics.

    cohort_params: (n_subjects, n_varying) sampled subject-level deviations,
                   held fixed across optimizer steps so the objective is
                   deterministic; resampling them every step turns the loss
                   into a stochastic estimate and the optimizer stalls.
    obs_responder_frac: fraction below `threshold` at each visit, which
                   constrains the tails that means and SDs leave free.
    """
    varying = params.get("varying", ())
    base = {k: v for k, v in params.items() if k != "varying"}

    def one(subject):
        p = dict(base)
        for i, k in enumerate(varying):
            p[k] = base[k] * jnp.exp(subject[i])
        return simulate(p, dose_nM, t_obs)[:, state_index]

    traj = jax.vmap(one)(cohort_params)            # (n_subjects, n_times)
    sim_mean = traj.mean(axis=0)
    sim_sd = traj.std(axis=0)
    sim_resp = (traj < threshold).mean(axis=0)

    # weight each term by its reported precision; an unweighted sum lets the
    # mean term dominate and the model reproduces the average while getting
    # the spread, and therefore every responder prediction, wrong
    w_mean = 1.0 / jnp.maximum(obs_sd, 1e-6) ** 2
    return (jnp.sum(w_mean * (sim_mean - obs_mean) ** 2)
            + jnp.sum(((sim_sd - obs_sd) / jnp.maximum(obs_sd, 1e-6)) ** 2)
            + 10.0 * jnp.sum((sim_resp - obs_responder_frac) ** 2))
```

Two properties of this objective are worth stating. Matching means and standard deviations does not constrain the shape of the distribution, so a model can reproduce both and still predict the wrong responder fraction — which is the quantity a dose decision turns on. And a model calibrated to a trial's summary statistics has been fitted to that trial; reproducing it afterwards is not validation (Ch. 283). The categories that count as prediction are the ones set out there: a dose arm held out, a population not fitted, an emergent relation, or a characteristic failure.

Parameters that cannot be estimated from clinical data are taken from literature — in-vitro binding constants, receptor expression from tissue proteomics, turnover rates from tracer studies — frequently measured in a different species, tissue or condition. Recording the provenance of every parameter (Ch. 278) is what makes a QSP model auditable, and its absence is the usual reason a published model cannot be assessed.

## Identifiability, not size, is the constraint

A QSP model of moderate scope has tens to hundreds of parameters and a handful of informative observations per arm. The parameter space is therefore not identified, and the model is *sloppy* in the technical sense (Ch. 283): a few stiff parameter combinations govern the predictions while most combinations can vary over orders of magnitude without detectable effect on the fitted outputs. Robust prediction within the stiff subspace coexists with no constraint at all on the mechanisms encoded by the rest, so a good fit supports claims about the stiff combinations and nothing else. The operational response is the one from Ch. 283: compute the sensitivity spectrum, identify the stiff directions, report which parameters carry weight in them, and restrict mechanistic claims accordingly. Profile likelihood (Ch. 253) gives the per-parameter version of the same check.

## Where QSP sits in drug development

QSP is not speculative; it is a routine part of regulatory interaction, and the size and shape of its use are documented. Bai, Liu, Zhao, Wang, Xiong, Truong, Earp, Yang, Liu, Zhu and Burckart (*CPT Pharmacometrics Syst. Pharmacol.* 13:2102–2110, 2024) counted 367 QSP submissions to the FDA through December 2023, more than 80 of them in 2023 alone. Oncology accounts for half (28% solid tumours, 22% haematologic malignancies), followed by endocrine at 9% and infectious disease at 8%. Submissions cluster in early development — 65% in phases I and II, 18% in phase III, 17% at NDA/BLA or post-approval supplement, under 1% preclinical. Two thirds (66.8%) address effectiveness questions, principally dose finding, dose ranging, dose selection and regimen optimization; 33.2% address safety, split between drug-induced liver injury (48%), cytokine release syndrome risk (34%) and other issues including bone density (19%).

That distribution is the honest summary of what QSP is for. It is an instrument for choosing a dose and a schedule to take into a trial, and for arguing that a population or regimen need not be studied separately; it is not, in current practice, a source of confirmatory evidence about efficacy. The regimen questions it answers well — a loading dose, a dosing interval, a step-up schedule to limit cytokine release — are exactly those where the mechanism is a binding and turnover process that a model can represent and that empirical interpolation cannot extrapolate.

Tooling follows the same split. SimBiology and the Open Systems Pharmacology suite (PK-Sim for PBPK, MoBi for the mechanistic layer) dominate submitted work, with SBML (Ch. 268) as the interchange format. Research work increasingly runs in Julia's SciML stack or JAX with diffrax, where adjoint sensitivities and GPU-parallel cohort simulation make virtual-population generation (Ch. 302) and surrogate construction (Ch. 305) tractable, at the cost of leaving the file formats and audit trails that regulatory submission expects.
