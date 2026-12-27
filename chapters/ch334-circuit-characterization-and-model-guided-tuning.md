# Chapter 334 - Circuit Characterization and Model-Guided Tuning

- [The problem stated precisely](#the-problem-stated-precisely)
- [Parameterizing a circuit model from part data](#parameterizing-a-circuit-model-from-part-data)
- [Fitting the composition error](#fitting-the-composition-error)
- [Model-guided tuning](#model-guided-tuning)
- [Combinatorial screening as the alternative](#combinatorial-screening-as-the-alternative)
- [Massively parallel dynamic measurement](#massively-parallel-dynamic-measurement)
- [The honest statement of the residual](#the-honest-statement-of-the-residual)

## The problem stated precisely

A part library gives, for each gate $i$, a measured transfer function $f_i$ with parameters fitted in isolation. A compiler predicts a circuit's behaviour as the composition of those functions (Ch. 310). The measured circuit differs. The question this chapter addresses is what is measurable that would close the gap, and what the residual gap is after everything measurable has been measured.

The gap decomposes into terms that are individually identifiable:

$$\log y_{\text{measured}} - \log y_{\text{predicted}} = \underbrace{\Delta_{\text{ctx}}}_{\text{sequence context}} + \underbrace{\Delta_{\text{res}}}_{\text{resource competition}} + \underbrace{\Delta_{\text{retro}}}_{\text{retroactivity}} + \underbrace{\Delta_{\text{growth}}}_{\text{growth feedback}} + \underbrace{\Delta_{\text{host}}}_{\text{host/condition}} + \varepsilon$$

Each term has a diagnostic experiment that isolates it, and the experiments are cheap relative to a redesign.

| Term | Isolating experiment | Signature |
|---|---|---|
| $\Delta_{\text{ctx}}$ | permute part order on the construct, holding composition fixed | output depends on permutation |
| $\Delta_{\text{res}}$ | co-express a calibrated reporter and measure its suppression | permutation-invariant, scales with total expression |
| $\Delta_{\text{retro}}$ | vary downstream operator copy number at fixed upstream driver | threshold shift with fan-out |
| $\Delta_{\text{growth}}$ | repeat at several externally set growth rates | behaviour is a function of ($u$, $\mu$) not $u$ alone |
| $\Delta_{\text{host}}$ | same construct, second strain or medium | shape change versus level shift (Ch. 312) |

Order dependence is the cleanest of these because it distinguishes two terms that otherwise look alike: resource competition is permutation-invariant and sequence context is not. Cello does not model gate ordering, so any order-dependent component is outside what a user constraints file can express, and the only remedy is insulation at the construct level (Ch. 311).

## Parameterizing a circuit model from part data

The starting point is the composition model with its known deficiencies, fitted to part data:

```python
import numpy as np
from scipy.optimize import curve_fit, least_squares

def hill(x, ymin, ymax, K, n):
    return ymin + (ymax - ymin) / (1.0 + (x / K) ** n)

def fit_gate(input_rpu, output_rpu, output_sd=None):
    """Fit a gate transfer function in log space with uncertainty."""
    x, y = np.asarray(input_rpu, float), np.asarray(output_rpu, float)
    sigma = np.asarray(output_sd, float) if output_sd is not None else None

    def model_log(xv, log_ymin, log_ymax, log_K, n):
        return np.log(hill(xv, np.exp(log_ymin), np.exp(log_ymax),
                           np.exp(log_K), n))

    p0 = [np.log(max(y.min(), 1e-4)), np.log(y.max()),
          np.log(np.median(x)), 2.0]
    w = None if sigma is None else sigma / y          # log-space weights
    popt, pcov = curve_fit(model_log, x, np.log(y), p0=p0, sigma=w,
                           absolute_sigma=sigma is not None, maxfev=20000)
    perr = np.sqrt(np.diag(pcov))
    params = dict(ymin=float(np.exp(popt[0])), ymax=float(np.exp(popt[1])),
                  K=float(np.exp(popt[2])), n=float(popt[3]))
    rel_err = dict(ymin=float(perr[0]), ymax=float(perr[1]),
                   K=float(perr[2]), n=float(perr[3] / popt[3]))
    # Identifiability: K is unidentifiable if the data do not span it
    spanned = x.min() < params["K"] < x.max()
    return params, dict(log_param_sd=rel_err, K_spanned_by_data=spanned,
                        dynamic_range=params["ymax"] / params["ymin"])
```

`K_spanned_by_data` is the check most often skipped. A gate characterized over an input range that does not bracket its threshold has an extrapolated $K$, and the extrapolation error propagates into every circuit that uses it. A library whose gates were all characterized against the same sensor sweep will systematically have this problem for the strongest and weakest gates, whose thresholds lie outside the sweep.

## Fitting the composition error

With per-gate parameters in hand, the circuit-level discrepancy can be fitted as a small number of composition parameters shared across circuits — which is what turns a one-off calibration into a predictive correction.

```python
def resource_corrected_prediction(gate_params, netlist, input_levels,
                                  resource_weights, J_host, out_node):
    """Predict circuit output with an isocost resource correction.

    resource_weights[g] is gate g's translational demand per unit of its
    transcriptional activity; J_host is endogenous demand. Both are fitted,
    not taken from the datasheet.
    """
    def activity(assign_state):
        return assign_state

    def solve(input_state):
        act = dict(input_state)
        order = [n for n in netlist if netlist[n][0] != "input"]
        for _ in range(200):                       # damped fixed point
            demand = J_host + sum(
                resource_weights[g] * act.get(g, 0.0) for g in order)
            share = 1.0 / (1.0 + demand)
            new = dict(act)
            for node in order:
                ntype, fanin = netlist[node]
                tot = sum(new.get(f, act.get(f, 0.0)) for f in fanin)
                raw = (tot if ntype == "output"
                       else hill(tot, **gate_params[node]))
                new[node] = 0.5 * act.get(node, raw) + 0.5 * raw * share * (1 + J_host)
            act = new
        return act[out_node]

    return {s: solve(s) for s in input_levels}

def fit_composition_params(circuits, gate_params, measurements,
                           n_gates_total):
    """Fit shared resource weights and host demand across several circuits.

    circuits     : list of (netlist, input_levels, out_node)
    measurements : list of dict input_state -> measured output (RPU)
    """
    gate_names = sorted(gate_params)

    def residual(theta):
        J_host = np.exp(theta[0])
        w = {g: np.exp(v) for g, v in zip(gate_names, theta[1:])}
        res = []
        for (netlist, levels, out), meas in zip(circuits, measurements):
            pred = resource_corrected_prediction(gate_params, netlist, levels,
                                                 w, J_host, out)
            for state, m in meas.items():
                res.append(np.log(max(pred[state], 1e-12)) - np.log(max(m, 1e-12)))
        return np.array(res)

    theta0 = np.concatenate([[np.log(1.0)], np.zeros(len(gate_names))])
    sol = least_squares(residual, theta0, method="trf", max_nfev=4000)
    rmse_before = None
    return dict(J_host=float(np.exp(sol.x[0])),
                weights={g: float(np.exp(v)) for g, v in zip(gate_names, sol.x[1:])},
                residual_rmse=float(np.sqrt(np.mean(sol.fun ** 2))),
                n_residuals=len(sol.fun), n_params=len(sol.x))
```

Two cautions about this procedure. With one circuit and many gates it is unidentifiable — the number of fitted weights approaches the number of measurements — so it requires several circuits sharing gates, which is exactly what a library-based design flow produces. And the fitted "resource weight" absorbs any effect that scales with a gate's expression, including growth feedback and non-specific toxicity, so it is a lumped correction rather than a measurement of ribosome demand. Reporting `n_residuals` against `n_params` is the honest disclosure.

## Model-guided tuning

Once a corrected model fits, it is used in one of two ways.

**Re-selection.** Re-run the compiler's assignment search (Ch. 310) with the corrected model in place of the naive composition, then rebuild. This works when the library has slack — more gates than the netlist needs — and fails when the assignment was already forced.

**Parameter tuning on the built circuit.** Change RBS strength, copy number or operator affinity at specific positions to shift the implicated thresholds, guided by sensitivity analysis:

```python
def threshold_sensitivity(gate_params, netlist, input_levels, out_node,
                          weights, J_host, rel_step=0.1):
    """Which gate's K most changes the circuit's logic score?"""
    def score(params):
        pred = resource_corrected_prediction(params, netlist, input_levels,
                                             weights, J_host, out_node)
        on = [v for s, v in pred.items() if s[-1]]
        off = [v for s, v in pred.items() if not s[-1]]
        return min(on) / max(off) if on and off else 0.0

    base = score(gate_params)
    out = {}
    for g in gate_params:
        for p in ("K", "ymax", "n"):
            bumped = {k: dict(v) for k, v in gate_params.items()}
            bumped[g][p] *= (1 + rel_step)
            out[(g, p)] = (score(bumped) - base) / (base * rel_step)
    return base, dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))
```

The ranked sensitivities tell the experimenter which single change is worth making, which matters because each change is a build-and-measure cycle. In practice the top entry is almost always a $K$ rather than a $y_{\max}$, because signal mismatch dominates dynamic-range loss in circuits that fail quantitatively rather than qualitatively.

## Combinatorial screening as the alternative

Where the model does not converge, the reliable route is to replace prediction with enumeration: build the combinatorial set of part variants at each position and select by measurement. Acoustic liquid handling makes hundreds of Golden Gate assemblies per plate affordable (Ch. 317), and sequencing-based or cytometry-based pooled readouts make the measurement affordable. This is not a failure of engineering discipline; it is the correct response to a situation where the predictive model's residual exceeds the variation between library members.

The decision rule between the two:

| Condition | Approach |
|---|---|
| Residual < the separation between adjacent library members | model-guided re-selection |
| Residual ≈ or > that separation | combinatorial screening |
| Qualitative failure (wrong logic, oscillation, toxicity) | diagnose first (Ch. 314); neither approach helps until the cause is known |

## Massively parallel dynamic measurement

The measurement programme that would close the quantitative gap is being built: massively parallel measurement of single-cell dynamics across circuit designs and environmental conditions, so that the dependence of dynamics on genetic design and on environment is mapped rather than inferred (bioRxiv 10.64898/2026.10.11.758309). The same logic applies at the part level, where host-aware identification of intrinsic biopart parameters from combinatorial libraries aims at parameters that remain valid across genetic and physiological contexts (bioRxiv 10.64898/2026.01.21.700808) — which is precisely the property a datasheet needs and currently lacks. Automatic feedback control during characterization, holding the host state fixed while the part is measured, addresses the same problem from the instrumentation side (bioRxiv 10.1101/2025.04.01.646303).

What these share is a reframing: the parameter that belongs in a library is not the one measured in a standard condition, but the one that is invariant across conditions, with the condition dependence factored out into a host model. A datasheet of that form would let a compiler predict composite behaviour, and no current library has one.

## The honest statement of the residual

For combinational logic in a curated library and a characterized host, the published evidence is that the truth table is usually right and the quantitative response is not. Nielsen et al. measured 412 output states across 60 circuits with 92% matching prediction (Ch. 310), which is the best-documented figure of its kind and describes a specific library, a specific host and a single time point.

For dynamics, no equivalent figure exists, and the reason is instructive: dynamic behaviour depends on parameters (delay, degradation, maturation, growth) that part datasheets do not carry, so there is no prediction to compare a measurement against. The repressilator's redesign (Ch. 330) is the clearest illustration — the interventions that fixed it were reporter placement, protease load and a decoy operator array, none of which appears in the circuit's design diagram, and its final ~14-generation period held across temperatures and into stationary phase only after those changes.

The composition problem is therefore not one problem. For static logic it is a quantitative calibration problem with a measurable residual. For dynamics it is a missing-parameter problem, and the parameters are missing because nobody has agreed on which ones a part should be shipped with. Ch. 361 takes up what follows from that.
