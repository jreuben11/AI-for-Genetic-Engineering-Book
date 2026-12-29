# Chapter 577 - Comparing Model to Embryo

- [What a comparison is for](#what-a-comparison-is-for)
- [The null is embryo-to-embryo variation](#the-null-is-embryo-to-embryo-variation)
- [Choosing statistics that discriminate](#choosing-statistics-that-discriminate)
- [Worked example: same mean, two mechanisms](#worked-example-same-mean-two-mechanisms)
- [Distances for shape and pattern](#distances-for-shape-and-pattern)
  - [Topological summaries](#topological-summaries)
- [Combining experiments](#combining-experiments)
- [Posterior predictive checks](#posterior-predictive-checks)
- [Sensitivity analysis as part of the comparison](#sensitivity-analysis-as-part-of-the-comparison)
- [Falsification by perturbation](#falsification-by-perturbation)
- [The model tuned to one embryo](#the-model-tuned-to-one-embryo)
- [Reporting a comparison](#reporting-a-comparison)

A simulated embryo and an imaged one are never identical, and neither are two imaged ones. Comparison therefore needs three choices made in advance: what to measure on both, how to turn the measurements into a distance, and how large a distance is ordinary between embryos of the same genotype. Leaving any of the three implicit makes a claim of agreement impossible to evaluate.

Parameter inference, identifiability and simulation-based methods for developmental models are the subject of Ch. 583, general practice for large models of Ch. 283, and shape spaces of Ch. 519 and 520. This chapter is about the comparison itself and what it can establish.

## What a comparison is for

Three questions are often answered with one plot.

1. **Is the model adequate?** Could this embryo have come from this model, at any parameters?
2. **What are the parameters?** Given that the model is adequate, which settings are compatible with the data?
3. **Is this mechanism right rather than that one?** Do the data favour it over a named alternative?

An overlay of simulation on image answers none of them. It shows that one parameter setting reproduces one set of features, which an incorrect model with enough freedom can also do. The gap-gene system is the standard caution: circuits fitted to the same expression data gave different dynamical accounts of the same boundary (Ch. 571).

The distinction affects the choice of statistic. A statistic that is good for estimation varies with the parameters. A statistic that is good for discrimination behaves differently under the competing mechanisms whatever their parameters are.

## The null is embryo-to-embryo variation

A distance has no meaning until it is compared with the distance between two wild-type embryos. For observations $y_1, \dots, y_n$ and simulations $s_1, \dots, s_m$ with a distance $d$, report

$$
R = \frac{\operatorname{median}_{i,j}\, d(s_i, y_j)}{\operatorname{median}_{i<j}\, d(y_i, y_j)}.
$$

$R$ near 1 means the simulation is as close to an embryo as embryos are to each other, on that measure. Values well below 1 are a warning and not a success: a model closer to the data than the data are to themselves has usually been fitted to one specimen or to the average of all of them.

The average is a particular hazard. A mean embryo built by registration (Ch. 568) is smoother than any individual, and a deterministic simulation compared with it is rewarded for lacking variability. If the model is stochastic, its spread is a prediction and should be compared with the spread between embryos. If it is deterministic, variability has to enter through measured differences in size, timing or dose, or the comparison is limited to means.

Three sources inflate the denominator without being biological: staging error, registration error and segmentation error. Staging can dominate during fast movements, because a few minutes of misalignment looks like a difference in shape. Aligning simulation and embryo by a landmark event is legitimate if the same rule is applied to both and the fitted time offset is reported as a parameter.

## Choosing statistics that discriminate

Kursawe et al. (Journal of Theoretical Biology, 2018; preprint 10.1101/194712) tested the usual choices directly. They generated synthetic epithelia from a vertex model with known parameters, then tried to recover the two mechanical parameters from each of 13 candidate statistics.

- From one tissue of about 500 cells, no statistic gave a reliable estimate, including the distribution of polygon classes that such models are commonly judged by.
- Averaged over ten tissues, mean area by polygon class and the polygon distribution came close to the truth. Scalars such as mean perimeter or mean elongation still left a long ridge of equivalent parameters.
- Laser recoil and correlations between neighbours did no better than static cell shapes.
- The best result combined area by polygon class with mean elongation, two quantities available from a still image.

Two conclusions generalize. Replication mattered as much as the choice of statistic. And the statistics a field habitually reports were not chosen for their power to constrain a model, so their power should be tested before a real embryo is used. The test is cheap: simulate from known parameters, infer them, and see which statistics recover them.

For mechanism, the corresponding test is to simulate from each candidate and ask whether the statistic separates the results. A few classes tend to be more informative than the static mean pattern:

| Statistic | What it separates |
| --- | --- |
| Covariation with embryo size | Scaling from non-scaling positional mechanisms |
| Variance and its spatial profile | Averaging, feedback and noise sources |
| Order and timing of events | Networks with the same end state |
| Correlation between neighbours | Lateral signalling from global gradients |
| Response to a graded perturbation | Position in parameter space, hence decay lengths and thresholds |

## Worked example: same mean, two mechanisms

A boundary forms where an exponential gradient crosses a threshold. In one mechanism the decay length is fixed. In the other it is proportional to embryo length. Both place the mean boundary at 47 per cent of the length for suitable parameters. The program below generates synthetic embryos from the second mechanism, runs approximate Bayesian computation with both mechanisms equally likely beforehand, and reports how well each set of statistics recovers the mechanism and the decay length, whose true value is 20.

```python
import numpy as np

rng = np.random.default_rng(0)
N_SIM, KEEP = 60_000, 600

def embryos(scales, lam, logA, sigma, n, dose=1.0):
    """Boundary where an exponential gradient crosses a threshold, in n embryos.
    scales=False: fixed decay length. scales=True: decay length follows embryo length."""
    L = rng.normal(100, 5, (len(lam), n))
    decay = lam[:, None] * np.where(scales[:, None], L / 100, 1.0)
    x = decay * (logA[:, None] + np.log(dose)) + rng.normal(0, 1, L.shape) * sigma[:, None]
    return L, x

def summaries(wild, doubled):
    L, x = wild
    dL, dx = L - L.mean(1, keepdims=True), x - x.mean(1, keepdims=True)
    slope = (dL * dx).sum(1) / (dL**2).sum(1)
    mean, spread = x.mean(1), x.std(1)
    shift = doubled[1].mean(1) - mean
    return {"mean position": [mean], "mean, spread": [mean, spread],
            "mean, spread, slope on length": [mean, spread, slope],
            "mean, spread, shift at 2x dose": [mean, spread, shift]}

def draw(size):
    return (rng.random(size) < 0.5, rng.uniform(10, 30, size),
            rng.uniform(1, 5, size), rng.uniform(0.5, 4, size))

def study(n, trials=40):
    truth = (np.ones(trials, bool), np.full(trials, 20.0),
             np.full(trials, 2.35), np.full(trials, 1.5))
    obs = summaries(embryos(*truth, n), embryos(*truth, n, dose=2))
    prior = draw(N_SIM)
    sim = summaries(embryos(*prior, n), embryos(*prior, n, dose=2))
    p_check = []
    for name in sim:
        S, O = np.array(sim[name]), np.array(obs[name])
        scale = np.median(np.abs(S - np.median(S, 1, keepdims=True)), 1)[:, None]
        out = []
        for t in range(trials):
            d = (((S - O[:, t:t + 1]) / scale)**2).sum(0)
            k = np.argpartition(d, KEEP)[:KEEP]
            out.append((prior[0][k].mean(), *np.percentile(prior[1][k], [5, 95])))
            if name == "mean, spread":           # fitted without the slope, checked on it
                fixed = k[~prior[0][k]]
                slope = sim["mean, spread, slope on length"][2]
                p_check.append((slope[fixed] >=
                                obs["mean, spread, slope on length"][2][t]).mean())
        p, lo, hi = np.mean(out, 0)
        print(f"{n:3d} embryos  {name:31s} P(true mechanism) {p:.2f}   "
              f"decay length 90% interval {lo:4.1f} to {hi:4.1f}")
    print(f"{n:3d} embryos  fixed-decay model checked on slope: "
          f"tail probability {np.median(p_check):.3f}")

for n in (5, 20, 80):
    study(n)
```

```text
  5 embryos  mean position                   P(true mechanism) 0.50   decay length 90% interval 10.6 to 28.1
  5 embryos  mean, spread                    P(true mechanism) 0.53   decay length 90% interval 10.6 to 28.1
  5 embryos  mean, spread, slope on length   P(true mechanism) 0.80   decay length 90% interval 10.7 to 28.2
  5 embryos  mean, spread, shift at 2x dose  P(true mechanism) 0.54   decay length 90% interval 14.8 to 24.6
  5 embryos  fixed-decay model checked on slope: tail probability 0.079
 20 embryos  mean position                   P(true mechanism) 0.49   decay length 90% interval 10.6 to 28.2
 20 embryos  mean, spread                    P(true mechanism) 0.57   decay length 90% interval 10.6 to 28.4
 20 embryos  mean, spread, slope on length   P(true mechanism) 0.99   decay length 90% interval 10.6 to 28.5
 20 embryos  mean, spread, shift at 2x dose  P(true mechanism) 0.56   decay length 90% interval 17.0 to 22.9
 20 embryos  fixed-decay model checked on slope: tail probability 0.000
 80 embryos  mean position                   P(true mechanism) 0.49   decay length 90% interval 10.7 to 28.5
 80 embryos  mean, spread                    P(true mechanism) 0.64   decay length 90% interval 10.7 to 28.5
 80 embryos  mean, spread, slope on length   P(true mechanism) 1.00   decay length 90% interval 10.7 to 28.7
 80 embryos  mean, spread, shift at 2x dose  P(true mechanism) 0.60   decay length 90% interval 17.9 to 22.0
 80 embryos  fixed-decay model checked on slope: tail probability 0.000
```

Four things can be read from the output.

- **More embryos do not rescue a poor statistic.** With the mean position alone, the probability of the true mechanism stays at the prior value of one half for 5, 20 and 80 embryos.
- **The informative statistic was already in the data.** The slope of position on embryo length identifies the mechanism with 20 wild-type embryos. No perturbation was needed, only a record of each embryo's length.
- **Estimation and discrimination use different evidence.** The slope says nothing about the decay length, whose interval remains as wide as the prior. Doubling the dose narrows it from about 11 to 28 down to 17 to 23 at 20 embryos, and says almost nothing about the mechanism.
- **A wrong model can fit and be caught.** The fixed-decay model reproduces the mean and spread. Asked to predict the slope, which it was not fitted to, it gives the observed value essentially never at 20 embryos. At five embryos the tail probability is 0.079, so the same check would not be decisive.

With one embryo the slope is undefined. A model fitted to a single embryo cannot be tested in this way, however many cells were segmented in it.

## Distances for shape and pattern

Once a representation is chosen, the distance follows from what should count as the same.

| Object | Distance | Ignores | Watch for |
| --- | --- | --- | --- |
| Landmarked shape | Procrustes distance (Ch. 515) | position, rotation, scale | landmarks that do not exist in the simulation |
| Surface or volume | Hausdorff or mean surface distance; volume overlap | nothing unless registered | overlap is dominated by the bulk and insensitive to thin folds |
| Expression profile along an axis | difference in boundary position and width | amplitude, if normalized | point-wise error, which penalizes a small shift as heavily as a missing stripe |
| Population of cell states or shapes | Wasserstein or energy distance | cell identity | correct proportions in the wrong places |
| Flow field | normalized residual, compared by region | nothing | a correct pattern with a fitted amplitude |
| Texture, spots, networks | topological summaries | exact position | features that differ in scale but not in topology |

Point-wise error deserves the emphasis. Two fields with the same stripe displaced by one stripe width score worse than a field with no stripe. A squared-error objective therefore prefers a blurred average to a sharp pattern slightly out of register, and a model optimized on it drifts towards blur.

### Topological summaries

Persistent homology records connected components and loops as a scale parameter grows, and suits patterns whose number and connectivity matter more than their exact position. McGuirl et al. (PNAS, 2020, PMC7071871) applied it to an agent-based model of zebrafish stripes. Across 1,000 simulated wild types, 87.5 per cent had unbroken interstripes, close to the 89 of 100 previously scored by eye, and a manual check of 200 outputs found every break detected with one false positive. The same measures ranked mutant patterns by number, roundness and spacing of spots, features that had been described only qualitatively.

Topology complements conventional measures and does not replace them. In a study selecting among three models of blood-vessel sprouting, McDonald et al. (arXiv:2504.15442) let random forests choose from 1,108 candidate statistics. Topological ones predominated, the selected sets were mixed, and the correct model was identified in every test case. All of those cases were synthetic. Application to organoid shape, including the parameter combinations that remain confounded in a single image, is described in Ch. 578.

## Combining experiments

A single condition rarely constrains a model of development, and mutants are the usual second source. Liu and Volkening (arXiv:2605.18685) measured how much they add, using their stripe model's own output as ground truth. Matching the final wild-type pattern identified one of two parameters of black-cell differentiation and left the other spread over a broad range. No single condition and time point constrained both. Four objectives together, drawn from wild type and mutants, did. For two parameters of cell movement they used 29.

They then treated the rules themselves as unknown, searched more than 80 candidates for how one cell type switches between forms, and found a simpler rule consistent with all the data. The published rule was sufficient and not necessary. The authors present this as a demonstration on simulated data and not as a biological claim. A single hand-tuned rule set gives no indication of whether such alternatives exist.

Two practical issues follow.

- **Weights.** Summing distances over experiments needs relative weights, and the posterior depends on them. Dividing each distance by its embryo-to-embryo value gives a defensible default. The sensitivity of conclusions to the weights should be shown.
- **Conflict.** If no parameter setting satisfies all conditions, that is the most informative outcome available. Down-weighting the condition that does not fit hides it.

## Posterior predictive checks

A posterior is conditional on the model being right and gives no warning when it is not. Inference on a misspecified model can return a narrow, wrong answer (Ch. 269). The check is to simulate from the posterior and compare features that were not used in fitting.

1. Divide the measurements before fitting. Reserve some features, some time points and whole conditions.
2. Draw parameters from the posterior, not only the best fit, and simulate replicate embryos with the same staging, sampling and segmentation losses as the real data.
3. For each reserved feature, locate the observed value in the simulated distribution.
4. Report the features that fall in the tails, and say what kind of missing process would move them.

Reusing the fitted features makes the check nearly vacuous, since a flexible model has been adjusted to pass it. The choice of reserved features should be where the mechanism is at risk. A model of tissue flow fitted to velocity can be checked on cell shape and neighbour exchange, and a model of fate proportions on the spatial correlation of fates.

A useful intermediate result is the discrepancy that survives across the whole posterior. In the *C. elegans* ingression model described in Ch. 575, cell movement is reproduced and the embryo-wide rotational flow is not, and the authors trace the gap to excessive local friction in the cell contacts. A stated, located failure of that kind says more about where to look next than a lower total error.

## Sensitivity analysis as part of the comparison

Sensitivity analysis asks which parameters move which outputs (methods in Ch. 267). For comparison with embryos it has three uses.

- **Finding statistics.** An output that no parameter moves cannot inform any of them. One that every parameter moves alike will produce a ridge.
- **Finding the experiment.** The most useful perturbation is one to which the predictions of two fitted models are sensitive in different directions.
- **Exposing fine tuning.** If agreement holds only in a thin region, small biological variation would push embryos out of it. Embryos do vary, so a model that needs parameters set to one per cent predicts more abnormal embryos than are seen. Robustness is itself a statistic to compare.

Local sensitivities at the best fit are misleading in developmental models, because outputs such as the number of segments change in steps. A parameter may have no local effect and sit beside a threshold. Global sampling over the plausible range is needed, and the numerical settings of Ch. 575, time step, exchange interval and grid, belong in the sampled set.

## Falsification by perturbation

Perturbations test a model where fitting cannot reach, because they move the embryo along directions in which wild types do not vary. A good test has three properties: the prediction was made without refitting, competing models predict different outcomes, and the magnitude is predicted and not only the sign.

**A parameter that would have to be impossible.** Boehm and colleagues allowed any spatial pattern of isotropic growth to explain limb-bud elongation. The shape could be fitted, and only with a distal growth rate many times higher than the rate measured (Ch. 574). The model was rejected by an independent measurement of its fitted parameter and not by its fit.

**A condition that shifts parameters differentially.** Čapek et al. (bioRxiv 10.64898/2026.10.06.757014) raised medaka embryos between 18 and 33°C. A simple source, diffusion and clearance model with published zebrafish parameters did not hold threshold positions across that range. The embryos kept close to 25 per cent mesendodermal cells at every temperature. Direct measurement then showed clearance rising about 2.6-fold per 10°C with diffusion unchanged, which would shorten the steady gradient about 2.4-fold. The authors replaced the model with one that includes tissue growth and transport, in which production, clearance and growth speed up together. At a single temperature the first model would have appeared adequate. Their time courses of the endogenous gradient rest on two to four embryos per temperature, and the second model has not had the same kind of test applied to it.

**A learned law tested outside its training set.** The equations inferred from wild-type *Drosophila* axis elongation required a gradient of E-cadherin, and mutants without one failed to flow (Ch. 576).

A failed prediction needs interpretation. The perturbation may not have done what was assumed, since knockdown is partial, drugs have second targets and genetic compensation occurs (Ch. 570). The remedy is to measure the immediate effect of the perturbation, for example the altered gradient, and give the model that measurement as input.

## The model tuned to one embryo

One failure recurs and has a recognizable history. A model is built with plausible terms. Parameters are adjusted by hand until the simulation looks like the reference movie. A term is added when it does not. The final figure places the two side by side, and mutants are reproduced afterwards by changing one parameter in the direction the genotype suggests.

Each step is reasonable, and together they leave nothing at risk. The signs are easy to list.

- One embryo, or one averaged embryo, is the source of the initial condition, the parameters and the comparison.
- The number of free choices, including terms tried and dropped, is not reported.
- Agreement is judged by eye or by a statistic chosen after the simulation was seen.
- Mutants are described as reproduced when they were fitted, or when only the sign was compared.
- No discrepancy is reported.
- Alternatives considered are weaker versions of the preferred model.

The countermeasures cost little beside the simulation itself. Hold out embryos and not only frames. Fix the statistics and the acceptance range before the final fit. Fit the strongest rival with equal effort and the same data. State one observation that would lead to abandoning the model.

## Reporting a comparison

| Item | Minimum |
| --- | --- |
| Embryos | number used for initial conditions, for fitting and for testing, with overlaps stated |
| Alignment | staging rule, registration, and any fitted offsets |
| Statistics | list, reason for each, and evidence from synthetic data that they constrain the parameters |
| Distance | definition, and its value between wild-type embryos |
| Fit | region or posterior, not only a best setting |
| Alternatives | at least one rival mechanism fitted to the same data |
| Check | features and conditions withheld, with the result for each |
| Failures | features the model does not reproduce |
