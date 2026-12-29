# Chapter 576 - Learned Surrogates and Foundation Models for Development

- [Where a surrogate earns its cost](#where-a-surrogate-earns-its-cost)
- [Surrogates for stochastic tissue models](#surrogates-for-stochastic-tissue-models)
- [Operator learning on developmental fields](#operator-learning-on-developmental-fields)
- [Physics-informed losses when the physics is the hypothesis](#physics-informed-losses-when-the-physics-is-the-hypothesis)
- [Models trained on embryo time-lapse](#models-trained-on-embryo-time-lapse)
- [Stereotypy is the confounder](#stereotypy-is-the-confounder)
- [Transfer from simulated physics](#transfer-from-simulated-physics)
- [Cell-state models across developmental time](#cell-state-models-across-developmental-time)
- [Does a pretrained developmental model predict the unseen](#does-a-pretrained-developmental-model-predict-the-unseen)
- [Reporting an evaluation](#reporting-an-evaluation)

Two different objects are called learned models of development. A surrogate is trained on the output of a simulator and stands in for it. A data-trained model is fitted to recordings of embryos or to single-cell atlases and has no simulator behind it. They fail differently. A surrogate can be checked against its simulator at any input, and inherits every error the simulator makes about the embryo. A data-trained model can be checked only against embryos that exist, and most of those are wild type.

Physics-informed networks and neural operators are explained in Ch. 272, surrogate construction and sensitivity in Ch. 267, single-cell foundation models in Ch. 437 and the reckoning over perturbation benchmarks in Ch. 439. The question here is what such models can be trusted to do for an embryo.

## Where a surrogate earns its cost

Building a surrogate costs simulator runs, and one run saved is not a reason to build one. Four uses repay the investment.

- **Inference.** Fitting a stochastic tissue model takes $10^3$ to $10^5$ evaluations (Ch. 583).
- **Sensitivity and uncertainty.** Variance decomposition needs many evaluations near each parameter setting.
- **An inner module.** A diffusion or relaxation solve called at every step of a larger model (Ch. 575).
- **Gradients.** A differentiable approximation to a simulator that has discrete events.

The accounting should include training. If generating the training set costs $N_{\mathrm{train}}$ runs, training costs the equivalent of $C$ runs, and the surrogate is faster by a factor $s$, then it breaks even after

$$
M = \frac{N_{\mathrm{train}} + C}{1 - 1/s}
$$

queries. For large $s$ this is almost exactly the training cost: speed-up beyond a factor of ten hardly changes the decision, and the size of the training set does.

A lower-fidelity run of the same simulator is the competitor to beat. For a vertex model of a proliferating epithelium, Amini et al. (bioRxiv 10.64898/2026.10.29.762786) found that a coarser time step reproduced the summary statistics with a coefficient of determination of at least 0.98 at 2 to 6 per cent of the cost, with no network involved.

## Surrogates for stochastic tissue models

A deterministic network trained by squared error on a stochastic simulator learns the conditional mean, which for a tissue is a blur that no simulation would produce. The target has to be a distribution.

Comlekoglu et al. (arXiv:2505.09630) replaced a cellular Potts model of vascular network formation with a class-conditional diffusion model. The surrogate produces a configuration 20,000 Monte Carlo steps ahead in 20.6 seconds on average, against 447.6 seconds for the simulator, a factor of about 22. The details matter more than the factor.

- Training used 127,500 images from 25 parameter settings on a 5 by 5 grid. The parameters enter as class labels, so the model has nothing to say between grid points, and the authors describe interpolation as an open problem.
- The surrogate ran on four GPUs and the simulator on a CPU node. The authors state that they could not make a hardware-fair comparison.
- Several training configurations collapsed to a few output types. A separate image classifier was needed to detect it and to choose among 25 candidate models.
- Generated samples for some settings did not resemble the simulator's final state at those settings, though they resembled other frames in the training set.

An earlier deterministic network by the same group diverged from the reference phenotype over long horizons, which is why they moved to sampling the end state directly. That choice gives up the trajectory. A surrogate of this kind answers which pattern a parameter setting leads to and cannot say how it got there.

## Operator learning on developmental fields

Neural operators suit tissue flow and morphogen fields, which are smooth, defined on a surface and expressed in few modes. Romeo et al. (eLife, 2021, PMC8871385) showed how few. Cell tracks from zebrafish gastrulation, projected onto vector spherical harmonics, have negligible amplitude at angular degree five and above, and a linear dynamical system on the remaining modes was inferred from the tracks. For *Drosophila* axis elongation, Lefebvre et al. (arXiv:2405.18382) likewise report that a small number of principal components accounts for protein and flow fields, with trajectories that repeat across embryos.

Low dimension makes the learning easy and also explains the main risk. A model can score well by memorizing a few modes and their time course, because every wild-type embryo supplies the same ones.

Three technical points are particular to development.

- **Sharp fields break spectral truncation.** An operator that keeps low frequencies represents a flow well and a gene-expression boundary one cell wide badly. The error is concentrated where the biology is.
- **Domains grow and fold.** A fixed grid needs a map from the current tissue to a reference, and the map is itself a registration with error (Ch. 568).
- **A small field error can cross a threshold.** If the output feeds a switch, a 2 per cent error in concentration near the threshold changes a cell's fate. Accuracy should be scored after the switch as well as before it.

## Physics-informed losses when the physics is the hypothesis

A physics-informed loss penalizes violation of a governing equation, which helps when data are sparse and the equation is known. In an embryo the equation is usually what is in question. Three situations should be kept apart.

1. **Balance laws.** Conservation of mass or cell number with measured sources, and force balance at low Reynolds number, hold regardless of mechanism. Enforcing them is safe.
2. **Constitutive assumptions.** An isotropic viscous tissue, active stress proportional to myosin, linear clearance. Enforcing these builds one hypothesis into the predictor, and the fit cannot then count as support for it.
3. **A complete model.** Penalizing departure from a full reaction-diffusion system gives a solver or a parameter estimator. If the true mechanism has a missing component, the network splits the discrepancy between a poor data fit and biased parameters, and the total loss does not say which.

The useful pattern is a hybrid in which the known part is written down and only a closure is learned (Ch. 271). Lefebvre and colleagues used it. Sparse regression produced continuum equations for myosin and E-cadherin, and a network supplied the instantaneous flow from myosin because the ventral furrow changes the geometry in a way their hydrodynamic equations could not represent. The combined model forecast a developmental trajectory for 30 minutes with errors of roughly 25 per cent or less in each field.

The learned equations also made a prediction that a forecast alone does not. They require an embryo-scale E-cadherin gradient for flow. In *spz* and *Toll* mutants with uniform dorsoventral fate, the myosin gradient is strongly suppressed and there is no significant flow, including in one mutant with uniformly high myosin. The authors caution that sparse regression here has many near-equivalent solutions, so individual terms should be interpreted with care.

## Models trained on embryo time-lapse

Published models trained on recordings do three different jobs.

**Recognition.** EmbryoNet (Čapek et al., Nature Methods, 2023, PMC10250202) classifies zebrafish signalling defects from images. On 98 blinded images it reached 91 per cent accuracy, against 79 per cent for an expert and 53 per cent on average for non-expert teams. This is classification among phenotype classes present in training.

**Staging and tempo.** Learned similarity between images orders embryos in time without hand-chosen landmarks (Toulany et al., Nature Methods, 2023, PMC10703695). EmbryoTempoFormer (Deng et al., bioRxiv 10.64898/2026.03.09.710433) was trained on 98 zebrafish embryos at 28.5°C. On 95 embryos at 25°C it estimated tempo as 0.71 of the nominal rate. The authors treat deviation from nominal time in the colder embryos as a readout and not as an error, and use embryos rather than overlapping clips as the statistical unit.

**Forecasting.** Multicell-Fold (Yang et al., arXiv:2407.07055) uses a graph network over cells and junctions to predict which cell contacts will be lost in the next minute of *Drosophila* gastrulation. It was trained on one embryo and tested on another, with an area under the ROC curve of 0.913 and accuracies of 82.7 per cent for contacts that are lost and 83.4 per cent for contacts that persist. Junction length alone scored 0.511.

The second figure needs its base rate. The test embryo has 41,544 losses among 754,528 contacts, or 5.5 per cent. At those accuracies about 22 per cent of the contacts flagged as about to be lost actually are. The ranking is informative and well above chance; a list of predicted rearrangements would still be mostly wrong. Accuracy fell with the horizon and stayed above 70 per cent at five minutes. With one training and one test embryo, both wild type, the test measures transfer across recordings and not across conditions.

## Stereotypy is the confounder

Wild-type embryos of one species resemble each other closely. That is what makes canonical atlases possible (Ch. 568), and it hands every forecasting model a strong baseline that needs no input: replay the average embryo.

The following example constructs a field with two events, a furrow and a later extension, and trains networks to predict the remaining 50 frames of a movie from its first 10. One network sees 200 wild-type movies. The other sees 200 movies whose tempo ranges from 0.6 to 1.4 times normal. An error of 1 is what predicting each movie's own mean would score.

```python
import jax, jax.numpy as jnp, numpy as np

NX, NT, CTX = 32, 60, 10                    # positions, frames per movie, frames observed
x = np.linspace(0, 1, NX)
rng = np.random.default_rng(0)

def movie(rate=1.0, furrow=1.0):
    """Tissue speed on one axis: a furrow pulse at t=20, then extension at t=35."""
    t = np.arange(NT) * rate * rng.normal(1, 0.03)
    pulse = lambda c, w: np.exp(-0.5 * ((t - c) / w)**2)[:, None]
    a, b = rng.normal(1, 0.05, 2)
    v = furrow * a * pulse(20, 3) * np.exp(-0.5 * ((x - 0.3) / 0.08)**2)
    v = v + b * pulse(35, 6) * np.exp(-0.5 * ((x - 0.7) / 0.15)**2)
    v = v + 0.2 * np.exp(-t / 8)[:, None] * np.sin(np.pi * x)     # early flow, fades with t
    return v + rng.normal(0, 0.01, v.shape)

def net(p, h):
    for W, b in p[:-1]: h = jnp.tanh(h @ W + b)
    return h @ p[-1][0] + p[-1][1]

def train(movies, steps=3000, width=64):
    """Fit observed frames -> all remaining frames with Adam."""
    M = jnp.array(movies)
    X, Y = 5 * M[:, :CTX].reshape(len(M), -1), M[:, CTX:].reshape(len(M), -1)
    sizes = [X.shape[1], width, width, Y.shape[1]]
    p = [(jax.random.normal(k, (i, o)) / np.sqrt(i), jnp.zeros(o)) for k, i, o in
         zip(jax.random.split(jax.random.PRNGKey(0), 3), sizes, sizes[1:])]
    grad = jax.grad(lambda p: jnp.mean((net(p, X) - Y)**2))
    def step(s, i):
        p, m, v = s
        g = grad(p)
        m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        p = jax.tree.map(lambda q, a, b: q - 2e-3 * (1 - i / steps) * a / (1 - 0.9**(i + 1))
                         / (jnp.sqrt(b / (1 - 0.999**(i + 1))) + 1e-8), p, m, v)
        return (p, m, v), None
    zero = jax.tree.map(jnp.zeros_like, p)
    return jax.lax.scan(step, (p, zero, zero), jnp.arange(steps))[0][0]

def error(pred, true):                      # 1 equals predicting the movie's own mean
    return np.sqrt(np.mean((pred - true)**2) / np.var(true))

wild = [movie() for _ in range(200)]
varied = [movie(rate=r) for r in np.linspace(0.6, 1.4, 200)]
atlas = np.mean(wild, 0)[CTX:]
predict = lambda p: (lambda m: np.asarray(net(p, 5 * m[:CTX].ravel())).reshape(-1, NX))
methods = {"last frame held": lambda m: np.repeat(m[CTX - 1:CTX], NT - CTX, 0),
           "wild-type mean movie": lambda m: atlas,
           "network, wild type": predict(train(wild)),
           "network, varied tempo": predict(train(varied))}
tests = {"wild type": {}, "tempo x0.7": dict(rate=0.7), "tempo x1.8": dict(rate=1.8),
         "no furrow": dict(furrow=0.0)}
sets = {k: [movie(**kw) for _ in range(20)] for k, kw in tests.items()}
print(f"{'':22s}" + "".join(f"{k:>12s}" for k in tests))
for name, f in methods.items():
    print(f"{name:22s}" + "".join(
        f"{np.mean([error(f(m), m[CTX:]) for m in s]):12.2f}" for s in sets.values()))
```

```text
                         wild type  tempo x0.7  tempo x1.8   no furrow
last frame held               1.08        1.10        1.28        1.05
wild-type mean movie          0.15        1.30        1.71        0.61
network, wild type            0.14        1.21        2.18        0.61
network, varied tempo         0.37        0.30        4.25        0.67
```

Read by column:

- **Wild type.** The network scores 0.14 and the replayed mean movie 0.15. Without the second row, the first would look like learned dynamics.
- **Tempo 0.7.** The wild-type network is worse than predicting a constant. The one trained on varied tempo scores 0.30, because the fading early flow in the first 10 frames reveals the rate and training taught it to use that cue. The price is a wild-type error of 0.37.
- **Tempo 1.8.** This lies outside the varied training range, and the network that had seen variation is the worst of all. Having learned to respond to tempo, it extrapolates confidently.
- **No furrow.** Every trained model predicts a furrow. The first 10 frames contain no trace of the missing event, so no architecture could do better from these inputs.

The last case separates two kinds of failure. A model may lack the capacity or the training to use the evidence, or the evidence may not be in the input. More data repairs the first. Only a different measurement, such as the genotype or an upstream protein, repairs the second.

## Transfer from simulated physics

Cornelis et al. (arXiv:2610.16236) tested whether a network pretrained on simulated continua helps with embryos. Walrus, a 1.3-billion-parameter model pretrained on 19 simulated systems, was fine-tuned on tissue velocity from 12 wild-type *Drosophila* recordings and evaluated on held-out wild types, on other temperatures, and on three mutants, always after 10 observed frames.

| Test condition | Lowest error (variance-scaled RMSE, first 15 frames) | Comparison |
| --- | --- | --- |
| Wild type, 3 embryos | Fourier operator with 1.1 million parameters, trained from scratch | Walrus trained from scratch matched or slightly beat its pretrained version |
| 27°C, 3 embryos | Fourier operator 0.62 | probabilistic Walrus 0.63; ordering not meaningful, by the authors' account |
| 17°C, 2 embryos | probabilistic Walrus 0.71 | Fourier operator 0.72, with a larger gap in the spectral error |
| *twist*, 6 embryos | probabilistic Walrus 0.99 | Fourier operator 1.22 |
| *spätzle*, 4 embryos | probabilistic Walrus 1.11 | Fourier operator 1.47 |

In distribution, pretraining bought nothing. Under shift the ranking reversed, and the authors conclude that the pretrained representation is decisive for the two stronger mutants. The absolute values qualify that. A scaled error near 1 means no better than the mean of the field being predicted, so in the strongest mutants the best model is the least wrong and not yet right. In the mutant tests Walrus trained from scratch scored 1.11 and 1.17 against the deterministic pretrained model's 1.04 and 1.18, so part of the advantage belongs to the probabilistic fine-tuning stage, and the authors list that as a question to resolve. Both leading models underestimated peak speed at the two shifted temperatures by about 40 per cent. The paper calls its own conclusions preliminary.

What the experiment establishes is a design worth copying: a small model trained from scratch, a non-learned mean field, several degrees of shift, and embryos counted as the unit.

## Cell-state models across developmental time

The other branch learns from single-cell atlases. Generative models are trained to carry the population at one stage to the next, usually with cells paired between stages by optimal transport, because no cell is observed twice.

Devo (He et al., bioRxiv 10.64898/2026.12.13.773672) is the most extensively tested of these. It was trained on 1.76 million cells from zebrafish, mouse and human embryos, with six mouse and five zebrafish stages held out. Its advantage grows with the number of steps: applied to its own output over as many as 18 successive transitions, it retains most of its one-step accuracy while the compared methods lose it. The authors are equally specific about the limits.

- For a single transition its advantage over a linear or copy-the-source baseline was small.
- Steered towards a cell type withheld from training, it reached the right branch and did not resolve sister fates within it.
- The effect of a gene never disrupted in training was predicted no better than by the average effect of the training knockouts.
- At a morphogen dose absent from training it was less accurate than copying the response measured at the neighbouring dose.
- Initializing from the embryo-trained model gave no improvement for organoids and at most small gains on a zebrafish knockout atlas.

Two further points bear on interpretation. The interpolated stages lie between stages the model saw, which is an easier problem than extrapolating beyond the last. And accurate population forecasts do not imply correct ancestry: scTimeBench found that methods predicting held-out expression well mostly recovered lineage no better than a correlation baseline (Ch. 571).

Outside development the same pattern has been measured more systematically. EL-PERTURB (Tiwari et al., bioRxiv 10.64898/2026.10.16.759604) assigned whole clusters of similar transcriptional responses to either training or test, and tested 20 perturbation models in human cells under that split and a random one. Scores fell under the clustered split, by more than 40 per cent for several models, and architectural complexity gave no reliable protection. Single-cell foundation-model embeddings underperformed curated gene annotations.

## Does a pretrained developmental model predict the unseen

The evidence so far depends on what unseen means.

| Kind of novelty | State of the evidence |
| --- | --- |
| Another wild-type embryo | Predicted well, and nearly as well by an average embryo |
| A stage between training stages | Predicted, with modest gains over linear interpolation per step |
| A change of tempo | Partly predicted; direction right, magnitude underestimated |
| A new combination of known signals | Predicted in one morphogen screen, better than adding single effects only where the factors interact |
| An event removed by mutation | Error close to that of a constant prediction |
| A gene never perturbed in training | Not better than the average perturbation |
| A cell type never seen | Lineage branch recovered, identity not resolved |

The boundary follows the training distribution, as in the synthetic example. Models interpolate along axes that training varied and fail along axes it held fixed. Embryo atlases mostly vary time. Genotype, dose, temperature and geometry are held near one value, so those are the axes along which a pretrained model has least to offer and an experimenter has most to ask.

This is an argument about data before it is one about architecture. Perturbation screens in whole embryos (Ch. 570) and mechanistic simulations across parameters no embryo occupies are the two sources of such variation. Simulated variation brings its own condition: a surrogate generalizes over the simulator's parameter space, and whether a mutant lies in that space at all is a question about the mechanism (Ch. 577).

## Reporting an evaluation

A claim of generalization in development can be assessed from a short list.

- **Null models.** The average embryo aligned by stage, the last frame held, linear interpolation between stages, and the mean perturbation effect.
- **Unit of replication.** Embryos held out whole. Frames, clips or cells from one embryo in both training and test leak its identity (Ch. 14).
- **Named shift.** Which variable differs between training and test, whether its value lies inside or outside the training range, and what in the input reveals it.
- **Timing scored apart from pattern.** A correct sequence at the wrong rate and a wrong sequence give similar frame-wise errors and mean different things.
- **Calibration.** A probabilistic model should widen its predictions when the embryo is unlike training. A narrow wrong answer costs more than an abstention.
- **Accuracy of the simulator.** For a surrogate, the error against the simulator and the error of the simulator against the embryo should be reported separately.
