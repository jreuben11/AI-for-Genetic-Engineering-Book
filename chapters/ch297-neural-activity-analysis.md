# Chapter 297 - Neural Activity Analysis

- [Extracting sources from calcium movies](#extracting-sources-from-calcium-movies)
- [Spike inference and its ceiling](#spike-inference-and-its-ceiling)
- [Spike sorting](#spike-sorting)
- [Population geometry and latent dynamics](#population-geometry-and-latent-dynamics)

Wiring (Ch. 295, Ch. 296) constrains function but does not determine it. Activity measurements supply the other half, and each modality imposes its own inference problem before any neuroscience can be done: calcium imaging gives a slow, nonlinear, spatially mixed proxy for spiking, and extracellular electrophysiology gives a superposition of waveforms from unknown numbers of unknown cells. Both are solved by pipelines whose errors are systematic rather than random, and both pass their errors to the population analyses downstream.

## Extracting sources from calcium movies

A two-photon movie is a sequence of frames in which each neuron appears as a spatial footprint whose brightness tracks intracellular calcium. Three problems are entangled: the tissue moves, footprints overlap, and the surrounding neuropil contributes a large correlated background.

Motion correction runs first, by rigid or piecewise-rigid registration to a reference image; non-rigid correction is necessary at depth and over long sessions, and residual motion that correlates with behaviour produces activity that correlates with behaviour.

Source extraction is a matrix factorization. **CNMF** (Pnevmatikakis, Soudry, Gao, Machado, Merel, Pfau, Reardon, Mu, Lacefield, Yang, Ahrens, Bruno, Jessell, Peterka, Yuste and Paninski, *Neuron* 89:285–299, 2016) writes the movie as `Y ≈ AC + B`, with `A` a matrix of nonnegative spatial footprints, `C` the per-source temporal traces and `B` a low-rank background, and adds the constraint that each row of `C` is the output of an autoregressive calcium model driven by nonnegative spikes. The spike-sparsity constraint is what breaks the factorization degeneracy; without it, the footprints are not identifiable. **CaImAn** (Giovannucci, Friedrich, Gunn, Kalfon, Brown, Koay, Taxidis, Najafi, Gauthier, Zhou, Khakh, Tank, Chklovskii and Pnevmatikakis, *eLife* 8:e38173, 2019) provides a scalable implementation with patch-wise parallelism and online variants. **Suite2p** (Pachitariu, Stringer, Dipoppa, Schröder, Rossi, Dalgleish, Carandini and Harris) instead detects sources by iterative extraction from correlation maps and estimates a neuropil contribution per ROI, which it subtracts with a fixed coefficient — a choice that is simpler and more robust than fitting the background jointly, at the cost of systematically over- or under-correcting ROIs whose neuropil weight departs from the assumed value.

Overlap is the failure that matters. Two somata sharing pixels produce traces that cross-contaminate, and the contamination is strongest exactly when the neurons are nearby and co-active — the case where a correlation measurement is most interesting. Reported pairwise correlations between neighbouring neurons should be treated as upper bounds unless demixing was validated.

## Spike inference and its ceiling

Given a trace, the generative model is an autoregressive filter driven by a nonnegative spike train: `c_t = γ₁ c_{t−1} + γ₂ c_{t−2} + s_t`, observed as `y_t = c_t + ε_t`. Deconvolution recovers `s` by solving a nonnegative least-squares problem with an ℓ₁ penalty, and **OASIS** (Friedrich, Zhou and Paninski, *PLoS Comput. Biol.* 13:e1005423, 2017) solves the AR(1) case exactly in a single pass using pool-adjacent-violators.

```python
import numpy as np


def oasis_ar1(y, gamma, lam=0.0):
    """Exact AR(1) nonnegative deconvolution (OASIS).

    Solves  min_c ||y - c||^2 + lam * sum_t s_t   s.t.  s_t = c_t - gamma*c_{t-1} >= 0
    by maintaining pools of time points whose calcium values are forced onto
    a single exponential, merging adjacent pools whenever the constraint is
    violated. One forward pass; each point is merged at most once.

    y:     (T,) baseline-subtracted fluorescence.
    gamma: AR(1) decay per frame, exp(-dt / tau_decay).
    lam:   sparsity weight on inferred spikes.
    """
    y = np.asarray(y, float)
    T = y.size
    # pool = [v, w, t, l]: value v/w, start t, length l
    pools = []
    for t in range(T):
        yt = y[t] - lam * (1.0 - gamma if t < T - 1 else 1.0)
        pools.append([yt, 1.0, t, 1])
        while len(pools) > 1:
            prev, cur = pools[-2], pools[-1]
            if prev[0] / prev[1] * gamma ** prev[3] <= cur[0] / cur[1]:
                break
            g_l = gamma ** prev[3]
            prev[0] += cur[0] * g_l
            prev[1] += cur[1] * g_l * g_l
            prev[3] += cur[3]
            pools.pop()

    c = np.zeros(T)
    for v, w, t0, l in pools:
        val = max(v / w, 0.0)
        for j in range(l):
            c[t0 + j] = val * gamma ** j
    s = np.empty(T)
    s[0] = 0.0
    s[1:] = c[1:] - gamma * c[:-1]
    return c, np.maximum(s, 0.0)


def ar_coefficients(tau_rise_s, tau_decay_s, frame_rate_hz):
    """AR(2) coefficients from indicator kinetics; AR(1) sets tau_rise to 0."""
    dt = 1.0 / frame_rate_hz
    d = np.exp(-dt / tau_decay_s)
    r = np.exp(-dt / tau_rise_s) if tau_rise_s > 0 else 0.0
    return (d + r, -d * r) if r else (d,)
```

Model-based deconvolution has a structural weakness: its best-fit parameters depend on the noise level of the recording, so a model tuned on one dataset is mis-tuned on another, and several widely used implementations do not accept the noise level as an input at all. **CASCADE** (Rupprecht, Carta, Hoffmann, Echizen, Blot, Kwan, Dan, Hofer, Kitamura, Helmchen and Friedrich, *Nat. Neurosci.* 24:1324–1337, 2021) replaces the model with supervised regression, trained on a ground-truth database of 27 datasets, 298 neurons, 8 indicators, 9 brain regions, 2 species, ~38 hours of recording and 495,077 spikes, in which the training traces are resampled to match the frame rate and noise level of the target recording before training. That noise matching, rather than the architecture, is the method. It gave higher correlation with ground truth than OASIS, Jewell–Witten, Peeling and MLSpike for most neurons (p < 10<sup>−10</sup> against each), though the authors are explicit that absolute error is a poor discriminator between methods because variability across neurons is high.

The ceiling is stated plainly in the same work: noise in all available ground-truth datasets was too high to allow reliable single-spike detection, and the trained network systematically underestimates isolated spikes. Any analysis that depends on single-spike timing from calcium imaging is measuring the deconvolution's prior as much as the neuron.

## Spike sorting

A Neuropixels 1.0 probe has 384 simultaneously recorded sites at 20 µm vertical spacing with a 40 µm repeat period, so each spike appears on several channels with a geometry-dependent waveform. Sorting assigns spikes to units. The difficulties are drift (tissue moves relative to the probe over minutes to hours, changing every waveform), collisions (near-simultaneous spikes superpose), and waveform non-stationarity within a unit (bursting narrows and attenuates successive spikes).

**Kilosort4** (Pachitariu, Sridhar, Pennington and Stringer, *Nat. Methods* 21:914–921, 2024) separates detection from clustering. Template matching with matching pursuit detects spikes and subtracts each detected spike's contribution, which is what lets overlapping spikes be resolved; templates are used only for detection and subtraction, never as final units. Clustering then builds a nearest-neighbour graph over the resulting features and optimizes modularity, starting from 200 k-means++ seeds and deliberately oversplitting, then walking a merge tree with two criteria: bimodality of the projection onto a regression axis separating the candidate clusters, and whether the merged cross-correlogram shows a refractory period. Refractory-period violation is the only near-ground-truth signal available in an unlabelled recording, and using it as a merge criterion is the single most important design decision in the field. Drift is estimated in advance in 2-second bins and corrected by linear interpolation on demand.

In hybrid simulations without drift, every Kilosort version after the first outperformed the other tested sorters on a 1 − FP − FN score, with Kilosort4 best; in full simulations all algorithms performed similarly, with Kilosort4 again best. The drift condition separates them: IronClust recovered roughly 50% of units against 80–90% for Kilosort4. False-positive unit counts were comparable across sorters at 50–100 units. The authors list the regimes where drift correction cannot work: tetrodes and other geometries without a well-defined spatial layout, single-electrode arrays such as Utah arrays, and vertical spacing above 40 µm. Drift faster than the 2-second estimation bin is not captured. Multi-day chronic recordings were not tested.

The practical consequence is that unit yield is sorter-dependent and the units that differ are the low-amplitude, drifting ones. A result that depends on the number of units, or on a population that includes marginal units, should be reproduced with a second sorter before it is reported.

## Population geometry and latent dynamics

Population recordings are analysed by reducing many spike trains to a low-dimensional trajectory. PCA on trial-averaged rates is the baseline and is often adequate for characterizing condition-dependent structure. **GPFA** (Yu, Cunningham, Santhanam, Ryu, Shenoy and Sahani, *J. Neurophysiol.* 102:614–635, 2009) extracts smooth single-trial trajectories by placing Gaussian-process priors on latent time courses and fitting the latent dimensionality and smoothing jointly rather than binning and smoothing by hand. **dPCA** decomposes variance into components aligned with task variables, and **jPCA** finds planes in which trajectories rotate, which is a targeted test rather than a general description.

Latent dynamical models go further: they posit that the population state evolves under learned dynamics and that spikes are a noisy observation of it. **LFADS** (Pandarinath, O'Shea, Collins, Jozefowicz, Stavisky, Kao, Trautmann, Kaufman, Ryu, Hochberg, Henderson, Shenoy, Abbott and Sussillo, *Nat. Methods* 15:805–815, 2018) is a sequential autoencoder: a bidirectional encoder infers a distribution over the initial state of a generator RNN and over a stream of time-varying inferred inputs, the generator produces a latent trajectory, and an affine map plus exponential nonlinearity produces Poisson firing rates. The inferred-input channel is what allows the model to represent activity not predictable from the dynamics, and it is also where the model can hide its failures: a sufficiently expressive input stream can reconstruct any observation without the dynamics explaining anything.

```python
import jax
import jax.numpy as jnp
import optax
from flax import linen as nn


class PoissonLDS(nn.Module):
    """Amortized variational inference for a Poisson latent dynamical system.

    Encoder (bidirectional GRU) -> q(z_0); linear latent dynamics; Poisson
    readout. This is LFADS without the inferred-input stream, which is the
    configuration to fit first: if it reconstructs the data, the inputs are
    not carrying the explanation.
    """
    n_latent: int
    n_neurons: int
    n_hidden: int = 64

    @nn.compact
    def __call__(self, spikes, key, n_steps):
        # spikes: (batch, T, n_neurons) binned counts
        fwd = nn.RNN(nn.GRUCell(features=self.n_hidden))(spikes)
        bwd = nn.RNN(nn.GRUCell(features=self.n_hidden), reverse=True)(spikes)
        h = jnp.concatenate([fwd[:, -1], bwd[:, 0]], axis=-1)

        mu = nn.Dense(self.n_latent)(h)
        logvar = nn.Dense(self.n_latent)(h)
        z0 = mu + jnp.exp(0.5 * logvar) * jax.random.normal(key, mu.shape)

        A = self.param("A", nn.initializers.orthogonal(), (self.n_latent, self.n_latent))
        def step(z, _):
            z = z @ A.T
            return z, z
        _, zs = jax.lax.scan(step, z0, None, length=n_steps)
        zs = jnp.swapaxes(zs, 0, 1)                       # (batch, T, n_latent)

        log_rate = nn.Dense(self.n_neurons)(zs)
        return log_rate, mu, logvar


def elbo(log_rate, mu, logvar, spikes, bin_s):
    """Poisson log-likelihood minus KL to a standard normal prior on z_0."""
    rate = jnp.exp(log_rate) * bin_s
    ll = jnp.sum(spikes * jnp.log(rate + 1e-8) - rate)
    kl = -0.5 * jnp.sum(1.0 + logvar - mu**2 - jnp.exp(logvar))
    return ll - kl


def fit(model, params, spikes, bin_s, key, steps=2000, lr=1e-3):
    opt = optax.adam(lr)
    state = opt.init(params)

    @jax.jit
    def update(params, state, key):
        def loss_fn(p):
            log_rate, mu, logvar = model.apply(p, spikes, key, spikes.shape[1])
            return -elbo(log_rate, mu, logvar, spikes, bin_s) / spikes.shape[0]
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = opt.update(grads, state)
        return optax.apply_updates(params, updates), state, loss

    for _ in range(steps):
        key, sub = jax.random.split(key)
        params, state, loss = update(params, state, sub)
    return params, float(loss)
```

**CEBRA** (Schneider, Lee and Mathis, *Nature* 617:360–368, 2023) takes a different route: rather than a generative model, it learns an embedding by contrastive learning with positive pairs defined by behavioural (Ch. 551, Ch. 552) or temporal proximity, which makes the resulting latent space explicitly conditioned on the variable of interest and allows joint embedding of calcium and electrophysiological recordings of the same behaviour.

The common failure across all of these is identifiability. A latent model fitted to spikes is not identified up to more than an affine transformation even in the linear-Gaussian case, and nonlinear models are worse; different random seeds can produce latents that support different verbal descriptions of the same data. Smoothing is the second trap: any method that imposes temporal smoothness will produce smooth trajectories whether or not the population has them, and apparent rotational or attractor structure can be induced by the prior. The checks that discriminate are: fit the simplest dynamics that reconstruct held-out neurons and only add capacity when it improves held-out likelihood; verify that latents are stable across seeds and across held-out neuron subsets; and test whether the claimed structure survives trial shuffling that destroys the hypothesized relation while preserving single-neuron statistics. Benchmarks for this exist — the Neural Latents Benchmark evaluates models on held-out neuron prediction rather than on reconstruction of the neurons used to fit — and co-smoothing on held-out neurons is the metric to report.
