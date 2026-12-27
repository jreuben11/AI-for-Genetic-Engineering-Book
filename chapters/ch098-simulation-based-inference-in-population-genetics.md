# Chapter 98 - Simulation-Based Inference in Population Genetics

- [The simulator is the prior](#the-simulator-is-the-prior)
- [ABC and the summary-statistic bottleneck](#abc-and-the-summary-statistic-bottleneck)
- [Neural posterior, likelihood and ratio estimation](#neural-posterior-likelihood-and-ratio-estimation)
- [Architectures encode assumptions about what is informative](#architectures-encode-assumptions-about-what-is-informative)
- [Amortisation and its cost model](#amortisation-and-its-cost-model)
- [Coalescence time as translation](#coalescence-time-as-translation)
- [Calibration is the only check that is cheap, and it is not enough](#calibration-is-the-only-check-that-is-cheap-and-it-is-not-enough)
- [Model misspecification](#model-misspecification)
- [The reality gap in population genomics, enumerated](#the-reality-gap-in-population-genomics-enumerated)
- [GHIST, and what a tournament can measure](#ghist-and-what-a-tournament-can-measure)

The likelihood of a whole-genome sample under a demographic model is an integral over every ancestral recombination graph compatible with the data, and that integral has no tractable form. Every classical method named in Ch. 97 escapes this by restricting what it looks at: PSMC and its descendants impose the sequentially Markovian approximation on the genealogy, which buys an HMM likelihood at the cost of a model class that stops extending once structure, selection or many samples enter; dadi, moments, fastsimcoal2 and momi2 compress to the site-frequency spectrum, which is a sufficient statistic for nothing involving linkage. Simulating from the same model is cheap and exact. Simulation-based inference (SBI) is the family of methods that treat the simulator as an implicit likelihood — one that can be sampled but not evaluated — and recover a posterior from samples alone.

The asymmetry is the whole story. `p(x | θ)` cannot be computed; `x ∼ p(· | θ)` costs seconds. Everything downstream is a question of how to convert a stream of `(θ, x)` pairs into an answer about one observed `x_obs`, and how to know when that answer is wrong.

## The simulator is the prior

In SBI the generative model is not a mathematical object written down and then approximated; it is a program, and its assumptions are whatever the program does, including the ones nobody chose. Three programs dominate population genetics.

**msprime** simulates backward in time under the coalescent with recombination, generating only the genealogy of the sample rather than the whole population, and is exact under its model rather than approximate (Baumdicker et al., *Genetics* 220:iyab229, 2022). It handles arbitrary piecewise population-size histories, splits, admixture pulses and continuous migration, discrete-site mutation models, and genetic maps. It cannot handle selection beyond narrow special cases. Output is a succinct tree sequence, from which summaries are computed without ever writing a VCF.

```python
import msprime
import numpy as np


def simulate_bottleneck(theta, seq_len=int(1e6), mu=1.29e-8, r=1.25e-8,
                        n_diploid=25, seed=None):
    """theta = (N_current, N_ancestral, T_bottleneck in generations)."""
    n_cur, n_anc, t_bn = theta
    dem = msprime.Demography()
    dem.add_population(name="pop", initial_size=float(n_cur))
    dem.add_population_parameters_change(time=float(t_bn), population="pop",
                                         initial_size=float(n_anc))
    ts = msprime.sim_ancestry(samples={"pop": n_diploid}, demography=dem,
                              sequence_length=seq_len, recombination_rate=r,
                              random_seed=seed)
    return msprime.sim_mutations(ts, rate=mu, random_seed=seed)


def sfs_ld_features(ts, edges=None, n_pairs=20_000, seed=0):
    """49 unfolded SFS bins + mean r^2 in 19 log-spaced distance bins."""
    if edges is None:
        edges = np.logspace(2, np.log10(ts.sequence_length), 20)
    afs = ts.allele_frequency_spectrum(polarised=True, span_normalise=False)[1:-1]
    afs = afs / max(afs.sum(), 1.0)

    G = ts.genotype_matrix().astype(np.float64)        # (sites, haplotypes), 0/1
    pos = ts.sites_position
    rng = np.random.default_rng(seed)
    i = rng.integers(0, G.shape[0], n_pairs)
    j = rng.integers(0, G.shape[0], n_pairs)
    gi, gj = G[i], G[j]
    gi = gi - gi.mean(1, keepdims=True)
    gj = gj - gj.mean(1, keepdims=True)
    den = (gi ** 2).sum(1) * (gj ** 2).sum(1)
    r2 = np.where(den > 0, (gi * gj).sum(1) ** 2 / np.maximum(den, 1e-300), 0.0)
    which = np.digitize(np.abs(pos[i] - pos[j]), edges) - 1
    ld = np.array([r2[which == b].mean() if np.any(which == b) else 0.0
                   for b in range(len(edges) - 1)])
    return np.concatenate([afs, ld])


ts = simulate_bottleneck((10_000, 40_000, 2_000), seed=1)
print(sfs_ld_features(ts).shape)      # (68,)
```

The 68-dimensional SFS-plus-LD vector is exactly the feature set Min et al. use for whole-genome-scale neural inference where end-to-end learning from genotypes will not fit in memory (bioRxiv 10.64898/2025.12.01.691638).

**SLiM** simulates forward in time under a Wright–Fisher or non-Wright–Fisher model with arbitrary fitness functions, arbitrary life history, spatial structure and multiple interacting species (Haller and Messer, *Am. Nat.* 201:E127, 2023). Selection of any form is expressible. The cost is that it tracks every individual in the population, so runtime scales with population size and with the length of the burn-in needed to reach equilibrium — on the order of 10*N*<sub>e</sub> generations. Tree-sequence recording bridges the two engines: SLiM records the genealogy as it goes, and the result is a tree sequence msprime can read (Haller, Galloway, Kelleher, Messer and Ralph, *Mol. Ecol. Resour.* 19:552, 2019).

```text
// bgs.slim — background selection from deleterious exonic mutations
initialize() {
    initializeTreeSeq();
    defineConstant("MU", 1.29e-8);
    initializeMutationRate(MU * 0.7);                 // nonsynonymous fraction only
    initializeMutationType("m2", 0.5, "g", -0.0294, 0.184);   // gamma DFE on s
    initializeGenomicElementType("g1", m2, 1.0);
    for (i in 0:99)                                  // 1.5 kb exon every 100 kb
        initializeGenomicElement(g1, i * 100000, i * 100000 + 1499);
    initializeRecombinationRate(1e-8);
}
1 early() { sim.addSubpop("p1", 10000); }
20000 late() { sim.treeSeqOutput("bgs.trees"); }
```

Only selected mutations are generated forward; neutral variation is added afterwards, because placing neutral mutations on a recorded genealogy is equivalent and vastly cheaper than tracking them through 20,000 generations. **Recapitation** completes the parts of the genealogy that had not coalesced when the forward run started, using the coalescent:

```python
import msprime
import numpy as np
import pyslim
import tskit

ts = tskit.load("bgs.trees")
rts = pyslim.recapitate(ts, ancestral_Ne=10_000, recombination_rate=1e-8,
                        random_seed=3)

alive = pyslim.individuals_alive_at(rts, 0)
rng = np.random.default_rng(0)
keep = rng.choice(alive, size=25, replace=False)
nodes = np.concatenate([rts.individual(i).nodes for i in keep])
rts = rts.simplify(nodes, keep_input_roots=True)

# Neutral mutations on the completed genealogy. Exonic sites take only the
# neutral complement of MU, so a RateMap is required rather than a scalar rate
# when the exon annotation is dense.
sts = msprime.sim_mutations(rts, rate=1.29e-8 * 0.3, keep=True,
                            model=msprime.SLiMMutationModel(type=0),
                            random_seed=4)
```

Recapitation substitutes a neutral coalescent burn-in for a forward one. It does not substitute for a burn-in *with* selection: if the deleterious load is supposed to be at mutation–selection–drift balance when the recorded period begins, that equilibrium has to be reached forward, and there is no shortcut. Training sets that recapitate a short selected run are quietly sampling a non-equilibrium load.

**stdpopsim** is a curated catalogue of species, each with a genome description, published genetic maps, published demographic models, distributions of fitness effects and functional annotations, behind one interface over both engines (Adrion et al., *eLife* 9:e54967, 2020; Lauterbur et al., *eLife* 12:RP84874, 2023; Gower et al., *Mol. Biol. Evol.* 42:msaf236, 2025). Version 0.3.0 comprises 27 species, 35 demographic models, 38 genetic maps, 12 DFEs and 8 annotation objects (Gower et al. 2025). Selection models route to SLiM; msprime's own selection support is too limited to use.

```python
import stdpopsim

species = stdpopsim.get_species("HomSap")
contig = species.get_contig("chr22", genetic_map="HapMapII_GRCh37")
annot = species.get_annotations("ensembl_havana_104_exons")
contig.add_dfe(intervals=annot.get_chromosome_annotations("chr22"),
               DFE=species.get_dfe("Gamma_K17"))

model = species.get_demographic_model("OutOfAfrica_3G09")
engine = stdpopsim.get_engine("slim")
ts = engine.simulate(model, contig, samples={"YRI": 0, "CEU": 25, "CHB": 0},
                     slim_scaling_factor=10, slim_burn_in=10)
```

```bash
stdpopsim -e slim --slim-scaling-factor 10 HomSap -c chr22 \
    -d OutOfAfrica_3G09 -g HapMapII_GRCh37 \
    --dfe Gamma_K17 --dfe-annotation ensembl_havana_104_exons \
    -o ooa_chr22.trees YRI:0 CEU:25 CHB:0
```

`slim_scaling_factor` divides population sizes and multiplies rates and selection coefficients to hold the scaled parameters invariant, which is what makes whole-chromosome forward simulation feasible; it degrades when selection is strong enough that *N*<sub>e</sub>*s* products stop controlling the dynamics.

Standardising the catalogue fixes a specific failure: hand-coded demographic models are error-prone, and published models had been reimplemented with real bugs (Ragsdale, Nelson, Gravel and Kelleher, *Am. J. Hum. Genet.* 107:583, 2020). A curated, tested, version-pinned model is reproducible across groups and comparable across papers. It does not fix realism. A catalogue entry is a point estimate from one paper, with no uncertainty attached, for one population of one species; using it as the training distribution converts that paper's assumptions into the prior. Standardisation makes the misspecification shared rather than absent.

## ABC and the summary-statistic bottleneck

Rejection ABC draws `θ ∼ p(θ)`, simulates `x ∼ p(· | θ)`, reduces both simulated and observed data to summaries `s(x)`, and keeps `θ` when `ρ(s(x), s(x_obs)) < ε`. The retained draws approximate the posterior, exactly in the limit `ε → 0` with sufficient summaries, and never otherwise.

Two problems follow. The tolerance `ε` is a bias–variance knob with no good setting: small `ε` gives a posterior close to the target but accepts almost nothing, so Monte Carlo error dominates; large `ε` gives many draws from the wrong distribution. Regression adjustment — fitting a local linear or neural regression of `θ` on `s` within the accepted set and shifting the draws to `s(x_obs)` — partially decouples the two, allowing a larger `ε` at the cost of the regression's own assumptions (Beaumont, Zhang and Balding, *Genetics* 162:2025, 2002). The second problem is dimensional: acceptance probability falls exponentially in `dim(s)`, so summaries must be few, and few summaries are not sufficient. Quelin, Austerlitz and Jay instead feed 3,024 summaries to tree ensembles and an MLP, which handle correlated and redundant features without a rejection step, and report that all three machine-learning estimators beat every ABC variant they tried on the same 10,000 simulations (bioRxiv 10.1101/2025.04.07.647546).

ABC remains the most-used SBI method in the field and current tooling is still built around it. `demografr` wires slendr model definitions, tskit summary statistics computed in memory, parallel simulation and the `abc` R package into one script, with custom msprime or SLiM scripts accepted as engines (Petr, Pötzsch and Racimo, bioRxiv 10.64898/2025.12.18.694482). `abcneuralnet` replaces the regression step with Bayesian neural networks — concrete dropout, Gaussian MC dropout, deep ensembles and a TabNet–ABC hybrid — and adds conformalised prediction intervals and twelve feature-attribution methods (Brazier, bioRxiv 10.64898/2026.10.17.759821).

## Neural posterior, likelihood and ratio estimation

Three targets can be learned from the same stream of joint samples (Dax, Heimel and Louppe, arXiv:2607.21702).

**NPE** fits `q_φ(θ | x) ≈ p(θ | x)` directly, usually a conditional normalizing flow. The training objective is the forward KL divergence marginalised over observations, which reduces to maximum likelihood on joint samples:

```
L(φ) = −(1/N) Σ_i log q_φ(θ_i | x_i),    θ_i ∼ p(θ),  x_i ∼ p(· | θ_i)
```

The step that surprises people is that no posterior samples are needed. Each joint draw `(θ_i, x_i)` *is* one sample from `p(θ | x_i)` — the only one available for that `x_i` — and the deficiency is made up by the number of distinct `x_i`, with the network interpolating between them (Dax, Heimel and Louppe). This also explains NPE's characteristic overfitting failure, which is unlike ordinary supervised overfitting: because each `x_i` appears once, memorisation collapses the predicted posterior to a point mass even on the training observations themselves.

**NLE** fits `q_φ(x | θ) ≈ p(x | θ)`, then plugs the surrogate likelihood into MCMC. **NRE** trains a classifier to separate joint samples `(θ, x) ∼ p(θ, x)` from shuffled ones `(θ, x) ∼ p(θ)p(x)`; the Bayes-optimal classifier recovers the likelihood-to-evidence ratio

```
r(x | θ) = p(x | θ)/p(x) = p(θ | x)/p(θ) = f*(θ, x)/(1 − f*(θ, x))
```

so the classifier's logit is `log r`, and the posterior is `p(θ) r(x | θ)` up to normalisation.

The trade-offs are concrete. NPE is fully amortised — a forward pass and a flow inversion give posterior samples in milliseconds, with no MCMC — but it learns the posterior relative to the training prior. Min et al. show both failure directions: an overly wide prior on recombination rate converged to the same posterior as the true prior, just needing more simulations, whereas a prior with the right support but a mode at the centre trained faster and produced systematically too-narrow intervals. NLE and NRE give a reusable likelihood or ratio that can be recombined with any prior and multiplied across independent loci, but need inference at test time. NRE's classifier has no invertibility constraint, so it accepts any architecture.

Sequential variants (SNPE, SNLE, SNRE) replace the prior in round *n* with the previous round's posterior estimate at `x_obs`, concentrating simulations where they matter for that one observation. SNPE needs importance weights to recover the intended prior and those weights can have high variance. The trade is amortisation for simulation efficiency, and it is a bad trade whenever inference will be repeated — across windows, loci, populations or species.

A conditional affine-coupling flow for NPE, in JAX, with no `sbi` wrapper:

```python
import jax
import jax.numpy as jnp
import optax
from jax import random


def mlp_init(key, sizes, zero_last=True):
    params = []
    for k, (m, n) in zip(random.split(key, len(sizes) - 1), zip(sizes, sizes[1:])):
        w = random.normal(k, (m, n)) * jnp.sqrt(2.0 / m)
        params.append((w, jnp.zeros(n)))
    if zero_last:                       # identity initialisation of the flow
        w, b = params[-1]
        params[-1] = (jnp.zeros_like(w), jnp.zeros_like(b))
    return params


def mlp_apply(params, h):
    for w, b in params[:-1]:
        h = jnp.tanh(h @ w + b)
    w, b = params[-1]
    return h @ w + b


def flow_init(key, dim, ctx_dim, n_layers=8, width=128):
    keys = random.split(key, n_layers)
    masks = [((jnp.arange(dim) + i) % 2).astype(jnp.float32) for i in range(n_layers)]
    layers = [mlp_init(k, [dim + ctx_dim, width, width, 2 * dim]) for k in keys]
    return {"layers": layers, "masks": masks}


def _coupling(layer, mask, u, ctx):
    shift, log_scale = jnp.split(
        mlp_apply(layer, jnp.concatenate([u * mask, ctx], axis=-1)), 2, axis=-1)
    return shift, 3.0 * jnp.tanh(log_scale)        # bounded scale, stable training


def flow_forward(params, theta, ctx):
    """theta -> latent z, with log|det d z / d theta|."""
    log_det = jnp.zeros(theta.shape[:-1])
    for layer, mask in zip(params["layers"], params["masks"]):
        shift, log_scale = _coupling(layer, mask, theta, ctx)
        theta = mask * theta + (1 - mask) * (theta * jnp.exp(log_scale) + shift)
        log_det = log_det + jnp.sum((1 - mask) * log_scale, axis=-1)
    return theta, log_det


def flow_inverse(params, z, ctx):
    for layer, mask in reversed(list(zip(params["layers"], params["masks"]))):
        shift, log_scale = _coupling(layer, mask, z, ctx)
        z = mask * z + (1 - mask) * ((z - shift) * jnp.exp(-log_scale))
    return z


def log_prob(params, theta, ctx):
    z, log_det = flow_forward(params, theta, ctx)
    log_pz = -0.5 * jnp.sum(z ** 2, -1) - 0.5 * z.shape[-1] * jnp.log(2 * jnp.pi)
    return log_pz + log_det


def npe_train(key, theta, ctx, dim, ctx_dim, steps=4000, batch=256, lr=3e-4):
    params = flow_init(key, dim, ctx_dim)
    opt = optax.adam(lr)
    state = opt.init(params)

    @jax.jit
    def step(params, state, tb, cb):
        loss, g = jax.value_and_grad(
            lambda p: -jnp.mean(log_prob(p, tb, cb)))(params)
        updates, state = opt.update(g, state)
        return optax.apply_updates(params, updates), state, loss

    for _ in range(steps):
        key, sub = random.split(key)
        idx = random.randint(sub, (batch,), 0, theta.shape[0])
        params, state, loss = step(params, state, theta[idx], ctx[idx])
    return params


def npe_sample(params, key, ctx_obs, n=2000):
    ctx = jnp.broadcast_to(ctx_obs, (n,) + ctx_obs.shape[-1:])
    z = random.normal(key, (n, len(params["masks"][0])))
    return flow_inverse(params, z, ctx)
```

Parameters and context must be standardised before training: the flow is initialised near the identity and the base distribution is unit Gaussian, so unnormalised inputs produce exploding gradients on the first batch. Population sizes and times, spanning orders of magnitude, go in as logarithms.

The NRE counterpart is a classifier and a shuffle:

```python
def nre_init(key, dim, ctx_dim, width=256):
    return mlp_init(key, [dim + ctx_dim, width, width, 1], zero_last=False)


def nre_loss(params, theta, ctx, key):
    """Binary cross-entropy: joint samples vs. the product of the marginals."""
    perm = random.permutation(key, theta.shape[0])
    logit_joint = mlp_apply(params, jnp.concatenate([theta, ctx], -1))[:, 0]
    logit_marg = mlp_apply(params, jnp.concatenate([theta[perm], ctx], -1))[:, 0]
    return -(jnp.mean(jax.nn.log_sigmoid(logit_joint))
             + jnp.mean(jax.nn.log_sigmoid(-logit_marg)))


def log_ratio(params, theta, ctx):
    """log r(x | theta) = log p(theta | x) - log p(theta)."""
    return mlp_apply(params, jnp.concatenate([theta, ctx], -1))[:, 0]


def nre_posterior_grid(params, grid, ctx_obs, log_prior):
    """Unnormalised log posterior on a parameter grid; for dim > 3 use MCMC."""
    ctx = jnp.broadcast_to(ctx_obs, (grid.shape[0],) + ctx_obs.shape[-1:])
    lp = log_prior + log_ratio(params, grid, ctx)
    return lp - jax.scipy.special.logsumexp(lp)
```

Within-batch shuffling makes the negatives free, which is why NRE scales to large simulation budgets with the least machinery. For two or three parameters the posterior is read off a grid; beyond that the ratio goes into an MCMC sampler, and the amortisation NPE enjoys is gone.

## Architectures encode assumptions about what is informative

A sample of haplotypes from an unstructured population is exchangeable: permuting rows of the genotype matrix cannot change the likelihood. A network that does not know this must learn invariance from data, and the data-augmentation cost of learning it is *O*(*n*!). Chan, Perrone, Spence, Jenkins, Mathieson and Song built the architecture that encodes it (arXiv:1802.06153): apply a shared per-haplotype convolutional map Φ, pool with a symmetric function *g*, then map the pooled representation to the posterior with a fully connected *h*. Their *g* is the mean of the element-wise top decile, chosen so the output dimension does not depend on *n* — the network then transfers across sample sizes, holding above 90% accuracy on recombination-hotspot classification for test samples roughly 0.1–20× the training size. The explicit invariance also beat 2-D convolutions over the same data with implicit augmentation, and accuracy fell as the 2-D patch height grew.

```python
def conv1d(w, b, x):                         # x: (N, C_in, L), w: (C_out, C_in, K)
    return jax.lax.conv_general_dilated(
        x, w, window_strides=(1,), padding="SAME",
        dimension_numbers=("NCH", "OIH", "NCH")) + b[None, :, None]


def encoder_init(key, channels=(2, 32, 32, 64), kernel=5):
    conv = []
    for k, (c_in, c_out) in zip(random.split(key, len(channels) - 1),
                                zip(channels, channels[1:])):
        w = random.normal(k, (c_out, c_in, kernel)) * jnp.sqrt(2.0 / (c_in * kernel))
        conv.append((w, jnp.zeros(c_out)))
    return {"conv": conv}


def exchangeable_embed(params, G, gaps):
    """G: (B, n_hap, S) 0/1 genotypes. gaps: (B, S) scaled inter-SNP distances."""
    B, n, S = G.shape
    x = jnp.stack([G, jnp.broadcast_to(gaps[:, None, :], G.shape)], axis=2)
    h = x.reshape(B * n, 2, S)
    for w, b in params["conv"]:
        h = jax.nn.relu(conv1d(w, b, h))
    h = h.reshape(B, n, -1, S)
    top = max(1, n // 10)
    pooled = jnp.concatenate([
        jnp.mean(h, axis=1),                                   # mean over haplotypes
        jnp.mean(jnp.sort(h, axis=1)[:, -top:], axis=1),       # top-decile mean
    ], axis=1)
    return jnp.mean(pooled, axis=-1)                           # pool over sites
```

Attaching such an encoder to the flow above and training both jointly is end-to-end NPE; the encoder's output becomes `ctx`. Min et al. compare exactly this choice — RNN, exchangeable CNN after Chan et al., SPIDNA, and hand-built SFS or LD summaries — and find the posteriors well calibrated under all of them, with accuracy differences small relative to the difference from `moments`.

The alternative to invariance by construction is invariance by preprocessing. CNNs applied to the genotype matrix as an image (Ch. 96) must sort haplotypes by similarity first, or the convolution reads row order as signal — a hand-designed statistic smuggled in as a data-loading step.

SPIDNA interleaves equivariant per-haplotype features with invariant pooled features at every block instead of pooling once at the end, which lets a mean-based architecture approximate complex invariant functions at finite depth (Sanchez, Cury, Charpiat and Jay, *Mol. Ecol. Resour.* 21:2645, 2021). Attentive-SPIDNA replaces the mean with "attention hubs": affinities are computed between each haplotype and a small fixed set of learned hubs rather than between all haplotype pairs, giving linear rather than quadratic complexity in *n*, and a second attention mechanism aggregates predictions across genomic regions (Sanchez, Jobic, Regan, Verdu, Charpiat and Jay, bioRxiv 10.64898/2026.04.15.718687). On the 21-parameter population-size-history benchmark the three ablation variants reach test MSE 0.320, 0.287 and 0.251, against 0.454 for SPIDNA and 0.347 for the previous best, ABC combined with SPIDNA and summary statistics — a 27.7% reduction, and the first fully end-to-end architecture on that benchmark to beat ABC. The mean is an information bottleneck because demographic signal is unevenly distributed across haplotypes; a learned weighted mean recovers what it discards.

Every one of these choices is a hypothesis. Exchangeable pooling asserts that haplotype identity carries nothing; it is false under population structure, and an architecture that enforces it will not represent the structure it was given. Convolution along the sequence asserts translation invariance, false wherever the genetic map is non-uniform unless map distance is supplied as a channel. The SFS asserts that linkage carries nothing.

## Amortisation and its cost model

The cost of SBI splits into three terms with different scaling. Simulation dominates and is paid once. Training is paid once. Inference is nearly free and is paid per observation. For a single one-off fit this is strictly worse than optimising a composite likelihood; amortisation only pays when the trained estimator is applied many times.

The measured cases are unambiguous. Min et al. reimplemented ReLERNN's recurrent architecture and compared its parametric bootstrap — which must generate a fresh simulation set for every genomic window — against NPE posteriors on the same embeddings: coverage and interval width were comparable at a small fraction of the cost. Chan et al.'s comparison against LDhot is starker: LDhot's composite-likelihood lookup table scales as *O*(*n*³) in sample size and took 9.5 hours on 64 cores for *n* = 198 downsampled from 256, where the network's per-iteration training cost is linear in *n*. Brazier reports the same shape for `abcneuralnet` against the `abc` package, which refits one model per test observation and so required 1,000 independent training runs where the amortised method required one.

```nextflow
#!/usr/bin/env nextflow
nextflow.enable.dsl = 2

params.shards = 200
params.per_shard = 2000

process SIMULATE {
    tag "${shard}"
    cpus 1
    input:  val shard
    output: path "shard_${shard}.npz"
    script:
    """
    python -m popgen_sbi.simulate --shard ${shard} \
        --n ${params.per_shard} --seed ${shard} --out shard_${shard}.npz
    """
}

process TRAIN {
    label 'gpu'
    input:  path shards
    output: tuple path("npe.msgpack"), path("standardiser.npz")
    script:
    """
    python -m popgen_sbi.train --shards ${shards} \
        --params npe.msgpack --standardiser standardiser.npz
    """
}

process CALIBRATE {
    input:  tuple path(net), path(std)
            path heldout
    output: path "calibration.json"
    script:
    """
    python -m popgen_sbi.calibrate --params ${net} --standardiser ${std} \
        --heldout ${heldout} --sbc-bins 20 --out calibration.json
    """
}

workflow {
    shards = SIMULATE(Channel.of(1..params.shards)).collect()
    net = TRAIN(shards)
    CALIBRATE(net, Channel.fromPath(params.heldout))
}
```

Sharding simulation is the only part that needs the cluster (Ch. 16); the per-shard seed is the only thing that makes the training set reproducible (Ch. 18). Note that `CALIBRATE` consumes a held-out set from the *same* generator, which is the point of the next two sections.

## Coalescence time as translation

A different formulation gives up parameter estimation entirely and predicts the latent genealogy. `cxt` reframes inference of pairwise coalescence times as translation between two sequences: the observable mutation pattern along a chromosome, and the unobservable sequence of times to most recent common ancestor that produced it (Korfmann, Pope, Meleghy, Tellier and Kern, bioRxiv 10.1101/2025.06.24.661337). The pretext task, named *next-coalescence prediction*, is next-token prediction over genomic windows: given the local mutational context and the previously predicted times, predict the discretised TMRCA of the next window.

Mechanically it is a decoder-only GPT-2 variant, 11.7M parameters in the narrow configuration and 19.5M in the broad one. Mutation patterns are not tokenised — the space is effectively continuous — but projected into the latent space by a feed-forward embedding; coalescence times are discretised into 324 log-scaled bins with their own embedding table. Input features are built per *pivot pair* of haplotypes by XOR (heterozygous differences) and XNOR (homozygous matches), then weighted by the site-frequency-spectrum counts over the remaining samples, computed in sliding windows of 4–128 kb at a 2 kb stride, which turns binary mutation indicators into age-informed signals and makes the pairwise estimate depend on the whole sample's spectrum. Rotary positional embeddings encode physical distance. A fused causal mask lets the model attend to all earlier mutations but only to past coalescences. The conceptual analogue is SMC++, which also predicts on a distinguished pair while sharing information across haplotypes through the SFS, with the explicit HMM likelihood and its enforced first-order dependence replaced by attention.

The narrow model was trained on 2 × 10<sup>6</sup> simulations of 1 Mb under a constant size of 2 × 10<sup>4</sup>; the broad model on nearly all of the stdpopsim v0.2 catalogue, with v0.3's newly added species held out as genuinely out-of-sample tests. Reported MSE for pairwise TMRCA (Korfmann et al., Table 1):

| Scenario | cxt-narrow | cxt-broad | cxt-adapter | Singer+Polegon | SMC++ |
|---|---|---|---|---|---|
| constant size | 0.2447 | – | 0.2631 | 0.2464 | 0.9032 |
| sawtooth | 0.6431 | 0.1807 | 0.1946 | 0.2430 | 2.7716 |

Three things in that table matter more than the ranking. The narrow model's error degrades from 0.2447 to 0.6431 on a fluctuating history it was not trained on — misspecification, measured. Training on a wider range of histories recovers it to 0.1807, better than either baseline: the case for broad simulation priors, stated quantitatively. And SMC++'s poor showing is partly an artefact of what it is for — a population-size estimator whose TMRCA decoding is a by-product — and Korfmann et al. say so.

The model samples from an approximate posterior over TMRCA trajectories by autoregressive rollout, which distinguishes it from supervised regressors like ReLERNN and CoalNN that return one point estimate per position. Absolute timescales need a molecular clock: raw predictions are rescaled so expected nucleotide diversity matches observed diversity across the context window, with the correction factor sampled per replicate from a Poisson–Gamma posterior rather than applied deterministically, so that replicate variability is not collapsed. The correction is negligible in-distribution and matters out of it.

The honest failure is in the application. For *Anopheles gambiae*, the parameterisation using the species' known mutation and recombination rates "yielded poor fits to observed diversity, particularly the marginal site frequency spectrum", and the published analysis instead uses rates that do not reflect what is known about the genome because they fit the data better. A model trained on simulations can be made to fit real data by moving the simulation parameters away from their measured values, and the fit is then not evidence that the model is right.

## Calibration is the only check that is cheap, and it is not enough

Point accuracy is not the deliverable; a posterior is. Several diagnostics are standard and all of them are necessary rather than sufficient.

**Simulation-based calibration** generalises the rank statistic: draw `θ_i ∼ p(θ)`, simulate `x_i`, draw `m` samples from `q_φ(θ | x_i)`, and record the rank of `θ_i` among them under some scalar pre-rank function. If `q_φ = p(θ | x)`, the ranks are uniform (Talts, Betancourt, Simpson, Vehtari and Gelman, arXiv:1804.06788). Deviations are diagnostic in shape: a U-shaped histogram means the posterior is too narrow, a dome means it is too wide, a slope means it is biased.

```python
import numpy as np
from scipy import stats


def sbc_ranks(params, key, theta_true, ctx, n_post=199):
    """Rank of each true parameter among posterior draws; one column per dim."""
    ranks = np.empty(theta_true.shape, dtype=int)
    for i in range(theta_true.shape[0]):
        key, sub = random.split(key)
        draws = np.asarray(npe_sample(params, sub, ctx[i], n=n_post))
        ranks[i] = (draws < np.asarray(theta_true[i])).sum(axis=0)
    return ranks


def sbc_report(ranks, n_post=199, bins=20):
    out = {}
    for d in range(ranks.shape[1]):
        u = (ranks[:, d] + 0.5) / (n_post + 1)
        counts, _ = np.histogram(u, bins=bins, range=(0.0, 1.0))
        expected = ranks.shape[0] / bins
        chi2 = ((counts - expected) ** 2 / expected).sum()
        out[d] = {"ks_p": stats.kstest(u, "uniform").pvalue,
                  "chi2_p": 1.0 - stats.chi2.cdf(chi2, bins - 1)}
    return out


def expected_coverage(ranks, n_post=199, levels=np.linspace(0.05, 0.95, 19)):
    """Fraction of truths inside the central credible interval at each level."""
    u = (ranks + 0.5) / (n_post + 1)
    return np.array([[np.mean(np.abs(u[:, d] - 0.5) <= a / 2) for a in levels]
                     for d in range(ranks.shape[1])])
```

**Expected coverage** asks the same question in the form scientists act on: what fraction of the time does the 1 − α credible region contain the truth? Above the diagonal is conservative, below is overconfident (Hermans, Delaunoy, Rozet, Wehenkel, Begy and Louppe, *TMLR* 11/2022, arXiv:2110.06581). Their framing inverts the usual machine-learning objective: for falsificationist inquiry a conservative approximation that is *wrong* beats an exact-looking one that is overconfident, because wrongly excluding plausible parameter values misdirects science while failing to exclude implausible ones merely wastes effort. Divergence metrics such as a classifier two-sample AUROC cannot tell the two apart — an overconfident and a conservative approximation can share an AUROC of 0.7.

Their empirical result, over 7 benchmarks, simulation budgets from 2<sup>10</sup> to 2<sup>17</sup> and months of computation: **all** benchmarked algorithms — NPE, SNPE, NRE, SNRE, SNL and both rejection and SMC ABC — produced non-conservative posterior approximations on at least one problem. A sufficient summary statistic does not rescue ABC, because for `ε > 0` accepting more distant samples shifts posterior mass. The pathology worsens at small budgets, and sequential methods are worse than amortised ones, plausibly because an overconfident round-*n* posterior starves round *n*+1 of the simulations that would correct it. Deep ensembles of five estimators consistently had higher expected coverage than the average individual estimator, but could still be non-conservative; bagging did not reliably help.

**Posterior predictive checks** re-simulate from the fitted posterior and compare summaries against the observed values — the only one of these diagnostics that can in principle see a problem with the simulator rather than with the network. Min et al. run exactly this on their *Drosophila melanogaster* out-of-Africa fit, window by window across chromosome 2L. **Importance sampling** against a tractable likelihood converts an approximate NPE posterior into an asymptotically exact one and yields the sample-efficiency diagnostic `N_eff/N` that Dax, Heimel and Louppe rate as one of the strongest available; it is unavailable here, because the reason for doing SBI is that the likelihood is intractable.

**Conformal prediction** offers a finite-sample marginal coverage guarantee, which `abcneuralnet` implements, holding under exchangeability between the calibration data and the observed data. Brazier states the consequence plainly: that assumption "is most probably violated in simulation-based inference where the model is trained on simulations but makes predictions for empirical data". The guarantee is real and it is a guarantee about simulated data.

Which is the general point, and the connection to Ch. 14. In SBI the training set and the held-out set come from the same generator. A held-out accuracy or coverage figure measures that the network learned the simulator. It is silent on whether the simulator describes the data. No amount of held-out evaluation can detect misspecification, because misspecification is precisely the gap between the generator and reality, and the generator defines both splits.

## Model misspecification

This is the failure mode that matters, and it is quiet. When `x_obs` lies in the tails of the simulator's marginal `p(x)`, a conditional density estimator is being asked to extrapolate, and generative models extrapolate badly. The symptom is not a diagnostic warning but a narrow posterior in the wrong place, and the error is unpredictable across training seeds, so it cannot be corrected by modelling the bias.

Cannon, Ward and Schmon ran the first systematic benchmark (arXiv:2209.01845). On a Gaussian toy model where the observation's noise scale is inflated relative to the simulator, all three estimator families track the true posterior exactly when `σ = 0` and become unusable by `σ = 2`, with NPE and NLE covering *entirely disjoint* regions of parameter space. Across three tasks and five misspecification levels, posteriors became increasingly overconfident and the coverage variance across independently trained estimators grew. Ensembling helped partially; sharpness-aware minimisation helped inconsistently, improving NPE on one task and hurting NRE and NLE at high misspecification on another. Their conclusion, verbatim: "no approach tested prevents failure in all cases". Rejection ABC was "remarkably robust to misspecification" on two of the three tasks, producing conservative posteriors at every level — not a reason to use ABC, but a reason to distrust the claim that neural methods strictly dominate it.

The population-genetic instance is sharper still. Cobb and Smith trained a CNN to detect introgression between sister populations from the joint SFS, then tested it on data containing *ghost* introgression from an unsampled third population (bioRxiv 10.1101/2025.01.17.633659). In-distribution the network is nearly perfect: false positive rate near zero, false negative rate 0.14%, AUC above 0.999. Under ghost introgression the false positive rate rises to 28.10% and the false negative rate to 17.98%, with AUC 0.86. Conditional adversarial domain adaptation — a gradient-reversal discriminator that forces the embedding to be indistinguishable between simulated and target domains, requiring no labels in the target domain — restores it to 0.86% and 5.04%, AUC 0.994, and reduces support for introgression between geographically isolated brown bear populations on real data from a mean softmax probability of 0.79 to 0.46. The detail that should give pause is their baseline: `fastsimcoal2`, fitting an explicit parametric model, misclassified 1% of datasets without ghost introgression and 2% with it. The parametric method, which the deep network beat by a wide margin in-distribution, was nearly unaffected by the model violation that broke the network.

Detection is harder than mitigation to state confidently. What can be done: compare observed summaries against the simulated marginal and flag an `x_obs` outside it; run out-of-distribution detection on the learned embedding rather than the raw data, which is what Cobb and Smith's source/target embedding PCA visualises; train ensembles and treat disagreement as a signal; decompose predictive uncertainty into epistemic and aleatoric components, which `abcneuralnet` does and which separates "more simulations would help" from "these summaries carry no information about this parameter" — in their human analysis the ancestral and African population sizes had small epistemic and large aleatoric uncertainty, so no realistic increase in simulation effort would have improved them; and compare feature-attribution patterns between simulated and observed data, which Brazier proposes as a qualitative check on the exchangeability conformal prediction needs. Mitigation strategies with evidence behind them: domain adaptation (Cobb and Smith; Mo and Siepel for sweeps and recombination rates under background selection and demographic misspecification), ensembling (Hermans et al.; Cannon et al.), and widening the training prior (Korfmann et al.'s narrow-to-broad improvement). Plausible and less tested in this domain: noise augmentation matching the known error process, generalised Bayes with a tempered loss (arXiv:2601.22367), and misspecification-aware NPE. No method both detects misspecification reliably and recovers the right posterior, and claims to the contrary should be read against Cannon et al.'s benchmark.

## The reality gap in population genomics, enumerated

The gap is not abstract. Real data differ from a clean msprime run in at least the following ways, each of which changes some summary statistic the network reads: sequencing and mapping error, which creates false singletons and so distorts exactly the low-frequency end of the SFS that demographic inference leans on; missing data and masked regions, where callability varies along the genome — Korfmann et al. report that Singer+Polegon infers spurious TMRCA troughs in low-callability regions from miscalibrated mutation-rate expectations, while `cxt`, trained with empirical accessibility masks, does not; unknown and non-uniform mutation rates, varying with sequence context and replication timing; unknown and non-uniform recombination rates, with the genetic map itself inferred and hotspots unresolved; unknown ancestral states, where polarisation requires an outgroup and misorientation converts high-frequency derived alleles into low-frequency ones; phasing error, which breaks haplotype statistics and therefore any architecture reading haplotype structure; ascertainment, where genotyping arrays and variant filters select sites non-randomly with respect to frequency; background selection, which is present at every locus in every genome and biases coalescence-rate-based *N*<sub>e</sub> estimates; and population structure and continuous geography, which violates the exchangeability assumption that the best-performing architectures are built on.

Gower et al. address one of these directly and the answer is encouraging and bounded. Simulating human chromosomes under the Ragsdale–Gravel out-of-Africa model with a HapMap genetic map and the Kim et al. (2017) DFE on exons, they found `stairwayplot`, `msmc2`, SMC++ and GONE gave estimates of *N*<sub>e</sub>(*t*) that were "fairly similar" with and without background selection, because diversity was reduced mainly within exons and closely linked sites, so masking exons sufficed. They caution explicitly against extrapolating: genomes carry large numbers of conserved noncoding elements under strong selection that their annotations did not include. Their DFE result is the opposite. All three DFE-inference methods assume additive fitness effects, and on the vaquita genome, simulated with highly recessive deleterious mutations, they underestimated *E*[*s*] and overestimated the shape parameter, with the inferred distribution of *s* approximating the true distribution of *hs* instead. For sweep detection, power varied strongly with local recombination rate, and the power difference between the YRI and CEU demographies exceeded the difference between calibrating the null with and without background selection.

## GHIST, and what a tournament can measure

The field's own answer to the self-assessment problem is a blind competition. The first Genomic History Inference Strategies Tournament ran from July to November 2024 with roughly 60 participants spanning graduate students to senior faculty, hosted on Synapse (syn51614781), with a kickoff workshop at SMBE in Puerto Vallarta using `dadi-cli` (Struck et al., bioRxiv 10.1101/2025.08.05.668560). Four demographic-inference challenges were posed: Bottleneck; Split with Isolation; Secondary Contact, with population-size complexity "that no parametric model was expected to capture"; and Archaic Admixture. Scoring was relative root-mean-squared error, RRMSE = sqrt( Σ<sub>i</sub> ((θ̂<sub>i</sub> − θ<sub>i</sub>)/θ<sub>i</sub>)² ), with five submissions allowed per challenge.

On Bottleneck (100 Mb, 20 diploids, 219 thousand biallelic variants), almost all submissions detected the bottleneck and few were accurate; RRMSE across submissions "spanned orders of magnitude". On Split with Isolation (100 Mb, 22 and 18 individuals, 1.2 million variants; truth *N*<sub>east</sub> = 130,000, *N*<sub>west</sub> = 20,000, *T* = 13,333) the top scores were 0.005, 0.027 (dadi-cli), 0.029 (dadi) and 0.031 (tskit SFS). On Secondary Contact (100 Mb, 22 mainland and 8 island diploids, 842 thousand sites; truth *N*<sub>main</sub> = 240,000, *N*<sub>island</sub> = 36,000, *T*<sub>split</sub> = 23,000, *T*<sub>mig</sub> = 1,277, *m* = 5.0) the best RRMSE was 0.92, from the GADMA team using the `moments` engine, with no submission accurately estimating all parameters; GADMA's winning model allowed growth in both populations. On Archaic Admixture (250 Mb, 20 and 16 modern samples plus 1 to 3 samples from each potential archaic contributor sampled 17,500 to 100,000 simulated years ago, 1.7 million sites; truth %admix<sub>1</sub> = 1.10, *T*<sub>admix1</sub> = 1,566, %admix<sub>2</sub> = 0.20, *T*<sub>admix2</sub> = 883) the best was 0.10, then 0.78 and 0.81 from the GADMA team using momi2 directly, since GADMA does not support ancient samples; top competitors accurately estimated admixture proportions but were less accurate on timings.

The best score on two of the four challenges — the 0.005 on Split with Isolation and the 0.10 on Archaic Admixture — belongs to one competitor, Vaughn, and was obtained by metagaming. He correctly deduced that the simulations used round parameter values, and spent his remaining submissions searching parameter space against the leaderboard's RRMSE feedback, converging on nearly exact values. This is the most important methodological finding in the tournament. It says nothing about demographic inference and everything about evaluation design: a scalar score returned to the submitter is an oracle, and five queries against an oracle beat any method when the truth lies on a coarse grid. Any benchmark that returns per-submission scores has this hole.

The substantive findings, in the paper's own framing: SFS approaches were "most common and successful", and the GADMA team's own head-to-head found SFS-based engines beating the `moments.LD` multi-population LD engine on three of the challenges; machine-learning approaches "showed promise but were not widely used"; and "almost all approaches applied assumed prespecified parametric models", GADMA being the exception, with its Secondary Contact win highlighting "the importance of model flexibility when dealing with complex histories". The gaps the paper names are as informative as the results. ARG-based methods "were not applied to this competition, perhaps because of their high computational cost or complexity". No competitor used admixture-tract-length methods on Archaic Admixture, although the challenge was designed to encourage them. Non-parametric Markovian coalescent methods were "underrepresented relative to their popularity in the literature".

Now the limitation that governs how the results should be read. All GHIST 2024 data were simulated with msprime and distributed as error-free VCF, biallelic sites only, with correct ancestral states given, uniform mutation and recombination rates, and no selection; competitors were told the region size and the true mutation and recombination rates. Every item in the reality-gap list above was switched off. The tournament measured method accuracy under a correctly specified model. It did not and could not measure robustness to misspecification, which is the standing question — not because the organisers erred, but because a tournament with a known truth must simulate that truth, and simulating it with the same engine the competitors use removes the gap by construction. The honest reading of a 0.005 RRMSE is that `dadi` and `tskit` recover parameters well when handed exactly the data their model assumes, with the nuisance parameters supplied. That is not the question practitioners face.

GHIST 2 moves toward the question. Launched at Evolution in Athens, Georgia in June 2025 and running through November 2025 (Synapse syn65877330), it allows multiple submissions on a testing set but a *single* submission on the final data set, which closes the leaderboard oracle. Two of its challenges include background selection simulated with stdpopsim, and four involve inferring single or multiple hard selective sweeps under simple and complex demography, with and without background selection. Background selection in the generating model is the first element of the reality gap to be switched back on, and the first test of whether demographic estimators that win under a correctly specified neutral model survive linked selection that their own likelihoods do not represent.
