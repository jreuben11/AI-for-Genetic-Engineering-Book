# Chapter 454 - Bayesian Optimization in Biological Design

- [Surrogates on sequence spaces](#surrogates-on-sequence-spaces)
- [Acquisition functions](#acquisition-functions)
- [Batch acquisition, which is the practically binding issue](#batch-acquisition-which-is-the-practically-binding-issue)
- [Trust regions](#trust-regions)
- [Noise, replication and the heteroscedastic case](#noise-replication-and-the-heteroscedastic-case)
- [When Bayesian optimization is the wrong tool](#when-bayesian-optimization-is-the-wrong-tool)
- [Reporting](#reporting)

Bayesian optimization maintains a probabilistic surrogate of the objective and chooses the next evaluation by maximizing an acquisition function over that surrogate. It is the right machinery when evaluations are expensive, the budget is tens to hundreds, and the objective is smooth in some representation — which describes strain construction, formulation screens, protein variant campaigns with a plate-based assay, and process parameter tuning.

## Surrogates on sequence spaces

A Gaussian process needs a kernel, and a kernel on sequences is the design decision.

**String kernels** operate on sequences directly. The spectrum kernel counts shared *k*-mers; the weighted-degree kernel with shifts allows positional tolerance; the gap-weighted subsequence kernel allows insertions. These are principled, parameter-light and scale poorly — the Gram matrix is O(n²) in sequences and the kernel evaluation itself is non-trivial.

**Embedding kernels** map sequences into a continuous space and apply a standard kernel there. The embedding can be one-hot flattened (which makes a linear kernel the Hamming-distance kernel), a learned representation, or a protein-language-model embedding. pLM embeddings are the current default for proteins and work because the embedding places functionally similar sequences nearby, which is exactly the smoothness a GP assumes.

**Deep kernels** learn the embedding jointly with the GP by training a neural feature extractor whose output feeds a GP kernel, optimizing the marginal likelihood end to end. This gets the flexibility of a neural network with calibrated uncertainty from the GP layer, and it overfits readily at the sample sizes here, so the feature extractor must be small or pretrained and frozen.

```python
import torch, gpytorch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood

class DeepKernelGP(gpytorch.models.ExactGP):
    """GP on a learned projection of a frozen sequence embedding.

    The feature extractor is small and the embedding is pretrained: at 50-500
    training sequences, a large jointly-trained extractor memorises and the
    posterior variance becomes meaningless, which defeats the purpose.
    """
    def __init__(self, train_x, train_y, likelihood, in_dim, latent=16):
        super().__init__(train_x, train_y, likelihood)
        self.feature = torch.nn.Sequential(
            torch.nn.Linear(in_dim, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, latent))
        self.mean = gpytorch.means.ConstantMean()
        self.covar = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=latent))

    def forward(self, x):
        z = self.feature(x)
        z = z - z.mean(0, keepdim=True)                 # stabilise the latent scale
        return gpytorch.distributions.MultivariateNormal(self.mean(z), self.covar(z))

def fit_gp(X_emb: torch.Tensor, y: torch.Tensor):
    """Standardise y: GP priors assume unit-scale outputs."""
    y = (y - y.mean()) / (y.std() + 1e-9)
    gp = SingleTaskGP(X_emb.double(), y.double().unsqueeze(-1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    return gp
```

Standardizing the response is not cosmetic: BoTorch's and GPyTorch's default priors assume outputs on a unit scale, and fitting raw titers in g/L or raw enrichment ratios gives a length-scale and noise estimate that are wrong in a way the marginal likelihood does not reveal.

## Acquisition functions

Given a posterior with mean μ(**x**) and standard deviation σ(**x**):

**Expected improvement.** EI(**x**) = 𝔼[max(0, *f*(**x**) − *f*\*)]. Closed-form under a Gaussian posterior, and the default. It is greedy near the incumbent and can under-explore when the posterior is overconfident, which is the failure mode when the surrogate is a deep kernel on small data.

**Upper confidence bound.** UCB(**x**) = μ(**x**) + κσ(**x**). One interpretable knob. κ ≈ 2 is a reasonable default; κ is the quantity an experimentalist can be asked about ("how much are you willing to spend on learning versus winning").

**Thompson sampling.** Draw a function from the posterior and maximize it. Naturally batched — draw *q* functions, maximize each, which gives a diverse batch for free — and the cheapest correct batch method.

**Knowledge gradient and entropy search.** Target the value of information about the optimum rather than the value at a point. Better in principle, substantially more expensive, and the advantage is hard to demonstrate at budgets of a hundred evaluations.

**Greedy exploitation.** Maximize μ(**x**) and ignore σ(**x**) entirely. This is the baseline every acquisition function should be compared against, and it is harder to beat than the literature implies: with a surrogate that is decent in the region already sampled and a budget of tens of evaluations, exploration has too few rounds to pay for itself. The regime where an exploration term earns its cost is a budget long enough that the information bought in early rounds can be spent in later ones.

The choice between these is secondary to what the campaign is for. Acquisition functions that target the optimum (EI, UCB, Thompson) and acquisition functions that target model accuracy (pure σ-maximization, committee disagreement, expected model change) select different points, and a campaign that wants the best design should not be running the latter (Ch. 455).

```python
from botorch.acquisition import qExpectedImprovement, qUpperConfidenceBound
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.optim import optimize_acqf_discrete
import torch

def propose_batch(gp, candidate_embeddings: torch.Tensor, y_best: float,
                  q: int = 12, kind: str = "qei", kappa: float = 2.0):
    """Joint batch acquisition over a discrete candidate set.

    Discrete optimisation, not continuous: the candidates are real sequences
    that can be synthesised. Joint q-batch acquisition (qEI/qUCB) accounts for
    within-batch redundancy, which sequential-greedy selection does not.
    """
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([256]))
    if kind == "qei":
        acqf = qExpectedImprovement(gp, best_f=y_best, sampler=sampler)
    else:
        acqf = qUpperConfidenceBound(gp, beta=kappa ** 2, sampler=sampler)
    cand, _ = optimize_acqf_discrete(acqf, q=q, choices=candidate_embeddings.double())
    return cand
```

## Batch acquisition, which is the practically binding issue

Experiments are run in plates: 24, 48, 96 or 384 designs at once. A sequentially greedy acquisition applied *q* times without updating the posterior returns *q* near-identical points, because the acquisition surface has not changed. Three correct treatments:

**Joint q-batch acquisition.** qEI and qUCB evaluate the expected improvement of the *set*, accounting for the fact that two nearby points in a batch are partly redundant. Correct, and the optimization over the joint batch is harder.

**Fantasization (Kriging believer).** Select one point, condition the posterior on a hypothetical observation at its predicted mean, select the next. Cheap and a good approximation.

**Local penalization.** Penalize the acquisition in a ball around each selected point, with a radius set by the estimated Lipschitz constant.

**Thompson sampling.** *q* posterior draws give *q* maximizers, diverse by construction. Simplest correct option.

Beyond diversity for its own sake, batch design should also satisfy construction constraints — in a strain library, designs sharing parts are cheaper to build; in a peptide library, designs are synthesized as an oligo pool with length and complexity limits. An acquisition that ignores construction cost proposes batches that cannot be built.

## Trust regions

TuRBO maintains a hyper-rectangular trust region around the incumbent, expanding it on success and shrinking it on failure, and runs the acquisition inside. On sequence spaces the analogue is a Hamming-distance ball around the parent, expanded or contracted by the same success rule.

The reason this matters more in biology than in benchmark optimization is that a global GP on a sequence embedding is badly misspecified — the function is not stationary, the length-scale that fits near the parent does not fit far from it, and the posterior far from the data is confidently wrong in whichever direction the mean function points. A trust region makes the local stationarity assumption locally true and bounds extrapolation, which is the same remedy as Ch. 456's.

```python
class SequenceTrustRegion:
    """Hamming-radius trust region with TuRBO-style adaptation."""
    def __init__(self, parent: str, radius: int = 3, r_min: int = 1, r_max: int = 10,
                 success_tol: int = 3, fail_tol: int = 3):
        self.parent, self.r = parent, radius
        self.r_min, self.r_max = r_min, r_max
        self.succ = self.fail = 0
        self.success_tol, self.fail_tol = success_tol, fail_tol
        self.best = -float("inf")

    def candidates(self, pool):
        def hamming(a, b):
            return sum(x != y for x, y in zip(a, b))
        return [s for s in pool if hamming(s, self.parent) <= self.r]

    def update(self, batch_values, batch_seqs):
        best_i = max(range(len(batch_values)), key=lambda i: batch_values[i])
        if batch_values[best_i] > self.best:
            self.best = batch_values[best_i]
            self.parent = batch_seqs[best_i]           # re-centre on the new incumbent
            self.succ += 1; self.fail = 0
        else:
            self.fail += 1; self.succ = 0
        if self.succ >= self.success_tol:
            self.r = min(self.r * 2, self.r_max); self.succ = 0
        if self.fail >= self.fail_tol:
            self.r = max(self.r // 2, self.r_min); self.fail = 0
        return {"radius": self.r, "parent": self.parent, "best": self.best}
```

## Noise, replication and the heteroscedastic case

The assay's noise is part of the model. Two decisions follow.

**Learn the noise, do not assume it.** A GP's homoscedastic noise term is fitted by marginal likelihood and absorbs assay variance, but biological assays are heteroscedastic — relative error often grows with the measured value. Fitting on log-transformed responses frequently makes the noise approximately homoscedastic and is the cheapest fix; an explicit heteroscedastic GP with an input-dependent noise model is the principled one.

**Replication competes with exploration for budget.** Measuring one design three times gives a variance estimate and a precise mean; measuring three designs once gives three points. With a noise level comparable to the effect size, some replication is necessary or the optimizer chases noise — the incumbent will be whichever design was measured luckily. A practical allocation: replicate the top few designs from the previous round (which both confirms them and calibrates the noise model) and measure new designs singly.

## When Bayesian optimization is the wrong tool

**When the oracle is pooled.** With 10⁵ evaluations per experiment, acquisition-function selection of a dozen points is pointless; the problem is library design (Ch. 458).

**When no new evaluations are possible.** Offline (Ch. 456).

**When the design space is highly structured and combinatorial with hard constraints.** A pathway design with construction constraints is better handled by constrained enumeration plus a ranking model than by a GP on an embedding that does not respect the constraints.

**When the dimensionality of the effective design space exceeds a few dozen with no low-dimensional structure.** GPs degrade; the response is to find the structure (a learned embedding, an additive decomposition over subsets of variables) rather than to add kernel flexibility.

## Reporting

A Bayesian-optimization campaign is reportable with: the surrogate and kernel, the acquisition and its parameters, the batch size and the batch-diversity mechanism, the trust-region policy if any, the replication design and the measured assay noise, the regret curve against cumulative evaluations, and the random-selection baseline at the same budget (Ch. 453). Posterior calibration on held-out data should be reported too — a surrogate whose 90% intervals cover 40% of held-out observations has made the acquisition function meaningless, and this is the most common silent failure.
