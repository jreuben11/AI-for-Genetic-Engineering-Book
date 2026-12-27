# Chapter 447 - Hybrid Mechanistic + ML Modeling

- [Four coupling patterns](#four-coupling-patterns)
- [ART and the Bayesian ensemble approach](#art-and-the-bayesian-ensemble-approach)
- [Kinetic models with learned parameters](#kinetic-models-with-learned-parameters)
- [ML-assisted model refinement](#ml-assisted-model-refinement)
- [Community-scale metabolic modelling](#community-scale-metabolic-modelling)
- [Choosing a coupling](#choosing-a-coupling)

A GEM encodes stoichiometry exactly and knows nothing about rates, regulation or expression. A machine-learning model fitted to strain performance data captures those effects and knows nothing about mass balance. Hybrid approaches combine them, and the combinations differ in which component holds the constraint and which holds the fit.

## Four coupling patterns

**Mechanistic features into a learned model.** Run FBA to produce flux predictions, use those fluxes as features in a regression predicting a measured outcome such as titer. The GEM supplies a physically consistent summary of a design that a learner would otherwise have to infer. This is the cheapest coupling, and it is the one that underpins active-learning strain design (Ch. 448).

**Learned parameters into a mechanistic model.** Predict enzyme turnover numbers, Michaelis constants or expression levels with a learned model, and insert them into an enzyme-constrained or kinetic model. This addresses the binding constraint on kinetic modelling — k<sub>cat</sub> and K<sub>M</sub> are measured for a small fraction of enzymes — and the predictions carry substantial error, so the resulting model's predictions must be reported with that uncertainty propagated.

**Learned correction to mechanistic output.** Fit a residual model on the difference between mechanistic prediction and measurement. Simple, effective where the mechanism is approximately right, and dangerous where it is not: the residual model absorbs systematic model error and will extrapolate it.

**Constraint-respecting learned models.** Build the mass-balance constraint into the model architecture, so that predictions satisfy **S**v = 0 by construction — projecting a learned flux prediction onto the null space of **S**, or parameterizing the prediction in a basis of the null space. This is the most principled coupling and the least used.

```python
import numpy as np, cobra

def flux_features(model, design, medium=None, n_samples=0):
    """Mechanistic feature extraction for a strain design.

    design: {"deletions": [gene ids], "overexpressions": {rxn_id: fold}}
    Returns pFBA fluxes plus derived summaries; optionally the flux-sampling
    distribution, which is the honest representation when the objective is
    uncertain.
    """
    from cobra.flux_analysis import pfba
    with model:
        if medium:
            model.medium = medium
        for g in design.get("deletions", []):
            model.genes.get_by_id(g).knock_out()
        for rid, fold in design.get("overexpressions", {}).items():
            r = model.reactions.get_by_id(rid)
            r.upper_bound = r.upper_bound * fold
        mu = model.slim_optimize()
        if mu is None or mu < 1e-9:
            return None
        sol = pfba(model)
        feats = {f"v_{k}": v for k, v in sol.fluxes.items()}
        feats["growth"] = float(mu)
        feats["total_flux"] = float(np.abs(sol.fluxes.values).sum())
        if n_samples:
            from cobra.sampling import sample
            s = sample(model, n_samples, method="optgp")
            for c in s.columns:
                feats[f"sd_{c}"] = float(s[c].std())
        return feats

def nullspace_projection(S: np.ndarray):
    """Project a learned flux prediction onto ker(S), enforcing mass balance.

    A model whose output is N @ z for latent z cannot violate steady state,
    whatever it learns; this converts a hard constraint into a reparameterisation.
    """
    U, s, Vt = np.linalg.svd(S)
    tol = max(S.shape) * np.finfo(float).eps * s.max()
    N = Vt[(s > tol).sum():].T                 # columns span the null space
    return N
```

## ART and the Bayesian ensemble approach

The Automated Recommendation Tool (ART; Radivojević et al., *Nature Communications* 2020) is the reference implementation of mechanistic-features-plus-learned-model for strain design. Its design choices are worth stating because they are the right ones for this data regime.

ART takes as input a set of measured strains — each a vector of design variables (promoter choices, gene copy numbers, measured proteomics or transcriptomics) and a measured response (titer) — and fits an *ensemble* of diverse base learners (linear, random forest, support vector, neural) combined in a Bayesian framework that produces a posterior predictive distribution rather than a point estimate. It then recommends the next strains to build, either to maximize the response (exploitation) or to reduce uncertainty (exploration).

Two properties matter in this regime. Strain datasets are tiny — tens of strains is normal, low hundreds is a large campaign — so a single flexible model overfits and an ensemble's disagreement is the only honest uncertainty available. And the recommendation must be a *set* to build in parallel, because strain construction is batched; a sequential acquisition function applied greedily produces a near-duplicate batch, so batch diversity is required (Ch. 454).

**EVOLVE** extends the same loop over multiple rounds with explicit simulation of the campaign, allowing the exploration-exploitation balance to be tuned against a budget.

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.svm import SVR
from sklearn.model_selection import KFold

class StrainEnsemble:
    """ART-style heterogeneous ensemble with a predictive distribution.

    With ~50 strains, model-class disagreement is the dominant and most
    honest component of uncertainty; bootstrap variance within one class
    understates it badly.
    """
    def __init__(self, seed=0):
        self.members = [BayesianRidge(),
                        RandomForestRegressor(n_estimators=400, random_state=seed),
                        GradientBoostingRegressor(random_state=seed),
                        SVR(kernel="rbf", C=10.0)]
        self.w = None

    def fit(self, X, y):
        # Weight members by cross-validated performance; a member that cannot
        # predict held-out strains should not vote.
        kf, errs = KFold(5, shuffle=True, random_state=0), []
        for m in self.members:
            e = []
            for tr, te in kf.split(X):
                m.fit(X[tr], y[tr]); e.append(np.mean((m.predict(X[te]) - y[te]) ** 2))
            errs.append(np.mean(e))
        inv = 1.0 / (np.array(errs) + 1e-9)
        self.w = inv / inv.sum()
        for m in self.members:
            m.fit(X, y)
        return self

    def predict(self, X):
        P = np.stack([m.predict(X) for m in self.members])        # (M, n)
        mu = (self.w[:, None] * P).sum(0)
        var = (self.w[:, None] * (P - mu) ** 2).sum(0)
        return mu, np.sqrt(var)

def recommend_batch(model, candidates, n=12, kappa=1.0, min_dist=0.2):
    """Diverse upper-confidence-bound batch: strains are built in parallel."""
    mu, sd = model.predict(candidates)
    score = mu + kappa * sd
    chosen = []
    order = np.argsort(-score)
    for i in order:
        if all(np.linalg.norm(candidates[i] - candidates[j]) > min_dist for j in chosen):
            chosen.append(int(i))
        if len(chosen) == n:
            break
    return chosen
```

## Kinetic models with learned parameters

A kinetic model (Track E) predicts concentrations and rates and requires a rate law and parameters per reaction. The parameter problem is the obstacle: BRENDA and SABIO-RK hold measured k<sub>cat</sub> and K<sub>M</sub> for a small, biased subset of enzyme-substrate pairs, measured in heterogeneous conditions.

Learned parameter prediction — sequence-and-substrate models predicting k<sub>cat</sub> (DLKcat and successors) and K<sub>M</sub> — fills the gap, with reported held-out correlations that are usable for ranking and weak for absolute values. Two cautions apply. The training data are *in vitro* measurements under assay conditions, while the model is used *in vivo*; the systematic offset between the two is large and not uniform. And predicted parameters inserted into a kinetic model compound: a model with a hundred predicted parameters, each with a factor-of-three uncertainty, has a prediction whose uncertainty must be propagated rather than ignored. Ensemble modelling over parameter sets sampled from the predicted distributions is the correct treatment and is standard in the kinetic-ensemble literature.

## ML-assisted model refinement

Models are wrong in locatable ways, and refinement is itself a learning problem. Gap identification — finding reactions whose absence prevents a model from reproducing an observed phenotype — is a search over a universal reaction database, and framing it as a sequential decision problem under uncertainty has produced methods that exploit a distinctive feature of the feedback: an observation can certify that a repair works without revealing *which* structural correction was responsible, so the credit-assignment problem is degenerate. Exploration strategies that account for this degeneracy — searching over equivalence classes of corrections rather than over individual edits — outperform naive entropy-based exploration on genome-scale model repair.

A complementary line uses logic-based machine learning: Boolean matrix logic programming represents the GEM's logical structure and supports active learning of gene functions, including digenic (two-gene) functions, by selecting the growth experiments whose outcomes most constrain the hypothesis space. The approach's advantage over numerical methods is that its hypotheses are logical statements about gene function, which are directly checkable and directly correct the GPR rules a design algorithm depends on.

## Community-scale metabolic modelling

Member GEMs join into a compartmentalized model with a shared extracellular space, under one of the community objectives of Ch. 264. The hybrid question here is sharper than for single strains because the community's *composition* is the uncertain quantity: a community model with correct member GEMs and wrong abundances predicts the wrong fluxes. This makes the coupling direction clear. Abundance is an input the mechanistic model cannot determine for itself — MICOM takes it from metagenomic data rather than solving for it — so learning abundance and interaction structure from metagenomic time series and feeding it into the mechanistic model is the natural hybrid. The data to validate that coupling, time-resolved metagenomics with matched metabolomics, exist for few systems; where they do not, the honest alternative is to propagate the abundance uncertainty through the community LP and report the resulting flux interval rather than a point.

## Choosing a coupling

Use mechanistic features plus a learned model when there are measured strains and a design decision to make; this is the only pattern with a track record in production campaigns. Use learned parameters in a mechanistic model when the question requires dynamics or concentrations and no alternative exists, and propagate the parameter uncertainty. Use residual correction only when the mechanistic model is validated on the relevant regime, and never for extrapolation. Use constraint-respecting architectures when the prediction is itself a flux distribution that downstream calculations will treat as physical.
