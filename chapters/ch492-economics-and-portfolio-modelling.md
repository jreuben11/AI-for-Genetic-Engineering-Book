# Chapter 492 - Economics and Portfolio Modelling

- [Risk-adjusted NPV and what the discount rate does](#risk-adjusted-npv-and-what-the-discount-rate-does)
- [The defect: rNPV cannot see decision quality](#the-defect-rnpv-cannot-see-decision-quality)
- [Portfolio construction under correlated risk](#portfolio-construction-under-correlated-risk)
- [Make versus buy](#make-versus-buy)
- [What a credible return estimate requires](#what-a-credible-return-estimate-requires)

Every claim that a computational method improves discovery is ultimately a claim about money: that it raises the probability of success, shortens a phase, lowers a cost, or widens the set of tractable targets, by enough to pay for itself. The financial models the industry uses to evaluate that claim have a specific structure, and that structure determines which improvements get funded. The structure also has a known defect that systematically disfavours exactly the kind of work this book describes.

## Risk-adjusted NPV and what the discount rate does

The industry standard is risk-adjusted net present value (rNPV): project the cash flows of a programme stage by stage, multiply each by the cumulative probability of reaching that stage, and discount to present value.

$$\text{rNPV} = \sum_{n} \frac{\left(\prod_{k \le n} p_k\right) C_n}{(1+r)^{t_n}}$$

Two parameters dominate. The discount rate $r$ compounds over the 10–15 years from discovery to launch, so revenue arriving in year 14 at a 12% cost of capital is worth about a fifth of its nominal value, while preclinical spend in year 1 is paid at close to face. This is the arithmetic reason discovery-stage improvements are hard to value: they move cash flows that are already discounted to near-irrelevance, unless they also move $p_k$.

The product $\prod p_k$ does the rest. Measured phase transition probabilities from Biomedtracker (reported 2024) put the overall likelihood of approval for an asset entering Phase I at 6.7% in 2023, down from 7.9% three years earlier, with Phase II at 28% and sharp variation by therapy area — 19.1% for haematology against 4.5% for respiratory, and 4.7% for oncology assets entering Phase I. Phase I success itself fell from above 75% in 2006–2008 to below 40%, largely reflecting a shift in what Phase I is used to decide.

Cohort-level returns follow. Deloitte's annual analysis of the largest biopharma cohort reports projected R&D internal rate of return of 10.1% in 2010, 1.5% in 2019, a low of 1.2% in 2022, 4.3% in 2023 and 7.0% in 2025 — the last figure falling to 2.9% once GLP-1 therapies are excluded — against average cost per asset rising from $1.19B in 2010 to $2.67B in 2025 from discovery to launch. An IRR of a few per cent against a cost of capital near 8–10% is the quantitative content of the phrase "productivity crisis", and it is the number any platform claim is implicitly offering to improve.

```python
import numpy as np

STAGES = [  # name, duration_years, cost_usd_m, p_success
    ("discovery",   2.5,   30.0, 0.70),
    ("preclinical", 1.5,   40.0, 0.60),
    ("phase1",      1.5,   60.0, 0.45),
    ("phase2",      2.5,  120.0, 0.28),
    ("phase3",      3.0,  400.0, 0.55),
    ("regulatory",  1.2,   50.0, 0.90),
]

def rnpv(stages=STAGES, peak_sales_m=800.0, years_to_peak=5.0,
         exclusivity_years=11.0, margin=0.35, discount=0.11):
    """rNPV in USD millions. Costs are incurred conditional on reaching the
    stage; revenue is conditional on approval."""
    t, cum_p, pv = 0.0, 1.0, 0.0
    for _, dur, cost, p in stages:
        pv -= cum_p * cost / (1 + discount) ** (t + dur / 2)
        t += dur
        cum_p *= p
    for yr in range(int(exclusivity_years)):
        ramp = min(1.0, (yr + 1) / years_to_peak)
        pv += cum_p * peak_sales_m * ramp * margin / (1 + discount) ** (t + yr + 0.5)
    return pv

def value_of_pos_improvement(stage_name, delta_p, **kw):
    """What an absolute improvement in one stage's probability is worth.
    This is the number a method claim must beat to be worth deploying."""
    bumped = [(n, d, c, min(p + delta_p, 1.0) if n == stage_name else p)
              for n, d, c, p in STAGES]
    return rnpv(bumped, **kw) - rnpv(STAGES, **kw)
```

Running `value_of_pos_improvement` across stages exposes the ranking that drives industrial priorities: an absolute improvement in Phase II probability is worth far more than the same absolute improvement in discovery, because Phase II failure destroys all prior spend and because the improvement multiplies through every later stage. A target-selection method that raises Phase II probability by a few points is therefore worth more than one that doubles hit-finding throughput, and the common complaint that pharma undervalues discovery-stage AI is in part a correct reading of this arithmetic.

## The defect: rNPV cannot see decision quality

The probability $p_k$ in rNPV is a historical average. It does not distinguish a correct decision to advance a good candidate from an incorrect decision to advance a bad one, and successive $p_k$ carry no logical link, so better information at stage $k$ does not raise $p_{k+1}$ in the model. The consequence, argued by Mellnik and Scannell (arXiv:2503.22117), is a model specification bias: rNPV can value a candidate but cannot value a *decision tool* — an assay, a biomarker, a model, a trial design — and so systematically under-prices investment in the thing that determines whether the candidates were any good.

Their alternative, the tripartite model, makes the decision tool explicit. A tool produces an observed result $\hat{\delta}$ around an unobserved true result $\delta$; $\delta$ is correlated with the candidate's ground-truth commercial and technical capacity $G$ with correlation $\rho$, the tool's **predictive validity**; and progression criteria are applied to $\hat{\delta}$ while value depends on $G$. Bayesian updating propagates the posterior over $G$ from each stage into the next as that stage's prior, which is the link rNPV lacks. rNPV is the special case $\rho = 0$: candidates pass stages, and the probability that $G$ exceeds the commercial threshold $G^*$ never moves, so no information is gained by progressing.

Three results from that model matter for anyone building or buying computational tools. Value depends on $\rho$ even when the probability of passing the test is held constant, so technical success and information gain are different quantities and should not be conflated. Improvements in $\rho$ are strongly non-linear in value: going from $\rho = 0.1$ to $0.2$ raises the probability of a positive return by about 18 percentage points, while $0.8$ to $0.9$ raises it by about 1.5 — the returns are concentrated at the low-validity end, which is where most preclinical models sit. And the value of improving an early-stage tool is capped by the predictive validity of the later-stage tools, because information gained early is discarded if the next filter is noise. That last point is the quantitative form of a standard objection to in-silico design campaigns: a high-quality generative model feeding a poorly predictive cell assay (Ch. 368) inherits the assay's validity, not its own.

## Portfolio construction under correlated risk

Standard portfolio logic says that $n$ independent programmes at probability $p$ have variance that falls as $1/n$, which is why a pipeline is held rather than a single asset. A discovery platform violates the independence assumption in a specific way: its programmes share a model, a target-selection heuristic, a chemistry, a delivery modality or a biological hypothesis, so their failures are correlated.

Under a single-factor structure where programme $i$ succeeds if a latent score $Z_i = \sqrt{\beta}\,F + \sqrt{1-\beta}\,\varepsilon_i$ clears a threshold, with $F$ a common factor (the platform is sound, the modality is deliverable, the target class is druggable) and $\beta$ the shared loading, the number of successes in $n$ programmes is overdispersed relative to binomial and the distribution becomes bimodal as $\beta \to 1$: either most programmes work or almost none do.

```python
from scipy.stats import norm

def platform_success_distribution(n, p, beta, draws=200_000, seed=0):
    """Successes across n programmes with correlation beta from a shared factor.
    beta=0 is the independent (binomial) case; beta=1 is all-or-nothing."""
    rng = np.random.default_rng(seed)
    thresh = norm.ppf(p)
    f = rng.standard_normal(draws)
    eps = rng.standard_normal((draws, n))
    z = np.sqrt(beta) * f[:, None] + np.sqrt(1 - beta) * eps
    return (z < thresh).sum(axis=1)

def capital_at_risk(n, p, beta, cost_per_programme_m, value_per_success_m,
                    quantile=0.05):
    """Downside of the portfolio at a given quantile. The mean is unchanged by
    beta; the tail is not, and the tail is what determines survivable size."""
    k = platform_success_distribution(n, p, beta)
    pnl = k * value_per_success_m - n * cost_per_programme_m
    return {"mean": pnl.mean(), "p05": np.quantile(pnl, quantile),
            "p_total_loss": float((k == 0).mean())}
```

The expected value is identical across $\beta$; only the tail changes. A platform company financing 12 programmes on the assumption of independence at $p = 0.3$ computes a negligible probability of zero successes; at $\beta = 0.5$ that probability is percentage-scale, and it is the probability that determines how much capital the company must hold and how it should be staged. The practical estimation problem is that $\beta$ is unobservable before the correlated failure happens, and the one proxy available at the start is how much of the pipeline rests on the same validated mechanism, the same delivery vehicle, and the same predictive model. Deliberate decorrelation — mixing modalities, mixing target classes, mixing in programmes whose success does not depend on the platform's central claim — buys tail protection at the cost of focus, and is the main structural decision in platform portfolio design.

A second correlation runs through the model itself. If a single foundation model scores every target and every candidate, its systematic errors are shared across the portfolio, and benchmark leakage (Ch. 14) converts into correlated commercial risk: programmes selected by a model whose apparent accuracy came from homology will fail together, in the same direction, for the same reason.

## Make versus buy

The recurring capital-allocation question for computational capability — build in-house, license, or buy per-use — reduces to three quantities. The first is the fraction of the capability's value that is specific to the organization's own data: a model trained on proprietary assay data at a scale no vendor can match is a build, and a structure predictor that any competitor can run at the same quality is a buy. The second is the rate at which the external capability improves, because a self-built tool must beat not today's external option but the external option at the time the programme reads out — a condition that in-house structure prediction has repeatedly failed. The third is whether the capability needs to be inside the decision loop; tools that must be retrained on fresh internal data each cycle and must be auditable for a regulatory filing (Ch. 417) are poor fits for per-use external consumption.

The tripartite framing gives the build decision its objective: the measurable deliverable is an increase in $\rho$ for a named decision, not a benchmark score. "Our model ranks higher on a public leaderboard" is not a claim about $\rho$; "retrospectively, programmes selected by this model reached Phase II at a higher rate under a prospective split" is, and only the second supports a valuation.

## What a credible return estimate requires

A return estimate for a discovery platform is credible when it states, at minimum: which decision the tool informs and at which stage; the baseline probability of success at that decision in the organization's own historical data, not an industry average; the measured improvement under a prospective or temporally split evaluation (Ch. 471) with its confidence interval; the discount rate and the cost of capital actually faced; the correlation assumption across the portfolio and its justification; and the sensitivity of the headline number to each of these. Estimates that report a single net present value, derive the probability improvement from a retrospective benchmark, and assume independent programmes are reporting the most favourable point in a wide distribution — the same failure, in a financial register, as a benchmark number reported without its split protocol.
