# Chapter 104 - Phylodynamics

- [The heterochronous coalescent](#the-heterochronous-coalescent)
- [Effective population size is not prevalence](#effective-population-size-is-not-prevalence)
- [Birth-death-sampling models](#birth-death-sampling-models)
- [Identifiability, with its scope stated](#identifiability-with-its-scope-stated)
- [Coalescent or birth-death](#coalescent-or-birth-death)
- [Molecular clocks in the epidemiological setting](#molecular-clocks-in-the-epidemiological-setting)
- [Root-to-tip regression is a diagnostic, not an estimator](#root-to-tip-regression-is-a-diagnostic-not-an-estimator)
- [Testing for temporal signal](#testing-for-temporal-signal)
- [Fast dating, and what it gives up](#fast-dating-and-what-it-gives-up)
- [Re from sequences, Rt from cases](#re-from-sequences-rt-from-cases)
- [BEAST-class practice and convergence](#beast-class-practice-and-convergence)
- [Where it fails](#where-it-fails)

When a pathogen accumulates substitutions on the same timescale over which it is transmitted between hosts, the genealogy of sampled infections carries information about the transmission process that generated it. Each transmission is a branching event; each recovery, death or diagnosis-with-isolation removes a lineage; each sequenced specimen is a tip. If substitutions are frequent enough that most transmissions separate genomes by at least one mutation, the tree's branching times are informative about transmission rates, and the tree becomes an epidemiological observation rather than only an evolutionary one.

The precondition has a name. A *measurably evolving population* is one "from which molecular sequences can be taken at different points in time, among which there are a statistically significant number of genetic differences" (Drummond et al., 2003, *Trends Ecol. Evol.* 18:481). The related *phylodynamic threshold* is the sampling duration needed for that to hold: at minimum, the time for one mutation to appear somewhere in the genome, which is the inverse of the product of genome length and substitution rate (Duchene et al., 2020, *Virus Evol.* 6:veaa061). For an influenza A genome of 13,500 nt at roughly 6 × 10<sup>-3</sup> subs/site/year that is about 4.5 days; for a hepatitis B virus genome of 3,200 nt at 1.5 × 10<sup>-5</sup> subs/site/year, about 20 years (Weber et al., bioRxiv 10.1101/2025.07.07.663495). Below the threshold sampling times calibrate nothing: rates and times are jointly unidentifiable from sequences alone (Ch. 93), and whatever the posterior reports comes from the prior.

Two model families turn a timed tree into epidemiological parameters, differing chiefly in what they assume about how infections came to be sampled. The coalescent treats sampling times as conditioning information and models only the coalescence of ancestral lineages; birth-death-sampling models treat sampling as a stochastic process with its own rate, and so extract information from the sample times themselves. The choice determines which parameters are identifiable, which surveillance artefacts become inferential bias, and what the output means.

## The heterochronous coalescent

Kingman's coalescent, its derivation, the sequentially Markov approximations and the interpretation of *N*<sub>e</sub> as an inverse pairwise coalescence rate are Ch. 97. The epidemiological version differs in one structural respect: tips do not sit at a single time. Serial sampling makes the number of extant lineages *A*(*t*) a step function that increases backwards in time at each sampling date and decreases at each coalescence, and the likelihood is that of a time-inhomogeneous point process whose hazard before time *t* is

$$r(t) = \binom{A(t)}{2}\frac{1}{N_e(t)},$$

an interval ending at a sampling event contributing only a survival term and one ending at a coalescence the hazard as well (Volz and Frost, arXiv:1408.6694). Nothing in this likelihood says why a sample was taken at a given moment, which is the coalescent's defining property here and its main defence.

The trajectory *N*<sub>e</sub>(*t*) is what the analyst must choose. The classical skyline plot sets *N*<sub>e</sub> piecewise-constant with one value per coalescent interval (Pybus, Rambaut and Harvey, 2000, *Genetics* 155:1429), which is unbiased and uselessly noisy. The Bayesian skyline plot groups contiguous intervals and estimates one size per group (Drummond et al., 2005, *Mol. Biol. Evol.* 22:1185); the skyride replaces the grouping with a Gaussian Markov random field smoothing prior on log *N*<sub>e</sub> (Minin, Bloomquist and Suchard, 2008, *Mol. Biol. Evol.* 25:1459); the skygrid puts the same field on a grid of fixed calendar times rather than on coalescent intervals, decoupling resolution from the accident of where coalescences fall and permitting multiple loci (Gill et al., 2013, *Mol. Biol. Evol.* 30:713). All four are priors, not estimators, and the differences between them are differences in what a flat posterior defaults to. Resolution still depends on how many coalescent events fall in each interval and on the smoothing: long intervals obscure demographic change, and short bottlenecks come back with gradual boundaries (Becker et al., bioRxiv 10.64898/2026.12.15.774226).

## Effective population size is not prevalence

A coalescent skyline estimates an inverse coalescence rate; converting that to a number of infections requires assumptions usually wrong in a specific direction.

Coalescence in an epidemic is driven by transmission, not by standing infection. For a deterministic compartmental model the pairwise coalescence rate is 2*f*(*t*)/*I*(*t*)<sup>2</sup>, with *f*(*t*) incidence and *I*(*t*) prevalence (Volz, 2012, *Genetics* 190:187). During early exponential growth incidence is proportional to prevalence, so the rate is proportional to 1/*I* and the skyline tracks prevalence up to a constant; once susceptible depletion breaks that proportionality the link fails, and a time transformation fitted during growth overestimates the number infected later (Frost and Volz, 2010, *Phil. Trans. R. Soc. B* 365:1879): "a single change in time scale cannot be used to estimate the number of infected individuals."

Variance in transmission makes the gap larger and the direction predictable. For an exchangeable forward model, *N*<sub>e</sub> = *N*/σ<sup>2</sup> with σ<sup>2</sup> the variance in offspring number (Kingman, 1982; applied to epidemiological models by Koelle and Rasmussen, 2012, *J. R. Soc. Interface* 9:997), so the pairwise coalescence rate is σ<sup>2</sup>/*N*. Superspreading is overdispersion in that distribution, conventionally a negative binomial with mean *R* and dispersion *r* (Lloyd-Smith et al., 2005, *Nature* 438:355). Didelot, Helekal and Roberts (arXiv:2501.17971) derive the pairwise coalescence probability per generation exactly for the negative binomial, and in the large-population limit it is (*r* + 1)/(*Nr*), against 1/*N* for Poisson offspring. At *r* = 0.1, within the range estimated for several respiratory pathogens, that is an eleven-fold inflation of the coalescence rate, hence an eleven-fold depression of *N*<sub>e</sub> relative to prevalence — not a correction absorbable into a nuisance scaling.

Strong overdispersion also breaks the binary-merger assumption outright. With a small infected population and a skewed offspring distribution, several sampled lineages can share one infector, and the correct ancestral process is a lambda-coalescent with multiple mergers. Such genealogies have been fitted to *Mycobacterium tuberculosis* outbreaks (Menardo, Gagneux and Freund, 2021, *Mol. Biol. Evol.* 38:290), to skyline estimation under multifurcations (Hoscheit and Pybus, 2019, *Virus Evol.* 5), and jointly with pathogen dating (Helekal, Koskela and Didelot, 2025, *Syst. Biol.* syaf003). Since the process depends on *N*/σ<sup>2</sup>, only that ratio is estimable, not *N* and σ<sup>2</sup> separately.

## Birth-death-sampling models

The birth-death-sampling (BDS) process runs forward from an origin at age *t*<sub>or</sub> with one lineage. Each lineage branches at rate λ, dies at rate μ, and is sampled at rate ψ; at the present, surviving lineages are sampled with probability ρ (Kendall, 1948, *Ann. Math. Stat.* 19:1; Stadler, 2009, *J. Theor. Biol.* 261:58; Stadler, 2010, *J. Theor. Biol.* 267:396). Branching is transmission, death is recovery or host death, sampling is diagnosis with sequencing. The reproduction number is derived, *R*<sub>e</sub> = λ/(μ + ψ), and the working parameterisation replaces (λ, μ, ψ) by *R*<sub>e</sub>, the become-uninfectious rate δ = μ + ψ, and the sampling proportion *s* = ψ/(μ + ψ) (Louca et al., 2021, *Mol. Biol. Evol.* 38:4010).

A sampled lineage may or may not be removed from the process. Removal on sampling (removal probability *r* = 1) models a disease where diagnosis reliably ends transmission, as assumed for HIV; *r* = 0 is the fossilised birth-death (FBD) model, which lets a sampled infection go on transmitting and so permits *sampled ancestors*, tips that are direct ancestors of other tips (Gavryushkina et al., arXiv:1406.4573). For influenza or SARS-CoV-2 without isolation, *r* = 0 is realistic, and the distinction decides the identifiability result below.

The birth-death skyline (BDSKY) makes λ, μ and ψ piecewise-constant on user-specified intervals, so *R*<sub>e</sub> becomes a step function through time (Stadler et al., 2013, *Proc. Natl. Acad. Sci. U.S.A.* 110:228). Interval boundaries are a modelling choice, not an inference: the fitted trajectory can only change where the analyst allowed it to. The multi-type birth-death model (bdmm) extends this to structured populations with migration between demes (Kühnert et al., 2016, *Mol. Biol. Evol.* 33:2102).

The likelihood on a timed tree is a pruning recursion. Let *E*(*t*) be the probability that a lineage alive at age *t* leaves no sample, satisfying

$$\frac{dE}{dt} = -(\lambda + \mu + \psi)E + \lambda E^2 + \mu, \qquad E(0) = 1 - \rho,$$

and let *D*(*t*) be the density of the subtree below a lineage at age *t*, satisfying d*D*/d*t* = (2λ*E*(*t*) − λ − μ − ψ)*D*. A serially sampled tip contributes *D* = ψ, a branching node combines its children as *D* = λ*D*<sub>a</sub>*D*<sub>b</sub>, and the tree density is *D*(*t*<sub>or</sub>)/(1 − *E*(*t*<sub>or</sub>)), conditioning on at least one sample (MacPherson et al., 2022, *Syst. Biol.* 71:172). For constant rates *E* has a closed form and the branch factor is a one-dimensional quadrature.

```python
import numpy as np

def bds_extinction(t, lam, mu, psi, rho=0.0):
    """P(a lineage at age t leaves no sample) under constant-rate BDS."""
    c1 = np.sqrt((lam - mu - psi) ** 2 + 4.0 * lam * psi)
    c2 = -(lam - mu - 2.0 * lam * rho - psi) / c1
    e = np.exp(-c1 * np.asarray(t, float))
    num = e * (1.0 - c2) - (1.0 + c2)
    den = e * (1.0 - c2) + (1.0 + c2)
    return (lam + mu + psi + c1 * num / den) / (2.0 * lam)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(96)

def _branch_log_factor(t0, t1, lam, mu, psi):
    """log D(t1) - log D(t0) = int_{t0}^{t1} [2*lam*E(s) - lam - mu - psi] ds."""
    half, mid = 0.5 * (t1 - t0), 0.5 * (t1 + t0)
    s = mid + half * _GL_X
    quad = half * np.sum(_GL_W * (2.0 * lam * bds_extinction(s, lam, mu, psi)))
    return quad - (lam + mu + psi) * (t1 - t0)

def bds_loglik(parent, time, t_or, lam, mu, psi):
    """Log-density of a timed tree under BDS with removal on sampling and
    rho = 0, conditioned on at least one sample. `time` is age before present;
    tips are 0..n-1, parent[root] < 0. Constant factors independent of the
    parameters (tree-labelling conventions) are omitted."""
    children = [[] for _ in parent]
    for c, p in enumerate(parent):
        if p >= 0:
            children[p].append(c)
    logD = np.full(len(parent), -np.inf)
    for u in np.argsort(time):                       # youngest first = postorder
        if children[u]:
            a, b = children[u]
            logD[u] = np.log(lam) + logD[a] + logD[b]
        else:
            logD[u] = np.log(psi)                    # serially sampled tip
        t_up = t_or if parent[u] < 0 else time[parent[u]]
        logD[u] += _branch_log_factor(time[u], t_up, lam, mu, psi)
    root = int(np.flatnonzero(np.asarray(parent) < 0)[0])
    return logD[root] - np.log1p(-bds_extinction(t_or, lam, mu, psi))
```

The sampling rate ψ makes this model powerful and fragile at once. Because sample times are data under BDS rather than conditioning information, the sequence of tip ages is itself informative about λ and μ — so informative that birth and death rates can be estimated from the sample times with no genealogy at all, provided the sampling model is right (Volz and Frost, arXiv:1408.6694), which is where most of BDSKY's apparent precision relative to the coalescent comes from. In practice ψ, or equivalently *s*, is weakly identified from the tree and so is fixed or given a tight prior from the ratio of sequenced genomes to notified cases (Ch. 102). That prior then determines *R*<sub>e</sub>.

## Identifiability, with its scope stated

Louca and Pennell (2020, *Nature* 580:502) showed that for the generalised birth-death model with arbitrary time-varying λ(τ) and μ(τ), fitted to an *extant timetree* — all tips at the present, no sampling through time — there exist infinitely many alternative (λ\*, μ\*) pairs giving exactly the same distribution of reconstructed trees. Congruent scenarios share a *pulled speciation rate* and a *pulled diversification rate*, cannot be told apart by any amount of data, and cannot be separated by model selection, since the congruence class contains members of every degree of apparent complexity. Kubo and Iwasa (1995, *Evolution* 49:694) had the result two decades earlier.

Louca, McLaughlin, MacPherson, Joy and Pennell (2021, *Mol. Biol. Evol.* 38:4010) extended it to the serially sampled epidemiological case with removal on sampling. The likelihood of any timed tree under a BDS scenario is "entirely determined by only two model parameters, called the pulled speciation rate ... and pulled sampling rate", and two scenarios are congruent exactly when they share the pulled speciation rate and the pulled diversification rate $\tilde r = \lambda - \mu - \psi + \lambda^{-1}\,d\lambda/d\tau$. From any (λ, μ, ψ) and any alternative ψ\*, a congruent scenario follows from λ\* = λψ/ψ\* and the pulled-rate equalities. Their fitted models on timetrees of more than 50,000 tips matched the lineages-through-time curves almost perfectly and passed three parametric-bootstrap adequacy tests, while recovering rate profiles "nearly always very different from the true profiles". None of *R*<sub>e</sub>, δ or *s* is congruence-invariant.

The constant-rate case is a corollary, and it can be checked directly. Applying the congruent transform with dλ/dτ = 0 leaves the BDS log-density numerically unchanged while *R*<sub>e</sub> moves by a factor of three:

```python
rng = np.random.default_rng(11)
# any timed tree will do; `serial_coalescent` is defined in the next section
sample_ages = rng.uniform(0.0, 2.0, 80)
parent, time = serial_coalescent(sample_ages, Ne=1.0, rng=rng)
root = int(np.flatnonzero(parent < 0)[0])
t_or = time[root] * 1.05

lam, mu, psi = 3.0, 0.5, 0.5
base = bds_loglik(parent, time, t_or, lam, mu, psi)
print(f"lam={lam} mu={mu} psi={psi}  Re={lam / (mu + psi):.3f}  logL={base:.6f}")
for psi_star in (0.4, 0.2, 0.1):
    lam_star = lam * psi / psi_star                      # pulled speciation rate
    mu_star = lam_star - psi_star - lam + mu + psi       # pulled diversification
    ll = bds_loglik(parent, time, t_or, lam_star, mu_star, psi_star)
    print(f"  psi*={psi_star:4.2f} lam*={lam_star:6.3f} mu*={mu_star:6.3f} "
          f"Re*={lam_star / (mu_star + psi_star):.3f} dlogL={ll - base:+.1e}")
# Re = 3.000; Re* = 2.143, 1.364, 1.154; dlogL within 4e-14 at every point.
```

Two qualifications keep this from becoming nihilism, and both come from the papers themselves.

First, the scope is removal on sampling. Truman, Vaughan, Gavryushkin and Gavryushkina (2025, *Syst. Biol.* 74:112) prove that the time-dependent FBD model — the same process with *r* fixed to zero, so that sampled lineages remain and sampled ancestors are possible — *is* identifiable for arbitrary Lebesgue-integrable rate functions, provided ψ(*t*) > 0 almost everywhere. Their explanation is mechanical: a lineage surviving sampling can be sampled again, and the intervals between repeat samplings pin ψ, whereas under guaranteed removal "it becomes impossible to distinguish between scenarios with low sampling rate and many unobserved lineages and high sampling rate with few unobserved lineages." Their Corollary 3.1 extends identifiability to any *fixed* removal probability not equal to one; their Theorem 3.3 shows that estimating a time-varying removal probability *alongside* the rates is again unidentifiable. Where ψ is zero over an interval, identifiability fails there unless the rates are piecewise polynomial — Legried and Terhorst's result for extant trees (2022, *Proc. Natl. Acad. Sci. U.S.A.* 119:e2119513119; 2023, *J. Theor. Biol.* 568:111520). For diseases without reliable isolation, then, the realistic model is the identifiable one, and the much-cited unidentifiability attaches to the HIV-style removal assumption.

Second, external information closes the gap. Louca et al. prove that if either λ or ψ is known over the whole study period the remaining parameters become asymptotically identifiable, since a congruence class contains at most one scenario with a given λ or ψ; fixing ψ to its true profile recovered the true scenarios in their maximum-likelihood tests. *Concentrated sampling attempts* — short, high-intensity random sampling bursts, brief relative to 1/λ and 1/μ and large relative to the number of new infections in the window — partly resolve congruencies, making this a question of surveillance design (Ch. 102) rather than of statistics. Dieselhorst and Stadler (arXiv:2604.17926) prove that if the number of *hidden* birth events along each branch were known, time-dependent birth-death models become fully identifiable under extant sampling, serial sampling or both, and that under "burst" models in which substitutions accumulate at transmission the sequence data carry that information. Kopperud, Magee and Höhna (2023, *Proc. Natl. Acad. Sci. U.S.A.* 120:e2208851120) show that some features, notably rapid rate change, survive nonidentifiability. What cannot be defended is estimating all three time-varying rates from a tree alone under removal on sampling and reporting the result as an epidemiological history.

## Coalescent or birth-death

Volz and Frost (arXiv:1408.6694) ran the comparison that settles the practical question. Under homochronous sampling, where sample times carry no information, coalescent and BDS estimators of the birth rate were nearly interchangeable: the Pearson correlation between their maximised log-likelihoods was 99.6%, and both showed little bias. Under serial sampling with a *misspecified* sampling process, BDS failed badly. With a sampling rate declining as e<sup>αt</sup>, α = −0.44, the BDS birth-rate estimate was biased downwards by 0.23 (95% CI −0.249 to −0.221) while the coalescent estimate had no detectable bias; with an increasing sampling rate and a 50% sample fraction, the BDS bias was +0.46 (95% CI 0.446 to 0.492). The dangerous part is that an exponentially changing sampling rate leaves sample times that "still appear as though [they] arise from an exponentially increasing population": nothing in the data warns that the sampling model is wrong.

The coalescent is not immune — it is only agnostic. Its robustness comes from conditioning on sample times, which means it ignores whatever information they hold and cannot correct for preferential sampling in which sampling intensity tracks prevalence. Joint models of sampling and coalescence recover both (Karcher et al., arXiv:1510.00775; Cappello and Palacios, arXiv:2009.02307), and BEAST X implements coalescent models correcting for preferential sampling through time (Baele et al., 2025, *Nat. Methods* 22:1653). Birth-death models buy precision with a sampling model that must be approximately right; coalescent models buy robustness by discarding the sample times.

## Molecular clocks in the epidemiological setting

Converting substitutions to time requires a clock. The strict clock assigns one rate to every branch. The uncorrelated relaxed clock draws each branch rate independently from a lognormal or exponential distribution (Drummond et al., 2006, *PLoS Biol.* 4:e88), handling overdispersion without positing where it sits in the tree. Random local clocks place a small number of rate changes on branches and infer how many and where (Drummond and Suchard, 2010, *BMC Biol.* 8:114); BEAST X replaces this with a "tractable and interpretable shrinkage-based local clock model" using Hamiltonian Monte Carlo in increment space, alongside continuous random-effects and mixed-effects relaxed clocks and a time-dependent rate model with epoch structure (Baele et al., 2025). Three failure modes matter more than the choice among them.

Rate estimates depend on the timescale over which they are measured, with short-timescale estimates exceeding long-timescale ones (Ho et al., 2005, *Mol. Biol. Evol.* 22:1561; Duchene, Holmes and Ho, 2014, *Proc. R. Soc. B* 281:20140732; Meyer et al., 2015, *Virus Evol.* 1:vev006). Ghafari et al. (2022, *Mol. Biol. Evol.* 39:msac009; preprint medRxiv 10.1101/2021.07.27.21261148) localised the mechanism for SARS-CoV-2 and 2009 pandemic H1N1: inferred mean rates declined by about 50% and 100% respectively over the first year, driven entirely by terminal branches, whose substitution rate exceeded that of internal branches by a factor the abstract gives as 2-4 and the Results as 2-5 — about fourfold for SARS-CoV-2, twofold for pH1N1 HA. Terminal-branch rate correlated with the number of segregating low-frequency non-neutral sites (*R*<sup>2</sup> = 0.74 and 0.53), identifying incompletely purged deleterious polymorphism as the cause; the internal-branch rate showed no decay. A rate borrowed from a decade-long study will therefore date a four-week outbreak too old, and one borrowed from a four-week outbreak will date a decade too young.

The clock rate is a global scaling, so misspecifying it rescales every time in the tree together: the TMRCA, internal node dates and the interval boundaries at which a birth-death skyline reports *R*<sub>e</sub> all move by the same factor, and the *R*<sub>e</sub> estimates shift with them because δ and ψ are rates per unit time. A posterior conditioned on a fixed wrong rate is narrow and wrong, and nothing internal to the analysis reveals it.

The prior does the work when the data do not. Weber et al. (bioRxiv 10.1101/2025.07.07.663495) simulated HBV-like data at sampling windows from 0 to 100 times the expected phylodynamic threshold under nine priors on the mean clock rate. With the prior centred on the truth, bias was near zero at every window; with a prior mean ten times too low and a narrow 95% interval, bias was −0.86 at every window up to ten times the threshold and still −0.22 at a hundred times. Downward-biased priors are the more damaging, because total divergence divided by the sampling window bounds the rate from above while nothing bounds it from below — and the defaults in current software, a uniform distribution on (0, ∞) or the CTMC rate reference prior, both favour low rates. Rather than weak temporal signal biasing the rate downwards and the tree height upwards as usually expected, a narrow sampling window "may simply lend more influence to the prior", whichever way the prior points.

Tree priors leak into dates by the same route. Becker et al. (bioRxiv 10.64898/2026.12.15.774226) show the coalescent prior's influence on node heights falling monotonically with *N*<sub>e</sub> and with molecular signal. Under simulated fast exponential growth with low signal, median absolute relative root-height error was 0.25 with a misspecified constant-size prior against 0.11 with a skyline, and in roughly half of replicates the skyline's 95% HPD contained the true root age while the constant-size interval did not. For the SARS-CoV-2 Alpha wave in the UK the constant-size and skygrid root-date HPDs did not overlap, and the two tree sets gave different downstream growth-rate and lineage-fitness conclusions. Ignoring population structure in the tree prior similarly inflates clock-rate and root-age estimates (Möller, du Plessis and Stadler, 2018, *Proc. Natl. Acad. Sci. U.S.A.* 115:4200).

## Root-to-tip regression is a diagnostic, not an estimator

The oldest check for temporal signal regresses each tip's root-to-tip divergence on its sampling date. The slope estimates a clock rate, the *x*-intercept the root date, and the *R*<sup>2</sup> is read as clocklikeness (implemented for global and local clocks in Clockor2, Featherstone et al., 2024, *Syst. Biol.* 73:623). Its statistics are invalid for a structural reason: tips share ancestry, so internal branches are traversed by many root-to-tip paths and the residuals are correlated. Under a Poisson clock at rate μ over *L* sites, the covariance of two tips' per-site divergences is μ/*L* times the time from the root to their MRCA — the shared path length — giving a matrix with large off-diagonal entries, not a scalar times the identity.

```python
import numpy as np

def serial_coalescent(sample_times, Ne, rng):
    """Heterochronous coalescent, constant Ne. `sample_times` are tip ages
    (0 = most recent). Returns (parent, time) with tips 0..n-1, internal nodes
    n..2n-2, parent[root] = -1, and `time` in the same age units."""
    n = len(sample_times)
    order = np.argsort(sample_times)
    parent = np.full(2 * n - 1, -1, dtype=int)
    time = np.zeros(2 * n - 1)
    time[:n] = sample_times
    active, nxt, t, node = [], 0, 0.0, n
    while nxt < n or len(active) > 1:
        t_sample = sample_times[order[nxt]] if nxt < n else np.inf
        k = len(active)
        t_coal = t + rng.exponential(2.0 * Ne / (k * (k - 1))) if k >= 2 else np.inf
        if t_coal < t_sample:
            i, j = rng.choice(k, 2, replace=False)
            a, b = active[i], active[j]
            time[node] = t_coal
            parent[a] = parent[b] = node
            active = [x for x in active if x != a and x != b] + [node]
            node, t = node + 1, t_coal
        else:
            active.append(int(order[nxt]))
            nxt, t = nxt + 1, t_sample
    return parent, time

def path_to_root(parent, i):
    p = [i]
    while parent[p[-1]] >= 0:
        p.append(parent[p[-1]])
    return p

def mrca_time_matrix(parent, time, n):
    anc = [set(path_to_root(parent, i)) for i in range(n)]
    paths = [path_to_root(parent, i) for i in range(n)]
    T = np.zeros((n, n))
    for i in range(n):
        T[i, i] = time[i]
        for j in range(i + 1, n):
            T[i, j] = T[j, i] = next(time[u] for u in paths[i] if u in anc[j])
    return T

rng = np.random.default_rng(11)
n, Ne, mu, L = 80, 1.0, 1e-3, 10_000
ages = rng.uniform(0.0, 2.0, n)
parent, time = serial_coalescent(ages, Ne, rng)
root = int(np.flatnonzero(parent < 0)[0])

counts = np.zeros(len(parent))                       # strict clock, Poisson
for c, p in enumerate(parent):
    if p >= 0:
        counts[c] = rng.poisson(mu * L * (time[p] - time[c]))
div = np.array([counts[path_to_root(parent, i)].sum() for i in range(n)]) / L
X = np.column_stack([np.ones(n), -ages])             # calendar date of sampling

beta, *_ = np.linalg.lstsq(X, div, rcond=None)
resid = div - X @ beta
XtXi = np.linalg.inv(X.T @ X)
se_naive = np.sqrt((resid @ resid) / (n - 2) * XtXi[1, 1])
r2 = 1.0 - (resid @ resid) / ((div - div.mean()) @ (div - div.mean()))

shared = time[root] - mrca_time_matrix(parent, time, n)
Sigma = (mu / L) * shared                            # Poisson clock covariance
se_true = np.sqrt((XtXi @ X.T @ Sigma @ X @ XtXi)[1, 1])
Si = np.linalg.inv(Sigma)
A = np.linalg.inv(X.T @ Si @ X)
beta_gls = A @ X.T @ Si @ div

iu = np.triu_indices(n, 1)
print("corr(resid_i*resid_j, shared path):",
      round(float(np.corrcoef(np.outer(resid, resid)[iu], shared[iu])[0, 1]), 3))
print(f"OLS slope {beta[1]:.3e}  naive SE {se_naive:.2e}  true SE {se_true:.2e}"
      f"  ratio {se_true / se_naive:.2f}")
print(f"GLS slope {beta_gls[1]:.3e}  SE {np.sqrt(A[1, 1]):.2e}  R2 {r2:.3f}")
# corr 0.385; OLS slope 8.14e-04, naive SE 5.95e-05, true SE 1.60e-04, ratio 2.69
# GLS slope 8.62e-04, SE 1.04e-04, R2 0.705; true rate 1.00e-03
```

The residual products correlate with shared ancestry at 0.385, and the ordinary least-squares standard error understates the estimator's true standard error by a factor of 2.69 — a confidence interval 2.7 times too narrow, and a *p*-value wrong by the corresponding amount, from a simulation under the very model the regression assumes. The point estimate is usable as an order-of-magnitude check; the *R*<sup>2</sup>, interval and significance are not. Duchene et al. (2020, *Mol. Biol. Evol.* 37:3363) show the same empirically: on data simulated at 5 × 10<sup>-3</sup> subs/site/unit time with high among-lineage rate variation, a relaxed clock's 95% HPD of 2.15 × 10<sup>-3</sup> to 1.90 × 10<sup>-2</sup> contained the truth while the regression slope was 2.22 × 10<sup>-2</sup>. The regression is also uninformative under local clocks, since it assumes one mean rate.

## Testing for temporal signal

The date-randomisation test permutes sampling times across tips, re-estimates the rate under each permutation, and declares temporal signal when the real estimate falls outside the permutation distribution (Duchêne et al., 2015, *Mol. Biol. Evol.* 32:1895; Murray et al., 2016, *Methods Ecol. Evol.* 7:80). Three weaknesses are known: the permutations are not a well-defined null, since whether one date assignment differs from random assignments is not the question of whether dates calibrate the clock; distinct permutations are few when sampling times are few; and phylo-temporal clustering, where sequences come from a handful of dates and form monophyletic groups, misleads the test and biases rate estimates upwards even where signal is genuinely present.

Bayesian evaluation of temporal signal (BETS) replaces the permutation with a model comparison: the marginal likelihood of the data with the real sampling times against that with tips constrained to be contemporaneous, the rate being fixed in the isochronous model since rate and time are then unidentifiable (Duchene et al., 2020, *Mol. Biol. Evol.* 37:3363). It handles few sampling times and tests the whole model including clock and tree prior. On simulations with a high rate and wide sampling window, generalised stepping-stone and nested sampling classified 10 of 10 datasets correctly even at a lognormal relaxed-clock standard deviation of 1.0, with log Bayes factors of at least 90. At a low rate (10<sup>-5</sup> subs/site/unit time, 4-13 variable sites), sensitivity and specificity fell to 0.68 and 0.85 at a wide window and 0.68 and 0.45 at a narrow one; a log Bayes factor cut-off of 3 gave specificity 0.95 at the cost of sensitivity 0.43 and 0.0 respectively. BETS detected no temporal signal in a coronavirus dataset or in HBV with two sixteenth-century ancient genomes.

BETS is itself prior-sensitive. Tay, Kocher and Duchene (2024, *PLoS Comput. Biol.* 20:e1012371) show that the prior on *N*<sub>e</sub> changes which model is selected, not merely the Bayes factor's magnitude: for Powassan virus an exponential prior favoured excluding sampling times while gamma and lognormal priors supported temporal signal, and in signal-free simulations those two produced frequent type I errors. The mechanism is *tree extension*: including sampling times in signal-free data inflates the root height until the sampling window is a negligible fraction of the tree, at which point the heterochronous tree is effectively ultrametric and the marginal likelihood can prefer it. Hard bounds on root height prevented it. Weber et al. argue that "assessing prior sensitivity is more important than the outcome of tests of temporal signal".

## Fast dating, and what it gives up

Full joint Bayesian inference is often unaffordable, and two estimators dominate the fast path. Least-squares dating fits node dates by minimising a weighted least-squares criterion on a fixed topology with branch lengths in substitutions (To, Jung, Lycett and Gascuel, 2016, *Syst. Biol.* 65:82); LSD2 is the production implementation, wired into IQ-TREE as `--date` (Minh et al., 2020, *Mol. Biol. Evol.* 37:1530). TreeTime alternates ancestral sequence reconstruction with branch-length and date optimisation under an autocorrelated relaxed clock with a normal prior, chosen because it gives "an exact and linear time solution for the maximum-likelihood substitution rates" (Sagulenko, Puller and Neher, 2018, *Virus Evol.* 4:vex042); it also maximises a coalescent likelihood with a piecewise-linear coalescence-rate history and derives node-date confidence intervals from marginal reconstruction. `treedater` (Volz and Frost, 2017, *Virus Evol.* 3:vex025) and BactDating (Didelot et al., 2018, *Nucleic Acids Res.* 46:e134) fill the same niche.

What they give up is accuracy on divergent data. TreeTime's own benchmarks report that it and LSD "tended to underestimate the rates" when branches are long, with BEAST remaining accurate, which the authors attribute to maximum-likelihood sequence assignment underestimating branch lengths; their iterative procedures "are not expected to be accurate for trees were many sites are saturated". A few thousand tips date in minutes rather than days. The two-step workflow — date a fixed tree, then fit a phylodynamic model to it — also silently applies different demographic assumptions at each step.

```bash
# Least-squares dating on a fixed ML topology, with outlier removal.
iqtree3 -s aln.fasta -m GTR+F+R4 -T AUTO --prefix ml
lsd2 -i ml.treefile -d dates.tsv -s 29903 -o lsd -e 3 -f 100 -r a

# Equivalent inside IQ-TREE, with 95% CIs from 100 date resamplings.
iqtree3 -s aln.fasta -m GTR+F+R4 --date dates.tsv --date-ci 100 \
        --date-outlier 3 --prefix iqdate

# TreeTime: dates, a clock-rate estimate and a skyline, with outlier filtering.
treetime --aln aln.fasta --tree ml.treefile --dates dates.csv \
         --coalescent skyline --clock-filter 3 --covariation --outdir tt

# BEAST X / BEAST 2: multiple independent chains, then pooled summaries.
for seed in 1 2 3 4; do
  beast -beagle_GPU -seed $seed -prefix run$seed analysis.xml &
done; wait
loganalyser -burnin 10000000 run*.log > ess.txt
logcombine -burnin 10000000 -resample 100000 run*.trees > pooled.trees
treeannotator -heights ca -burnin 0 pooled.trees mcc.tree
```

## Re from sequences, Rt from cases

Sequence-derived and case-derived reproduction numbers answer different questions and need not agree. BDSKY's *R*<sub>e</sub> is a property of the transmission process reconstructed from sampled infections; the renewal-equation estimate from EpiEstim (Cori et al., 2013, *Am. J. Epidemiol.* 178:1505) is a property of ascertained incidence given an assumed serial-interval distribution. Changes in testing policy move the second without moving the first, and changes in sequencing policy the reverse.

Are et al. (medRxiv 10.1101/2025.09.25.25336592) simulated outbreaks with a known true *R*<sub>t</sub>, generating a genome per infection and a full line list, then compared BDSKY in BEAST 2.7 against EpiEstim. Under their optimum sampling scenario the case-count estimate was consistently better aligned with the truth and BDSKY had higher RMSE for every outbreak; the sequence-based estimate underestimated *R*<sub>t</sub> early and overestimated it later, and more sequences did not reliably help. Their conclusion that sequence estimates are preferable when data are "sparse and unreliable" rests on the scenarios with changing testing intensity, since under uniform 10% downsampling they report the case-count estimate still closer to the truth. The sequence-based estimate is insensitive to the ascertainment changes that corrupt case-based *R*<sub>t</sub>, and sensitive instead to the sequencing-intensity changes that corrupt the sampling model. Joint inference from both streams through particle filtering is the response (EpiFusion, bioRxiv 10.1101/2023.12.18.572106).

Model misspecification biases *R*<sub>e</sub> in a consistent direction. Xie, Gascuel and Zhukova (bioRxiv 10.64898/2026.05.07.26352661) simulated trees under all combinations of superspreading, an exposed (incubating) class and contact tracing, then estimated *R*<sub>e</sub> with the plain BD model and with deep-learning estimators for the richer models. The maximum-likelihood BD estimator's mean relative error on *R*<sub>e</sub> rose from 3% on BD data to 18% with incubation, 29% with incubation plus superspreading and 30% with contact tracing added; relative bias fell from 0% to −12%, −29% and −30%, and 95% CI coverage collapsed from 100% to 7%. Across their settings the underestimate of *R*<sub>e</sub> is 10-50%, erring toward concluding that an epidemic is controlled when it is not — the same direction Park and Koelle (2026, *Epidemics* 55:100910) report for generation-interval misspecification. Richer estimators on simple data returned the correct nulls with wider intervals, so no model-selection step is needed. Their sharpest finding concerns large trees: for mismatched estimators, increasing tree size narrowed intervals without reducing error, so "mismatched estimators become more and more certain in their biased predictions." Tree-encoding neural estimators now cover models with no closed-form likelihood at all (Ch. 98; Voznica et al., bioRxiv 10.1101/2021.03.11.435006; PhyloCNN, Perez and Gascuel, 2025, *Syst. Biol.* syaf082).

## BEAST-class practice and convergence

BEAST 1 and BEAST 2 are MCMC engines over trees and parameters (Ch. 93); the phylodynamic model enters as a tree prior, specified in XML, the skygrid and the episodic birth-death-sampling model being the workhorses. BDSKY in BEAST 2 exposes its parameterisation directly:

```xml
<distribution id="BDSKY" spec="beast.base.evolution.speciation.BirthDeathSkylineModel"
              tree="@Tree" origin="@origin" conditionOnSurvival="true">
  <reproductiveNumber spec="RealParameter" dimension="6" value="2.0"/>
  <becomeUninfectiousRate spec="RealParameter" dimension="1" value="36.5"/>
  <!-- Sampling proportion is fixed from the ratio of sequenced genomes to
       notified cases (Ch. 102); estimating it with Re and delta is what the
       congruence result forbids. Zero before the first sequenced case. -->
  <samplingProportion spec="RealParameter" dimension="2" value="0.0 0.08"
                      estimate="false"/>
  <reverseTimeArrays spec="BooleanParameter" value="false false true false"/>
  <removalProbability spec="RealParameter" value="0.0" estimate="false"/>
</distribution>
```

Operators and their weights determine mixing more than any other implementation choice. The tree operators — subtree-prune-regraft, Wilson-Balding, narrow and wide exchange, node-height scalers — must be weighted against the parameter operators so the chain explores topology and times together, and an up-down operator scaling the clock rate against node heights in opposite directions is what lets a chain move along the rate-time ridge rather than crawl across it. BEAST X replaces univariate Metropolis-Hastings kernels with Hamiltonian Monte Carlo using linear-time gradients from paired pre- and post-order traversals, reporting minimum-ESS-per-unit-time gains of 277× for the birth-death model, 16-34× for molecular clocks and up to 400× for continuous traits, with the caution that these "speedups are indicative and can be sensitive to the size" of the dataset and the tuning (Baele et al., 2025).

Convergence is where published phylodynamic analyses most often fail, and the ESS > 200 rule of thumb does not hold. ESS is a property of one continuous parameter in one chain, and the tree topology is neither. Brusselmans et al. (arXiv:2402.11657) applied topological diagnostics to the Ebola virus analysis of Dudas et al. (2017) and an HIV phylogeography dataset. In the Ebola posterior, pooled from three replicate runs, the root-height trace was well-mixed with satisfactory ESS while the tree-length trace — rarely logged — showed three distinguishable subsamples and an ESS of 20; topological ESS on the combined sample fell as low as 2 under split-based metrics while the individual runs each sat near 280-333. For the HIV sample, 51% of splits had ESS above 200 and 22% above the stricter cut-off of 625 proposed by Fabreti and Höhna, and the two runs were indistinguishable in the topology trace yet clearly separated in the pairwise-distance heatmap.

The only diagnostic that catches this is replication. ESS on a trace is still worth computing, and is a short calculation from the autocorrelation function.

```python
import numpy as np

def autocorr(x):
    """Normalised autocorrelation of a trace, by FFT. rho[0] == 1."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * 2 ** int(np.ceil(np.log2(n))))
    ac = np.fft.irfft(f * np.conjugate(f))[:n]
    return ac / ac[0]

def ess_geyer(x):
    """Geyer's initial positive sequence estimator: sum adjacent autocorrelation
    pairs until the first non-positive pair (Geyer, 1992, Stat. Sci. 7:473)."""
    rho, n, m, total = autocorr(x), len(x), 1, 0.0
    while 2 * m + 1 < n:
        g = rho[2 * m - 1] + rho[2 * m]
        if g <= 0.0:
            break
        total += g
        m += 1
    return n / (1.0 + 2.0 * total)

def ess_cut(x, cut=0.05):
    """Tracer's rule: sum rho_k until it first falls below `cut`."""
    rho, total = autocorr(x), 0.0
    for k in range(1, len(x)):
        if rho[k] < cut:
            break
        total += rho[k]
    return len(x) / (1.0 + 2.0 * total)

def split_rhat(chains):
    """Split-Rhat across independent chains, each halved to expose drift."""
    s = [c[: len(c) // 2] for c in chains] + [c[len(c) // 2 :] for c in chains]
    n = min(len(c) for c in s)
    s = np.array([c[:n] for c in s])
    W = s.var(axis=1, ddof=1).mean()
    B = n * s.mean(axis=1).var(ddof=1)
    return np.sqrt(((n - 1) / n * W + B / n) / W)

rng = np.random.default_rng(0)
for phi in (0.9, 0.99, 0.999):                 # AR(1): ESS = n(1-phi)/(1+phi)
    n = 20_000
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1.0 - phi ** 2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    print(f"phi={phi:<6} exact={n * (1 - phi) / (1 + phi):8.1f}"
          f"  geyer={ess_geyer(x):8.1f}  cut={ess_cut(x):8.1f}")
# phi=0.9    exact=  1052.6  geyer=   943.9  cut=   970.0
# phi=0.99   exact=   100.5  geyer=    85.1  cut=    94.2
# phi=0.999  exact=    10.0  geyer=    20.4  cut=    20.5   <- estimator unusable here

good = [rng.standard_normal(5000) for _ in range(3)]
stuck = rng.standard_normal(5000) + 3.0        # one chain in a second mode
print("Rhat, all mixing  :", round(split_rhat(good + [rng.standard_normal(5000)]), 3))
print("Rhat, one off-mode:", round(split_rhat(good + [stuck]), 3))
print("per-chain ESS of the off-mode chain:", round(ess_geyer(stuck)))
# 1.0 / 1.714 / 5000
```

Two features of that output matter. A chain stuck in the wrong mode mixes perfectly within it, so its per-chain ESS equals the full chain length of 5,000 while split-R̂ across four chains is 1.714: no ESS threshold detects pseudo-convergence, because ESS measures autocorrelation within whatever the chain is exploring, not whether that is the posterior. And at φ = 0.999, where the true ESS is 10, both estimators return about 20 — an ESS estimate near the acceptance threshold is itself too noisy to accept on. Run several chains from different starting trees, prefer a few long runs to many short ones, and compute topological diagnostics from the pooled sample as well as from each run.

Marginal likelihoods are needed for BETS and for choosing among clock and tree-prior models, and they are the least robust quantity in the pipeline. The harmonic mean estimator has unacceptable variance when the prior is diffuse relative to the posterior. Path sampling, stepping-stone and generalised stepping-stone (Lartillot and Philippe, 2006, *Syst. Biol.* 55:195; Fan et al., 2011, *Mol. Biol. Evol.* 28:523; Baele, Lemey and Suchard, 2016, *Syst. Biol.* 65:250) sample from a sequence of power posteriors, generalised stepping-stone being the most accurate of nineteen methods surveyed and the most costly (Fourment et al., 2020, *Syst. Biol.* 69:209); nested sampling sometimes prefers over-parameterised models (Maturana Russel et al., 2019, *Syst. Biol.* 68:219). Because a marginal likelihood is an integral against the prior, Bayes factors between phylodynamic models are prior-sensitive in a way posterior summaries are not, and an improper prior makes them unreliable outright. A Bayes factor comparing a skygrid against a constant-size coalescent is as much a statement about the smoothing prior as about the data.

## Where it fails

**Non-random sampling violates both families.** Birth-death models encode a sampling process that real surveillance does not follow; coalescent models ignore sampling times and so can neither exploit nor correct them. Sampling intensity that tracks prevalence, concentrates in outbreak investigations, or shifts with testing policy is the main route by which surveillance design (Ch. 102) becomes phylodynamic bias, and the sampling proportion BDSKY needs is a quantity surveillance must supply.

**Recombination and reassortment break the single-tree assumption.** Both families condition on one genealogy for the whole alignment. Segmented genomes reassort and many bacteria recombine, so the alignment has no single tree, and ignoring this distorts branch lengths and inflates apparent rate variation; `Gubbins`-style recombination filtering before a phylogeny is Ch. 103. Estimates on such pathogens are conditional on a segment or a recombination-free region.

**A pathogen phylogeny is not a transmission tree.** Within-host diversity means two sampled lineages coalesce before the transmission linking their hosts, and a transmission can carry several lineages. Population-level rates absorb this as bias; individual-level reconstruction is Ch. 105, and models joining the two exist (Stolz, Stadler and Vaughan, bioRxiv 10.1101/2024.04.15.589468).

**Population structure masquerades as demographic change.** Sampling within one deme produces a fictitious *N*<sub>e</sub> decline and sampling across demes a fictitious expansion, at constant total size (Ch. 97); the epidemiological analogue is a skyline shaped by which risk group or region was sequenced. Structured coalescent approximations (De Maio et al., 2015, *PLoS Genet.* 11:e1005421; MASCOT, Müller, Rasmussen and Stadler, 2018, *Bioinformatics* 34:3843) and multi-type birth-death models address it at the cost of parameters the data often cannot support.

**Prior sensitivity is pervasive and asymmetric.** Clock-rate priors, tree priors, the sampling proportion, the origin time and the skygrid smoothing all shape the posterior, and defaults are not neutral: those favouring low rates and constant population sizes push root ages older, most strongly where the data are weakest.

**Tree size is a hard ceiling.** BEAST-class inference is infeasible at the scale of millions of genomes (Ch. 94), and subsampling reintroduces the design choices the analysis was meant to be robust to. Subsampling to a fixed number per week imposes a sampling process; subsampling proportionally to cases imposes another; subsampling for maximum diversity imposes a third, and each is a different prior on the tree.
