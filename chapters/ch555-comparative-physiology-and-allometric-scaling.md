# Chapter 555 - Comparative Physiology and Allometric Scaling

- [Body size as the organizing variable](#body-size-as-the-organizing-variable)
- [Metabolic scaling and the exponent dispute](#metabolic-scaling-and-the-exponent-dispute)
  - [What the compiled data show](#what-the-compiled-data-show)
  - [Competing explanations](#competing-explanations)
- [Fitting an allometry without fooling yourself](#fitting-an-allometry-without-fooling-yourself)
  - [Line-fitting method changes the exponent](#line-fitting-method-changes-the-exponent)
  - [Phylogenetic non-independence](#phylogenetic-non-independence)
- [Temperature and performance curves](#temperature-and-performance-curves)
- [Physiological limits and safety margins](#physiological-limits-and-safety-margins)
- [Where scaling laws fail](#where-scaling-laws-fail)
- [Transferring physiological models across body sizes](#transferring-physiological-models-across-body-sizes)

Comparative physiology asks how function changes across species, and the dominant axis of that change is body mass. Animals span twenty-two orders of magnitude in mass, and almost every rate, time and dimension covaries with it. For an engineering programme the consequence is concrete: a modification that alters body size, growth rate, thermal tolerance or metabolic load does not act on one trait, it moves the organism along a set of coupled physiological relationships. Predicting the consequence requires knowing which of those relationships are mechanistic constraints and which are curve fits.

## Body size as the organizing variable

Allometry is the study of how a trait $Y$ scales with mass $M$ as $Y = cM^{\alpha}$, estimated as a straight line in log-log coordinates. Three exponents recur. Rates such as metabolism, growth and population production scale with exponents below one, so mass-specific rates decline with size. Biological times — gestation, lifespan, heartbeat interval, circulation time — scale with positive exponents near one quarter, so large animals run slow. Structural dimensions scale as geometry plus a correction: bone cross-section grows faster than isometry predicts, because stress rises with linear dimension.

These are relationships between species. Three distinct scalings share the name allometry and must be kept separate: *interspecific* scaling across adult species means, *intraspecific* scaling across adults of one species, and *ontogenetic* scaling across the growth of one individual. They differ systematically in exponent and in mechanism, and conclusions do not transfer among them. Mass-specific drug dose, organ allocation and thermal tolerance have each been mispredicted by applying an interspecific exponent to an ontogenetic question.

## Metabolic scaling and the exponent dispute

Basal metabolic rate $B$ is the most-studied allometry and the most contested. Rubner's nineteenth-century surface rule predicted $\alpha = 2/3$ from heat loss through a surface growing as the square of linear dimension while mass grows as its cube. Kleiber's measurements on farm animals gave a steeper slope, and the quarter-power value became the convention (Kleiber, *Hilgardia* 1932). Kleiber himself was explicit that the choice was partly pragmatic: in *The Fire of Life* he wrote that "there is not much point in discussing whether the 0.734 power or the three-quarter power of body weight fits the metabolic results better", preferring 3/4 because it was computable on a slide rule (Kleiber, 1961).

### What the compiled data show

A review of the physics of metabolic scaling refits the 7,095-point compilation of Hoehler et al. (*PNAS* 2023), which spans twenty-two orders of magnitude of wet mass, and reports class-by-class exponents of 0.80 for ectotherms, 0.73 for mammals, 0.66 for birds, 0.76 for plants, 0.86 for unicellular eukaryotes and 1.11 for prokaryotes (Ilker et al., arXiv:2603.17950). Two results in that refit matter more than the exponents themselves.

First, the explanatory power of the power laws is uneven. Regressing mass-specific rate on mass gives $R^2$ of 0.84 for birds and 0.79 for mammals, but 0.42 for ectotherms, 0.41 for plants, 0.15 for unicellular eukaryotes and 0.033 for prokaryotes. Separate power laws are a good description of endotherm data and close to meaningless for prokaryotes.

Second, a global linear fit $B \sim M$ roughly captures the whole twenty-two orders of magnitude, because mass-specific metabolic rate clusters near a mean of $3.94 \times 10^{-3}$ W/g, with 86% of the surveyed organisms within an order of magnitude of that value — a range that includes both the smallest directly measured organism in the set, *Francisella tularensis*, and the largest, an orca. Class-level sublinear exponents are deviations from a broadly size-invariant mass-specific rate, not the first-order fact.

Restricting mammals to masses below 10 kg refits the exponent to 0.66, consistent with the observation that small mammals follow the surface law and that departures appear at large mass where data are sparse (Dodds et al., 2001). Earlier critics argued the 0.75 slope was a statistical artifact of pooling related species with different intercepts (Heusner, *Respir. Physiol.* 1982). A curvature analysis found that log-log metabolic data are not straight, suggesting a crossover between regimes rather than a single power law (Kolokotrones et al., *Nature* 2010). The defensible position is that metabolic power laws are useful empirical approximations within a taxon and a mass range (Hulbert, *Systems* 2014), not laws.

### Competing explanations

Three families of model attempt to derive a sublinear exponent.

**Transport constraints.** The West-Brown-Enquist model derives $3/4$ from a space-filling, area-preserving fractal branching network with size-invariant terminal units. Its appeal is that it predicts a family of quarter-power exponents from one construction. Its difficulty is that the full form predicts curvature of the wrong sign relative to the data, and that the derivation's assumptions — in particular area-preserving branching throughout — do not hold in real vasculature. The underlying physical motivation is sound: diffusive oxygen supply has a penetration depth of roughly 0.25 mm under physiological concentrations and consumption rates, so any animal thicker than that requires bulk transport (Ilker et al., arXiv:2603.17950).

**Surface and thermoregulatory constraints.** At the lower critical temperature, heat loss equals metabolic production, giving $B \approx h A \Delta T$. This yields $M^{2/3}$ only if the heat transfer coefficient $h$ and the temperature difference are size-invariant, and neither is. Fur insulation increases with mass up to about 10 kg (Hart, 1956), and the lower critical temperature falls with mass so that $\Delta T$ scales roughly as $M^{0.2}$ (Riek and Geiser, 2013) — polar bears rest unchallenged down to around $-30\,^{\circ}$C (Blix and Lentfer, 1979). With $h \sim M^{-0.12}$ the same equation reproduces Kleiber scaling. The surface argument therefore constrains nothing without independent measurement of both terms.

**Energy allocation.** Mixed models write $B$ as a sum of terms with different exponents. The two-term form $B = c_1 M + c_2 M^{2/3}$ interpolates an apparent intermediate exponent over a wide mass range (Ballesteros et al., 2018). Dynamic energy budget theory partitions mass into structure and reserve, and derives $B \sim M$ at small size crossing over to $B \sim M^{3/4}$ at large size (Kooijman, 2010); it inherits the same curvature problem as the network model. The allometric cascade sums over individual metabolic processes, each with its own exponent, which is biologically plausible and has too many unmeasurable parameters to falsify.

None of these is settled. For design work the practical reading is that an exponent is a local linearization whose slope depends on taxon, mass range, measurement protocol and statistical method.

## Fitting an allometry without fooling yourself

### Line-fitting method changes the exponent

Ordinary least squares minimizes error in $y$ only, which is appropriate when mass is measured without error and the question is prediction of $Y$ from $M$. When both variables carry error and the question is the functional relationship, standardized major axis regression is the conventional choice. The two differ by a factor of the correlation coefficient: $\alpha_{\text{SMA}} = \alpha_{\text{OLS}} / r$. With $r = 0.95$ an OLS slope of 0.71 becomes an SMA slope of 0.75. Papers on opposite sides of the exponent dispute have differed by no more than this.

```python
import numpy as np
from scipy import stats


def allometry(mass_g: np.ndarray, trait: np.ndarray):
    """Fit log(trait) = log(c) + alpha * log(mass) by OLS and by SMA.

    Returns both slopes plus the correlation, because the discrepancy between
    them is the single largest methodological source of exponent disagreement.
    SMA is the line minimizing the product of x and y deviations; its slope is
    the ratio of standard deviations, signed by the correlation.
    """
    x = np.log10(mass_g)
    y = np.log10(trait)
    ols = stats.linregress(x, y)
    r = ols.rvalue
    sma_slope = np.sign(r) * y.std(ddof=1) / x.std(ddof=1)
    sma_intercept = y.mean() - sma_slope * x.mean()
    # Confidence interval on the SMA slope (Warton et al. 2006 formulation)
    n = x.size
    t = stats.t.ppf(0.975, n - 2)
    b = t * np.sqrt((1.0 - r**2) / (n - 2))
    lo = sma_slope * (np.sqrt(b**2 + 1.0) - b)
    hi = sma_slope * (np.sqrt(b**2 + 1.0) + b)
    return {
        "ols_slope": ols.slope,
        "ols_stderr": ols.stderr,
        "sma_slope": sma_slope,
        "sma_intercept": sma_intercept,
        "sma_ci": (lo, hi),
        "r": r,
    }


def curvature_test(mass_g: np.ndarray, trait: np.ndarray):
    """Likelihood-ratio test of a quadratic term in log-log space.

    A significant quadratic coefficient means no single exponent describes the
    data over this mass range, whatever the linear fit reports.
    """
    x = np.log10(mass_g)
    y = np.log10(trait)
    X1 = np.column_stack([np.ones_like(x), x])
    X2 = np.column_stack([X1, x**2])
    rss = []
    for X in (X1, X2):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss.append(float(((y - X @ beta) ** 2).sum()))
    n = x.size
    lr = n * np.log(rss[0] / rss[1])
    return {"quadratic_p": float(stats.chi2.sf(lr, df=1)),
            "rss_linear": rss[0], "rss_quadratic": rss[1]}
```

### Phylogenetic non-independence

Species are not independent samples. Closely related species share trait values by descent, so the effective sample size of a 300-species regression is far below 300, and the slope is biased toward whatever the densely sampled clades do. Phylogenetic generalized least squares corrects this by using the phylogeny's variance-covariance matrix as the error structure, under a model of trait evolution — Brownian motion in the simplest case, with the Ornstein-Uhlenbeck alternative when traits are pulled toward an optimum.

```python
import numpy as np


def pgls(X: np.ndarray, y: np.ndarray, vcv: np.ndarray, lam: float = 1.0):
    """Generalized least squares under a phylogenetic covariance structure.

    X: (n, p) design matrix, first column of ones, second log mass.
    y: (n,) log trait values.
    vcv: (n, n) expected covariance under Brownian motion, i.e. shared path
         length from the root for each species pair.
    lam: Pagel's lambda, multiplying off-diagonal covariances. lam=0 recovers
         ordinary least squares, lam=1 is pure Brownian motion. Profiling the
         likelihood over lam estimates how much phylogenetic signal the
         residuals actually carry, rather than assuming it.
    """
    V = vcv * lam
    np.fill_diagonal(V, np.diag(vcv))
    L = np.linalg.cholesky(V)
    Xs = np.linalg.solve(L, X)
    ys = np.linalg.solve(L, y)
    beta, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
    resid = ys - Xs @ beta
    n, p = X.shape
    sigma2 = float(resid @ resid) / (n - p)
    cov_beta = sigma2 * np.linalg.inv(Xs.T @ Xs)
    logdet = 2.0 * np.log(np.diag(L)).sum()
    ll = -0.5 * (n * np.log(2 * np.pi * sigma2) + logdet + float(resid @ resid) / sigma2)
    return {"beta": beta, "se": np.sqrt(np.diag(cov_beta)), "loglik": ll}
```

Reporting an interspecific exponent without a phylogenetic model, or without profiling $\lambda$ to show the signal is weak, is not defensible. The relevant trees are available for most vertebrate and many invertebrate clades, and the comparative-genomics infrastructure for building them is covered elsewhere (Ch. 444).

## Temperature and performance curves

For ectotherms, temperature is as important as mass. Performance rises with temperature to an optimum and falls steeply above it, producing the asymmetric thermal performance curve. Two parameterizations dominate. The Boltzmann-Arrhenius form, $B \propto M^{\alpha} e^{-E/kT}$, with activation energy $E$ near 0.6-0.7 eV, is the basis of the metabolic theory of ecology and is valid only on the rising limb. The Sharpe-Schoolfield form adds reversible high- and low-temperature inactivation of a rate-limiting enzyme and so captures the whole curve.

```python
import jax
import jax.numpy as jnp
import optax

K_B = 8.617333262e-5  # eV / K


def sharpe_schoolfield(theta, temp_k):
    """Rate versus temperature with low- and high-temperature inactivation.

    theta packs log r_tref, E (eV), E_l (eV, negative branch), T_l (K),
    E_h (eV), T_h (K). Reference temperature is fixed at 20 C. E governs the
    rising limb; the two inactivation terms produce the fall-off, with T_l and
    T_h the temperatures at which half the enzyme is inactivated at each end.
    """
    log_r, e, e_l, t_l, e_h, t_h = theta
    t_ref = 293.15
    rise = jnp.exp(log_r) * jnp.exp(-e / K_B * (1.0 / temp_k - 1.0 / t_ref))
    low = jnp.exp(e_l / K_B * (1.0 / t_l - 1.0 / temp_k))
    high = jnp.exp(e_h / K_B * (1.0 / t_h - 1.0 / temp_k))
    return rise / (1.0 + low + high)


def fit_tpc(temp_c, rate, steps: int = 4000, lr: float = 5e-3):
    """Fit a thermal performance curve to log-transformed rates.

    Fitting on the log scale matches the multiplicative error of respirometry
    data; fitting on the raw scale lets the peak dominate the loss and biases
    the estimated optimum upward.
    """
    temp_k = jnp.asarray(temp_c) + 273.15
    y = jnp.log(jnp.asarray(rate))
    theta = jnp.array([jnp.log(rate.mean()), 0.65, -1.5, 283.0, 3.0, 308.0])

    def loss(th):
        return jnp.mean((jnp.log(sharpe_schoolfield(th, temp_k)) - y) ** 2)

    opt = optax.adam(lr)
    state = opt.init(theta)

    @jax.jit
    def step(th, st):
        g = jax.grad(loss)(th)
        upd, st = opt.update(g, st)
        return optax.apply_updates(th, upd), st

    for _ in range(steps):
        theta, state = step(theta, state)
    grid = jnp.linspace(temp_k.min(), temp_k.max(), 400)
    curve = sharpe_schoolfield(theta, grid)
    t_opt = grid[jnp.argmax(curve)] - 273.15
    return {"theta": theta, "t_opt_c": float(t_opt), "loss": float(loss(theta))}
```

Thermal performance curves are routinely used to project climate vulnerability, and two measurement problems undercut that use. Performance metrics estimated for fish vary with the thermal environment of the population and with the level of biological organization at which performance is measured, so a curve fitted to one metric does not transfer to another (FishTPC collaboration, bioRxiv preprint 10.64898/2026.03.05.709660). In sessile invertebrates, behavioural metabolic suppression during respirometry means measured oxygen consumption does not reflect physiological state, which biases curves and the vulnerability assessments built on them (bioRxiv preprint 10.64898/2026.07.13.738316). A curve is a property of an assay, not only of an animal.

## Physiological limits and safety margins

Physiological systems are built with capacity in excess of routine demand, and the ratio is the safety margin. Symmorphosis — the hypothesis that each step in an oxygen cascade is matched to the others with no excess — holds approximately for the respiratory chain in exercising mammals and fails for the digestive and renal systems, which carry large reserves. Engineering relevance follows directly: increasing demand for one function rarely fails at the modified step. It fails at whichever series element had the smallest margin.

Several limits recur in design discussions.

- **Aerobic scope**, the difference between maximum and standard metabolic rate, sets the energy available for growth, digestion, reproduction and activity simultaneously. Selection for growth rate in fish and poultry narrows the margin available for the other three.
- **Oxygen supply.** Maximum oxygen uptake scales with a steeper exponent than basal rate, so mass-specific aerobic capacity falls more slowly than mass-specific maintenance. Large animals are therefore not simply scaled-up small ones in exercise capacity.
- **Skeletal stress.** Bone and muscle must support forces that scale with mass while cross-sections scale with the two-thirds power of mass under isometry. Real skeletons deviate toward positive allometry, and postural change absorbs much of the remainder (Ch. 556).
- **Thermal inertia.** Heat exchange scales with surface and heat content with volume, so thermal time constants lengthen with size. Small endotherms cannot survive long fasts; large ectotherms cannot track rapid temperature change.
- **Developmental tempo.** Comparison of mammalian cells differentiated under matched conditions shows that the rate of developmental progression differs between species intrinsically, not only through maternal environment (Lázaro et al., *Cell Stem Cell* 2023). Tempo is thus a cell-autonomous species property, which constrains any attempt to alter life-history timing by changing a signalling pathway alone.

## Where scaling laws fail

Four failures are worth naming because they recur in applied work.

**Extrapolation beyond the fitted range.** Exponents are local. A relation fitted from mice to dogs does not predict elephants, and for metabolic rate the data themselves show curvature over that span.

**Confusing levels of allometry.** Intraspecific exponents are typically shallower than interspecific ones and vary with condition, sex and season. Ontogenetic exponents differ again, because growing animals allocate energy differently from adults.

**Residual variation treated as noise.** Deviation from a fitted allometry is frequently the biology of interest — a burrowing species with suppressed metabolism, a migratory species with elevated aerobic capacity. In the compiled data the residual spread is large enough that the class exponent predicts an individual species poorly even where $R^2$ is high.

**Taxonomic aggregation.** Fitting to order-level means rather than species shifts the mammalian exponent toward 2/3; fitting fine groups makes power-law form unjustifiable, since species within a group span less than an order of magnitude in mass. The grouping decision determines the answer, and it is rarely made on independent grounds.

An honest allometric analysis therefore reports the mass range, the taxonomic level, the line-fitting method, the phylogenetic model and the curvature test, and treats the exponent as conditional on all five.

## Transferring physiological models across body sizes

The practical payoff of comparative physiology is that a model parameterized in one species can be moved to another. Three approaches are in use, in increasing order of mechanistic content.

**Simple allometric scaling.** Dose, clearance and volume of distribution are scaled by a fixed power of mass. In pharmacokinetics the convention is a 0.75 exponent for clearance and 1.0 for volume, giving a 0.25 exponent for half-life. This works for compounds eliminated by physical processes and fails for those eliminated by a metabolizing enzyme whose expression is not conserved across species; the failures are not detectable from the allometry.

**Physiologically based models.** Compartments correspond to organs, with volumes and blood flows taken from species-specific tables and permeabilities and partition coefficients from in vitro measurement. Scaling to a new species then means substituting anatomical parameters rather than fitting an exponent. This is the standard in toxicology and the relevant route when translating a candidate between animal models (Ch. 561).

**Mechanistic energy budgets.** Dynamic energy budget models track assimilation, reserve mobilization, maintenance, growth and reproduction with parameters that are claimed to be species constants. They predict growth curves, reproductive output and starvation tolerance jointly, which makes them falsifiable in a way that a single allometry is not, and they are correspondingly harder to parameterize.

```python
import numpy as np
from scipy.integrate import solve_ivp


def deb_std(t_span, state0, p, food=1.0):
    """Standard DEB: reserve density and structural length over time.

    state = (e, L) with e the scaled reserve density in [0, 1] and L the
    structural length in cm. p holds:
      v     energy conductance (cm/d)
      kap   fraction of mobilized reserve to soma
      k_M   somatic maintenance rate coefficient (1/d)
      g     energy investment ratio (dimensionless)
      L_m   maximum structural length (cm), kap * v / (g * k_M)
    Growth stops when kappa-allocated mobilization equals maintenance, which
    is where the model produces von Bertalanffy growth without assuming it.
    """
    v, kap, k_M, g = p["v"], p["kap"], p["k_M"], p["g"]

    def rhs(_t, s):
        e, L = s
        de = (food - e) * v / L
        dL = (v / (3.0 * g)) * (e - L / p["L_m"]) / (e + g)
        return [de, max(dL, 0.0)]

    sol = solve_ivp(rhs, t_span, state0, dense_output=True, rtol=1e-8, atol=1e-10)
    return sol


def weight_from_length(L, p, e):
    """Wet weight from structural length plus reserve, in grams.

    Structure contributes d_V * (L / delta_M)^3 via the shape coefficient
    delta_M; reserve adds mass in proportion to e * L^3. Reporting only
    structural length understates the mass change under food restriction,
    because reserve is depleted first.
    """
    V = (L / p["delta_M"]) ** 3
    return p["d_V"] * V * (1.0 + e * p["w_E"])
```

For an engineering programme the choice among these is dictated by what is being changed. A modification that alters an enzyme's activity is best handled in a physiologically based model, where the enzyme has a compartment and a rate. A modification that alters growth rate, maturation size or reproductive allocation moves the organism through an energy budget, and the coupled consequences — delayed maturity, reduced starvation tolerance, altered thermal sensitivity — fall out of the model rather than needing separate prediction. Both are preferable to an exponent borrowed from a table.
