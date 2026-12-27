# Chapter 113 - Phenomics

- [Sensors and what they respond to](#sensors-and-what-they-respond-to)
- [From flight to plot value](#from-flight-to-plot-value)
  - [Learned traits](#learned-traits)
  - [Height](#height)
- [Trait curves over time](#trait-curves-over-time)
  - [Flights as noisy samples of a trajectory](#flights-as-noisy-samples-of-a-trajectory)
  - [Three representations](#three-representations)
- [Secondary traits in prediction](#secondary-traits-in-prediction)
  - [Indirect and multi-trait selection](#indirect-and-multi-trait-selection)
  - [High-dimensional spectra](#high-dimensional-spectra)
- [Phenomic selection and its accuracy](#phenomic-selection-and-its-accuracy)
  - [The proposal](#the-proposal)
  - [Why predictive ability misleads](#why-predictive-ability-misleads)
  - [Where it is useful](#where-it-is-useful)
- [Measurement error and the ceiling](#measurement-error-and-the-ceiling)
  - [An error budget](#an-error-budget)
  - [Spatial variation](#spatial-variation)
  - [Repeatability is not validity](#repeatability-is-not-validity)
- [Livestock and clinical phenotypes](#livestock-and-clinical-phenotypes)
- [Data management](#data-management)

Genotyping cost per sample has fallen faster than the cost of growing and measuring an organism, so phenotypes now limit genomic prediction. Phenomics replaces manual scoring with sensors: cameras on drones and robots, spectrometers, load cells, accelerometers on animals. It contributes in three separate ways that are often conflated. It measures a target trait more cheaply, it measures related traits that improve prediction of the target, and it predicts the target of unphenotyped candidates from their own sensor data without DNA. Each has a different validity criterion.

## Sensors and what they respond to

| Sensor | Signal | Derived traits | Main error sources |
|---|---|---|---|
| RGB camera, 0.3 to 2 cm pixels | visible reflectance, texture | cover, plant and head counts, height by photogrammetry, lodging, flowering | illumination, shadow, wind, view angle |
| Multispectral, 4 to 10 bands | red, red edge, near infrared | NDVI, NDRE, chlorophyll and leaf area proxies | calibration, sun angle, soil background, saturation |
| Hyperspectral, 100 or more bands | continuous 400 to 2500 nm | nitrogen, water, pigments, latent spectral factors | noise at band edges, geometry, high dimension |
| Thermal infrared | canopy temperature | stomatal conductance, water status | air temperature drift within a flight, uncooled detector drift |
| LiDAR | range | height, canopy structure, biomass | wind, scan angle, occlusion |
| Near-infrared spectrometer on grain, leaf or milk | overtones of O-H, N-H and C-H bonds | protein, moisture, starch, fatty acids | calibration transfer between instruments |
| Accelerometer, camera or feeder on animals | movement, intake, weight | activity, rumination, lameness, feed efficiency | tag placement, identity switches |

Healthy leaves absorb red light through chlorophyll and scatter near-infrared from their internal structure. Bare soil rises gradually across the spectrum. The normalised difference vegetation index, $\mathrm{NDVI}=(\rho_{NIR}-\rho_{R})/(\rho_{NIR}+\rho_{R})$, exploits that contrast. It responds to green cover, saturates once the canopy closes at a leaf area index of roughly three, and then ranks lines poorly. Replacing red with red edge (NDRE) extends the range because absorption there is weaker. Index values are comparable between dates only after conversion to reflectance.

## From flight to plot value

The processing chain has the same steps on every platform: radiometric calibration, structure-from-motion and orthomosaic, georeferencing with ground control points, segmentation into plots with borders trimmed, extraction of per-plot statistics, then a field model. Commercial (Pix4D, Agisoft Metashape) and open (OpenDroneMap) software cover the photogrammetry. The numerical core is short.

```python
import numpy as np
from scipy import ndimage

rng = np.random.default_rng(0)

def synthetic_field(n_row=6, n_col=10, px=40, gap=6, rng=rng):
    """Reflectance orthomosaic (green, red, red-edge, near-infrared) with known canopy cover per plot."""
    H, W = n_row * (px + gap), n_col * (px + gap); cover = rng.uniform(0.2, 0.95, (n_row, n_col))
    chl = rng.uniform(0.8, 1.2, (n_row, n_col))
    soil, leaf = np.array([0.12, 0.16, 0.20, 0.25]), np.array([0.09, 0.04, 0.25, 0.50])
    img = np.tile(soil, (H, W, 1))
    for i in range(n_row):
        for j in range(n_col):
            y, x = i * (px + gap), j * (px + gap)
            tex = ndimage.gaussian_filter(rng.normal(size=(px, px)), 1.5); veg = tex < np.quantile(tex, cover[i, j])
            img[y:y+px, x:x+px][veg] = leaf * np.array([1 / chl[i, j], 1 / chl[i, j], 1.0, 1.0])
    return np.clip(img + rng.normal(0, 0.012, img.shape), 0.001, 1), cover

def calibrate(dn, panel_dn, panel_reflectance):
    """Empirical line through the origin: digital numbers to reflectance, one factor per band."""
    return dn * (panel_reflectance / panel_dn)

def plot_traits(refl, n_row, n_col, px, gap, edge=5):
    g, r, re, nir = np.moveaxis(refl, -1, 0)
    ndvi = (nir - r) / (nir + r); ndre = (nir - re) / (nir + re); veg = ndvi > 0.5; out = []
    for i in range(n_row):
        for j in range(n_col):
            s = np.s_[i*(px+gap)+edge : i*(px+gap)+px-edge, j*(px+gap)+edge : j*(px+gap)+px-edge]   # drop plot borders
            m = veg[s]; out.append((m.mean(), ndvi[s].mean(), ndre[s][m].mean()))
    return np.array(out).reshape(n_row, n_col, 3)

refl, cover = synthetic_field()
gain = np.array([5200., 6100., 5800., 4300.]); cloud = 0.7                      # sensor gain and a dimmer sky
dn = refl * gain * cloud; panel = 0.5 * gain * cloud
T = plot_traits(calibrate(dn, panel, 0.5), 6, 10, 40, 6)
print("cover vs truth: r=%.3f, bias=%+.3f" % (np.corrcoef(T[..., 0].ravel(), cover.ravel())[0, 1], (T[..., 0] - cover).mean()))
print("mean NDVI vs truth cover: r=%.3f" % np.corrcoef(T[..., 1].ravel(), cover.ravel())[0, 1])
```
```text
cover vs truth: r=0.991, bias=+0.010
mean NDVI vs truth cover: r=0.990
```

`calibrate` divides by the reading of a reference panel of known reflectance, and it corrects sensor gain and overall irradiance together. A single panel image cannot correct clouds that move during the flight; an upward-facing irradiance sensor can. The pixel mask separates two quantities that a plot-mean index mixes. Cover is the fraction of vegetated pixels, and NDRE computed inside the mask describes the leaves. A plot-mean index changes with either.

### Learned traits

Counting heads, fruits or seedlings, and segmenting organs, are object-detection problems. The Global Wheat Head Detection 2021 dataset has about 6,500 images with 275,187 labelled heads from 12 countries, organised into 47 acquisition domains (David et al. 2021, Plant Phenomics; PMC8548052). It scores detection accuracy per domain and averages over domains with equal weight. The winning entry reached 0.700 on that metric, and a Faster R-CNN reference 0.492. The metric encodes the failure mode: a detector tuned on one camera and growth stage loses accuracy on another. Splits by image within a field leak background, genotype and illumination, so evaluation has to hold out whole trials (Ch. 14).

General segmentation models such as Segment Anything reduce annotation to prompts and corrections. They do not remove the need to validate the derived trait against a reference count, with the error expressed as variance between plots as well as mean bias. A constant bias does not affect selection. A bias that depends on genotype, for example missed heads in awned or erect lines, does.

### Height

Canopy height from photogrammetry is a high percentile of the surface model minus the ground model. In CIMMYT wheat trials Volpato et al. (2021, Front Plant Sci 12:591587) found $R^2$ between aerial and manual height from 0.35 to 0.88 over growth stages. Broad-sense heritability of aerial height ranged from 0.06 to 0.97 and was in most cases similar to or higher than that of manual height, even though its absolute error was a few centimetres. Agreement with the manual method and usefulness for selection are different properties, since the manual method has error too. Heritability, or genetic correlation with the target, is the more relevant validation.

## Trait curves over time

### Flights as noisy samples of a trajectory

Flying repeatedly gives each plot a time series. The simulation has 150 lines in two plots, measured on ten dates while a canopy trait grows sigmoidally. Lines differ in maximum, rate and timing, and two flights were made in poor conditions.

```python
def sigmoid(t, A, k, tm): return A / (1 + np.exp(-k * (t - tm)))
def legendre(t, d, lo, hi):
    x = 2 * (t - lo) / (hi - lo) - 1; P = [np.ones_like(x), x]
    for n in range(1, d): P.append(((2 * n + 1) * x * P[n] - n * P[n-1]) / (n + 1))
    return np.stack(P[:d+1], -1) * np.sqrt((2 * np.arange(d + 1) + 1) / 2)

n_g, n_r = 150, 2
days = np.array([20, 27, 33, 41, 48, 54, 62, 70, 79, 90.])
geno = {"A": 1 + 0.08 * rng.normal(size=n_g), "k": 0.12 + 0.012 * rng.normal(size=n_g), "tm": 50 + 3.0 * rng.normal(size=n_g)}
line = np.repeat(np.arange(n_g), n_r)
obs = np.stack([sigmoid(d, geno["A"][line], geno["k"][line], geno["tm"][line]) for d in days], 1)
flight_sd = np.array([.05, .05, .05, .20, .05, .05, .05, .05, .15, .05])                      # two poor flights
obs = obs + 0.04 * rng.normal(size=(len(line), 1)) + flight_sd * rng.normal(size=obs.shape)
def repeatability(Y, line, r):
    m = np.array([Y[line == i].mean(0) for i in range(n_g)]); msw = ((Y - m[line])**2).sum(0) / (len(line) - n_g)
    msb = r * m.var(0, ddof=1); return 1 - msw / msb
print("entry-mean H2 by flight:", np.round(repeatability(obs, line, n_r), 2))
def smooth_coef(Y, B, w, lam):
    """Weighted ridge fit of basis coefficients per plot; missing flights get weight zero."""
    M = ~np.isnan(Y); Y0 = np.where(M, Y, 0.0); P = lam * np.diag(np.arange(B.shape[1])**2.0)
    return np.stack([np.linalg.solve((B.T * (w * m)) @ B + P, (B.T * (w * m)) @ y) for y, m in zip(Y0, M)])
Y = obs.copy(); Y[rng.random(Y.shape) < 0.15] = np.nan                                     # lost plots
B = legendre(days, 5, 20, 90); coef = smooth_coef(Y, B, 1 / flight_sd**2, 5.0)
grid = np.linspace(20, 90, 71); curves = coef @ legendre(grid, 5, 20, 90).T
mu = curves.mean(0); U, s, Vt = np.linalg.svd(curves - mu, full_matrices=False); score = U * s
print("FPCA variance explained:", np.round((s**2 / (s**2).sum())[:3], 2), " H2 of scores:", np.round(repeatability(score[:, :3], line, n_r), 2))
half = np.array([grid[np.argmax(c > 0.5 * c.max())] for c in curves])
line_mean = np.array([half[line == i].mean() for i in range(n_g)])
print("time to half maximum: H2 %.2f, r with true inflection date %.2f" % (repeatability(half[:, None], line, n_r)[0], np.corrcoef(line_mean, geno["tm"])[0, 1]))
```
```text
entry-mean H2 by flight: [-0.04 -0.03  0.44 -0.09  0.76  0.83  0.76  0.76  0.19  0.76]
FPCA variance explained: [0.59 0.2  0.07]  H2 of scores: [0.73 0.63 0.51]
time to half maximum: H2 0.53, r with true inflection date 0.76
```

Heritability is a property of a flight, not of a trait. The first three flights are nearly uninformative because the lines have not diverged, and the fourth and ninth because of sensor noise. The same behaviour appears in the G2F open phenomics resource (DeSalvio et al. 2026, bioRxiv 10.64898/2026.09.17.752474; 356 flights, 19 environments, 1,180 hybrids), where the heritability of a green-red index ranged from 0.000 to 0.917 between flights. Averaging all dates with equal weight or choosing one date by its correlation with yield are both poor uses of such data. The code weights each flight by its precision, tolerates missing plots, and reduces the curve to a few scores.

### Three representations

**Functional principal components.** Smooth each plot's series on a spline or polynomial basis, then decompose the covariance of the curves. The first component is usually overall magnitude and the second timing or rate. Scores are ordinary traits for the models of Ch. 110. For canopy height of 197 wheat recombinant lines on a robotic LiDAR platform, the first two components explained 93 to 96% of variance (Lyra et al. 2020, J Exp Bot 71:1885). Predictive ability at single dates was about 0.30 and rose after smoothing. The paper gives this gain as 5 to 8% in the abstract and as more than 20% in the results and discussion, and adds that there was little practical benefit beyond five to ten well-chosen dates.

**Random regression.** Fit the basis coefficients as genetic effects directly: $u_i(t)=\sum_k a_{ik}\phi_k(t)$ with $\mathrm{Cov}(\mathbf a)=\mathbf K_a\otimes\mathbf G$. The genetic covariance between any two times is $\boldsymbol\phi(t)'\mathbf K_a\boldsymbol\phi(t')$. A second set of coefficients for permanent plot effects absorbs persistent field variation. The method is the standard test-day model in dairy evaluation, where milk yield is recorded monthly. In eight alfalfa trials, Ghimire et al. (2026, bioRxiv 10.64898/2026.10.14.759249) used permanent-environment curves from 22 to 32 flights per trial as covariates for biomass. This gave two to three times the gain in reproducibility of genetic values that an autoregressive spatial model gave at heterogeneous sites, and no advantage at uniform ones.

**Mechanistic parameters.** Fitting a logistic curve or crop-model equation per plot gives interpretable traits such as time to half maximum. Parameter estimates are correlated and their errors unequal; carrying the standard errors into the second stage, or fitting both stages jointly, prevents poorly determined plots from dominating.

The time axis is itself a choice. Calendar days confound timing with temperature, thermal time removes most of that, and aligning on developmental stage removes genetic differences in earliness. In the last case, a line that flowers early no longer appears to be senescing early.

## Secondary traits in prediction

### Indirect and multi-trait selection

Suppose sensor trait $s$ is recorded on candidates and yield $y$ is the target. Selection on $s$ alone has accuracy $r_g h_s$, with $r_g$ the genetic correlation. It beats selection on the target's own record when $r_g h_s > h_y$. Low plot heritability of yield is common, so a cheap repeatable trait with $r_g=0.6$ and $h_s^2=0.8$ (accuracy 0.54) exceeds a single yield plot with $h_y^2=0.25$ (accuracy 0.50).

A bivariate mixed model combines both with genomic relationships and weights them by genetic and residual covariances. The gain depends on who has the sensor data. Rutkoski et al. (2016, G3 6:2799) used canopy temperature and NDVI from aircraft on 557 wheat lines in five environments. With sensor traits on both training and test lines, within-environment accuracy for grain yield rose by about 70% for genomic models with unreplicated records. With sensor traits on the training lines only there was no improvement. With heading date as a covariate and replicated records the genomic gain was 48% instead of 85%, so a large part of the information was flowering time. Recording a secondary trait on the candidates requires growing them, which removes the time advantage of genomic selection of seed.

### High-dimensional spectra

Hundreds of bands and dates cannot enter an unstructured multi-trait model. Options are a relationship matrix from spectra, $\mathbf K_s=\mathbf{SS}'/q$, used alongside $\mathbf G$ in a two-kernel model; factor models such as MegaLMM; or a penalised selection index that finds the band combination with the highest genetic, not phenotypic, correlation with the target (Lopez-Cruz et al. 2020, Sci Rep 10:8195). An ordinary regression of yield on spectra maximises phenotypic correlation, and so includes environmental covariance.

## Phenomic selection and its accuracy

### The proposal

Rincent et al. (2018, G3 8:3961) replaced markers by near-infrared spectra of grain or leaves in a GBLUP-type model and called the result phenomic selection. For 223 wheat varieties, predictive ability in an environment other than the one where spectra were taken exceeded that of 84,529 SNPs by up to 34% for heading date and 22% for yield. In 562 poplar genotypes the spectra did worse than SNPs in almost all cases. Spectra cost little, need no reference genome, and may reflect non-additive genetic value and gene expression.

### Why predictive ability misleads

Markers are fixed at conception, so an additive genomic prediction for a validation line is independent of its plot error, and $\mathrm{cor}(\hat a,y)$ understates accuracy by the factor $h$. A spectrum is itself a phenotype. It shares the plot environment and non-additive genetics with $y$, and its predictions correlate with $y$ for reasons that are not transmitted to offspring. Wang, Feldmann and Runcie (2025, bioRxiv 10.1101/2025.01.09.632209) derive

$$\rho=\frac{\rho_y-\rho_e\sqrt{1-h^2}}{\sqrt{h^2}},$$

where $\rho$ is accuracy for breeding value, $\rho_y$ predictive ability, and $\rho_e$ the correlation of the prediction with everything in $y$ that is not additive. For genomic prediction $\rho_e\approx 0$. At $h^2=0.4$ a predictive ability of 0.5 means an accuracy of 0.79 for a genomic model, and perhaps 0.2 for a phenomic one.

The remedy is to estimate the genetic covariance. If the prediction of one line resembles the phenotype of its relatives, the shared part is genetic, because relatives grow in different plots.

```python
from scipy.optimize import minimize_scalar

rng = np.random.default_rng(5)

def lines_with_G(n, m, rng, n_fam=20):
    p = rng.beta(1, 1, m).clip(0.05, 0.95); par = rng.random((n_fam, 2, m)) < p; f = rng.integers(0, n_fam, n)
    X = 2.0 * np.where(rng.random((n, m)) < 0.5, par[f, 0], par[f, 1]); Z = X - X.mean(0); Z /= np.sqrt((Z**2).sum() / n)
    return Z, Z @ Z.T

def krr(K, y, tr, te, lam): return K[np.ix_(te, tr)] @ np.linalg.solve(K[np.ix_(tr, tr)] + lam * np.eye(len(tr)), y[tr] - y[tr].mean())

def h2_reml(y, K):
    lam, U = np.linalg.eigh(K); yr, x = U.T @ y, U.T @ np.ones(len(y))
    def nll(h):
        v = h * lam + 1 - h; b = (x * yr / v).sum() / (x * x / v).sum()
        return (len(y) - 1) * np.log(((yr - x * b)**2 / v).sum()) + np.log(v).sum() + np.log((x * x / v).sum())
    return minimize_scalar(nll, bounds=(1e-3, 0.999), method="bounded").x

def genetic_accuracy(pred, y, K):
    """cor(pred, breeding value of y) = cov_g(pred, y) / (sd_g(y) sd(pred)); cov_g by cross-product regression on K."""
    p, z = (pred - pred.mean()) / pred.std(), (y - y.mean()) / y.std(); i, j = np.triu_indices(len(y), 1)
    k = K[i, j] - K[i, j].mean(); cg = k @ (p[i] * z[j] + p[j] * z[i]) / 2 / (k @ k)
    return cg / np.sqrt(h2_reml(z, K))

h2, rows = 0.4, []
for rep in range(30):
    Z, K = lines_with_G(600, 1500, rng); a = Z @ rng.normal(size=1500); a /= a.std()
    e = rng.normal(size=600); y = np.sqrt(h2) * a + np.sqrt(1 - h2) * e             # e: plot environment, non-additive genetics
    y2 = np.sqrt(h2) * a + np.sqrt(1 - h2) * rng.normal(size=600)                    # same lines in another trial
    drivers = np.column_stack([0.6 * a + 0.8 * rng.normal(size=600), 0.6 * e + 0.8 * rng.normal(size=600), rng.normal(size=(600, 6))])
    S = drivers @ rng.normal(size=(8, 200)) + 0.5 * rng.normal(size=(600, 200)); S = (S - S.mean(0)) / S.std(0); Ks = S @ S.T / 200
    te, tr = np.arange(200), np.arange(200, 600); Kt = K[np.ix_(te, te)]
    r = []
    for pred in (krr(K, y, tr, te, (1 - h2) / h2), krr(Ks, y, tr, te, 0.05)):
        ry = np.corrcoef(pred, y[te])[0, 1]
        r += [ry, ry / np.sqrt(h2), np.corrcoef(pred, y2[te])[0, 1] / np.sqrt(h2), genetic_accuracy(pred, y[te], Kt), np.corrcoef(pred, a[te])[0, 1]]
    rows.append(r)
m = np.mean(rows, 0).reshape(2, 5)
labs = ["cor(pred, y), same trial", "  divided by h", "independent trial, divided by h", "relatives (genetic_accuracy)", "true accuracy"]
for lab, g, p in zip(labs, m[0], m[1]):
    print(f"{lab:32s} genomic {g:.2f}   phenomic {p:.2f}" if "relatives" not in lab else f"{lab:32s} genomic  -     phenomic {p:.2f}")
```
```text
cor(pred, y), same trial         genomic 0.44   phenomic 0.51
  divided by h                   genomic 0.70   phenomic 0.80
independent trial, divided by h  genomic 0.68   phenomic 0.30
relatives (genetic_accuracy)     genomic  -     phenomic 0.34
true accuracy                    genomic 0.70   phenomic 0.32
```

By same-trial predictive ability the phenomic model wins, 0.51 to 0.44. Its accuracy is 0.32, against 0.70 for the genomic model. Either an independent trial of the same lines or the regression on relationships recovers the correct order. The first removes shared environment and leaves shared non-additive genetics; the second removes both and needs relatives. The relative-based estimator is shown for the phenomic predictions only, since it assumes that the predictor's genetic covariance is proportional to $\mathbf K$, which a GBLUP output violates by construction.

Wang et al. applied a bivariate estimator to three published comparisons and found eight traits, at least one in each study, for which the phenomic model had the higher predictive ability and the lower accuracy. In Austrian winter wheat, Dallinger et al. (2023, Theor Appl Genet 136:235) found that yield predictions from grain spectra correlated 0.51 to 0.77 with grain protein, against a phenotypic correlation of $-0.25$ to $-0.41$ between yield and protein, and concluded that selection on them would shift protein content.

### Where it is useful

Phenomic prediction serves decisions made on the genotypes actually measured, where total genetic value is relevant and time is not saved anyway: culling an early nursery, choosing among clones, or filling missing plots. Rincent et al. (2026, bioRxiv 10.64898/2026.10.16.757273) flew over maize and pea nurseries and predicted hybrid or line performance in separate trials, which avoids the shared-plot problem. With relatives in training, mean accuracy was 0.82 from drone traits and 0.88 from 9,548 SNPs. For new families it was 0.33 and 0.41. In simulations at an accuracy of 0.36, 36% of a nursery of 1,500 could be discarded with less than a 5% risk of losing the best entry. No prospective selection response was measured.

Its largest contribution may be indirect. A sensor model trained to reproduce yield on many plots supplies additional training phenotypes for a genomic model. In that role predictive ability is the correct criterion, as Wang et al. note.

## Measurement error and the ceiling

### An error budget

Plot values decompose into genetic value, interaction, plot error and instrument error:

$$H^2=\frac{V_G}{V_G+\dfrac{V_{GE}}{e}+\dfrac{V_\varepsilon}{er}+\dfrac{V_m}{er\,k}}$$

for $e$ environments, $r$ plots per environment and $k$ repeated passes. Better sensors and repeated passes reduce only $V_m$.

```python
def entry_h2(vg, vge, ve, vm, envs, reps, passes=1):
    """Entry-mean heritability with interaction, plot and instrument variance; repeated passes average only the last."""
    return vg / (vg + vge / envs + ve / (envs * reps) + vm / (envs * reps * passes))

print("extra passes: ", [round(entry_h2(1, 1, 3, 0.5, 1, 1, k), 3) for k in (1, 2, 8)])
print("extra plots:  ", [round(entry_h2(1, 1, 3, 0.5, 1, k), 3) for k in (1, 2, 8)])
print("extra sites:  ", [round(entry_h2(1, 1, 3, 0.5, k, 1), 3) for k in (1, 2, 8)])

print("plots per line  lines  H2   accuracy  predictive ability")
for reps in (1, 2, 4, 8):                                       # 2,400 plots in total, Me = 500 (Ch. 110)
    H, N = entry_h2(1, 0, 3, 0.5, 1, reps), 2400 // reps; acc = np.sqrt(N * H / (N * H + 500))
    print(f"{reps:14d}  {N:5d}  {H:.2f}  {acc:8.2f}  {np.sqrt(H) * acc:18.2f}")
```
```text
extra passes:  [0.182, 0.19, 0.198]
extra plots:   [0.182, 0.267, 0.41]
extra sites:   [0.182, 0.308, 0.64]
plots per line  lines  H2   accuracy  predictive ability
             1   2400  0.22      0.72                0.34
             2   1200  0.36      0.68                0.41
             4    600  0.53      0.62                0.46
             8    300  0.70      0.54                0.45
```

The variances here ($V_G=V_{GE}=1$, $V_\varepsilon=3$, $V_m=0.5$) are typical in kind for yield, where soil heterogeneity dominates. Eight passes raise $H^2$ from 0.182 to 0.198, eight plots to 0.410, and eight sites to 0.640. Sensor precision matters where it is the main term: visual scores, organ counts, and early growth.

The second table, in one environment with interaction ignored, spends 2,400 plots on more lines or more replication per line. Accuracy of the genomic model is highest with one plot per line, since replication of alleles across lines replaces replication of lines. Predictive ability is highest with four, because the validation phenotype improves. Choosing the design by cross-validated correlation with entry means picks the wrong one.

Noise in the validation phenotype limits what any predictor can show: $\mathrm{cor}(\hat g,y)\le H$. For maize G2F yield Lv et al. (2026, bioRxiv 10.64898/2026.10.03.756375) put this ceiling at 0.61 for single plots and 0.74 for two-plot means. A reported 0.45 on single plots is then three quarters of the attainable value, and a claim of 0.7 on them indicates leakage. Noise in training phenotypes acts through $Nh^2$ in the accuracy formula and can be offset by numbers; noise in validation cannot (Ch. 15).

### Spatial variation

Field error is autocorrelated: moisture, compaction and nutrients vary smoothly, with extra variance along rows and columns from machinery. Treating it as independent both inflates error and biases entries that fell in good patches. The two standard corrections are a separable autoregressive residual $\sigma^2\,\boldsymbol\Sigma_{row}(\rho_r)\otimes\boldsymbol\Sigma_{col}(\rho_c)$ plus independent error, and two-dimensional penalised splines:

```r
library(SpATS)
fit <- SpATS(response = "ndvi", genotype = "line", genotype.as.random = TRUE,
             spatial = ~ PSANOVA(col, row, nseg = c(20, 20)), random = ~ row_f + col_f, data = plots)
getHeritability(fit)
```

The correction applies to every flight and sensor trait separately. High-density covariates help it, since an aerial map of an early uniform crop shows soil variation before genotypes diverge.

### Repeatability is not validity

A sensor trait can be precisely repeatable and have nothing to do with the target. Validation has three parts. Repeatability across flights and plots gives $H^2$. The genetic correlation with the target trait, estimated from a bivariate model over several environments, gives relevance. Its stability over years and germplasm shows whether the relation is causal enough to survive selection. The last weakens as selection proceeds: once a breeding population is selected on a proxy, the correlation that justified the proxy is eroded, so the target has to be measured on a subset in every cycle.

## Livestock and clinical phenotypes

In livestock, automated recording expands the set of selectable traits. Mid-infrared spectra of routine milk samples predict fatty acids and, less accurately, methane emission and energy balance. Feed intake is recorded electronically on a few thousand animals and extended to the population by genomic prediction. The structure is the one described above: a costly target on a small reference set, a cheap proxy on the population, and a genetic correlation that has to be re-estimated.

In human cohorts, image-derived phenotypes from MRI, retinal photographs and dual-energy X-ray scans, and disease labels inferred from health records, play the same part. Two differences apply. Sensor and site effects are confounded with ancestry and recruitment instead of being randomised, and a model-imputed phenotype used in association studies transfers the genetics of its inputs to the imputed trait. An association with a predicted label is then an association with the predictors until it is confirmed in people whose outcome was measured (Ch. 100).

## Data management

Raw imagery from a single trial season runs to terabytes, and derived traits are recomputed whenever a segmentation model is improved. The minimum that makes a phenomic dataset reusable is the raw or calibrated imagery, panel readings, flight time and sensor settings, plot polygons, field layout with row and column, genotype identifiers, sowing date and management, and software versions with parameters. MIAPPE (Papoutsoglou et al. 2020, New Phytol 227:260) defines the metadata fields, and the Breeding API (BrAPI) a transport format. The most frequent irrecoverable loss is the mapping from plot polygon to genotype, and its most frequent silent error is a grid laid in the reverse direction. A check costs one line: the heritability of plant height falls to zero when plot labels are reversed.
