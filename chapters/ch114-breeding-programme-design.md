# Chapter 114 - Breeding Programme Design

- [The breeder's equation](#the-breeders-equation)
  - [Terms](#terms)
  - [Variance is consumed](#variance-is-consumed)
- [Selection on several traits](#selection-on-several-traits)
  - [The index](#the-index)
- [Diversity and optimal contributions](#diversity-and-optimal-contributions)
  - [Inbreeding as a rate](#inbreeding-as-a-rate)
  - [Which relationship matrix](#which-relationship-matrix)
  - [From contributions to matings](#from-contributions-to-matings)
  - [Choosing crosses](#choosing-crosses)
- [Cycle time against accuracy](#cycle-time-against-accuracy)
  - [Decoupling improvement from product development](#decoupling-improvement-from-product-development)
  - [Why speed alone fails](#why-speed-alone-fails)
- [Stochastic simulation](#stochastic-simulation)
  - [Why simulate](#why-simulate)
  - [Running a useful study](#running-a-useful-study)
  - [Optimising the design](#optimising-the-design)
- [Realised gain in practice](#realised-gain-in-practice)
  - [Dairy cattle](#dairy-cattle)
  - [Pigs, poultry and beef](#pigs-poultry-and-beef)
  - [Aquaculture](#aquaculture)
  - [Crops](#crops)
- [Allocating the budget](#allocating-the-budget)

A breeding programme is a closed-loop controller. Each cycle it measures candidates, estimates breeding values, selects parents, makes crosses, and passes the offspring to the next cycle, while a second output stream delivers varieties or commercial animals. Prediction accuracy is one gain in that loop. Cycle time, the number of candidates, the diversity retained and the budget split determine whether better prediction becomes faster improvement. This chapter uses breeding values and relationship matrices from Ch. 109 and genomic prediction from Ch. 110.

## The breeder's equation

### Terms

If the fraction $p$ of candidates with the highest estimated breeding values is selected, the expected genetic change per year is

$$\frac{\Delta G}{\mathrm{yr}}=\frac{i\,r\,\sigma_A}{L}.$$

- $i$ is the selection intensity, the mean of the selected fraction of a standard normal: 1.40 at 20%, 2.06 at 5%, 2.67 at 1%. It rises slowly, so ten times more candidates buys much less than ten times more gain.
- $r$ is the accuracy of the estimated breeding value among the candidates.
- $\sigma_A$ is the additive genetic standard deviation.
- $L$ is the generation interval: mean age of parents when their selected offspring are born, or in crops the time from cross to cross.

Male and female parents often have different intensity, accuracy and age. Rendel and Robertson (1950, J Genet 50:1) separate four paths of transmission, sires and dams of bulls and sires and dams of cows, and the rate is the ratio of sums, $\sum i r\sigma_A/\sum L$.

```python
import numpy as np
from scipy import stats

def intensity(p, n=None):
    """Mean of the top fraction p of a standard normal; Burrows' correction for n candidates."""
    x = stats.norm.ppf(1 - p); i = stats.norm.pdf(x) / p
    return i if n is None else i - (n - n * p) / (2 * n * p * (n + 1) * i)

schemes = {  # path: (proportion selected, accuracy, generation interval in years)
    "progeny test": {"SB": (.05, .90, 6.5), "SD": (.20, .85, 6.0), "DB": (.02, .60, 4.5), "DD": (.90, .50, 4.0)},
    "genomic":      {"SB": (.05, .75, 2.0), "SD": (.10, .75, 2.5), "DB": (.02, .70, 2.2), "DD": (.70, .60, 3.5)}}
for k, v in schemes.items():
    num = sum(intensity(p) * r for p, r, _ in v.values()); den = sum(L for *_, L in v.values())
    print(f"{k:13s} gain per year = {num/den:.2f} additive SD   (sum i*r = {num:.2f}, sum L = {den:.1f} y)")
```
```text
progeny test  gain per year = 0.22 additive SD   (sum i*r = 4.60, sum L = 21.0 y)
genomic       gain per year = 0.48 additive SD   (sum i*r = 4.86, sum L = 10.2 y)
```

The parameters are illustrative values for a dairy scheme. Under progeny testing a bull waited until daughters had completed a lactation, giving high accuracy at six to seven years. Genomic selection of calves lowers accuracy on the sire paths from 0.90 to 0.75 and more than doubles annual gain, since the sum of intervals halves.

The observed change is close to this. García-Ruiz et al. (2016, PNAS 113:E3995) analysed United States Holstein records: the generation interval for sires of bulls fell from about seven years to under two and a half, and annual gain rose by roughly 50 to 100% for yield traits and three- to fourfold for lowly heritable ones such as fertility and longevity. The larger effect on lowly heritable traits follows from Ch. 110. Their pedigree accuracy in young animals was poorest, so markers added most.

### Variance is consumed

$\sigma_A$ is not a constant. Selection of related, similar parents reduces it in three ways. Truncation creates negative covariance between loci (the Bulmer effect), which appears immediately and stabilises. Fixation of favourable alleles removes variance permanently. Drift from few parents removes variance at all loci, including those not under selection.

```python
def bulmer(h2, p, generations=6):
    """Additive variance entering each round of truncation selection on phenotype, infinitesimal model."""
    x = stats.norm.ppf(1 - p); i = intensity(p); k = i * (i - x); va, ve, out = h2, 1 - h2, []
    for _ in range(generations):
        out.append(round(float(va), 3)); va = 0.5 * va * (1 - k * va / (va + ve)) + h2 / 2      # between-family part shrinks
    return out

print("V_A by generation, top 5%, h2 = 0.5:", bulmer(0.5, 0.05))
```
```text
V_A by generation, top 5%, h2 = 0.5: [0.5, 0.392, 0.372, 0.368, 0.367, 0.366]
```

Under the infinitesimal model about a quarter of $V_A$ disappears within three generations with no change in allele frequencies, and it returns if selection stops. A projection that multiplies first-cycle response by the number of cycles overstates gain by at least that amount.

## Selection on several traits

### The index

Let $\mathbf P$ and $\mathbf G$ be phenotypic and genetic covariance matrices of the recorded traits, and $\mathbf w$ the value of a unit change in each trait. The linear index of phenotypes $I=\mathbf b'\mathbf x$ that is best correlated with the aggregate breeding value $\mathbf w'\mathbf a$ has $\mathbf b=\mathbf P^{-1}\mathbf G\mathbf w$ (Smith 1936, Ann Eugen 7:240; Hazel 1943, Genetics 28:476). With multi-trait BLUP breeding values the index reduces to $\mathbf w'\hat{\mathbf a}$, since BLUP has already applied $\mathbf P^{-1}\mathbf G$ with all relatives.

```python
def smith_hazel(P, G, w):
    b = np.linalg.solve(P, G @ w); sI = np.sqrt(b @ P @ b)
    return b, G @ b / sI, sI / np.sqrt(w @ G @ w)      # weights, response per unit intensity, accuracy for w'g

sp = np.array([1.0, 1.0, 1.0]); h2 = np.array([0.3, 0.5, 0.05])          # yield, protein, fertility; phenotypic SD = 1
rg = np.array([[1, -.4, -.35], [-.4, 1, .1], [-.35, .1, 1.]]); rp = np.array([[1, -.3, -.1], [-.3, 1, 0.05], [-.1, .05, 1.]])
sg = np.sqrt(h2); G = rg * np.outer(sg, sg); P = rp * np.outer(sp, sp)
for lab, w in {"yield only": [1, 0, 0], "economic": [1.0, .8, 3.0]}.items():
    b, R, acc = smith_hazel(P, G, np.array(w)); print(f"{lab:12s} b={np.round(b,2)} response (genetic SD)={np.round(R/sg,2)} accuracy={acc:.2f}")

def desired_gains(P, G, d): return np.linalg.solve(G, np.asarray(d))

b = desired_gains(P, G, np.array([.3, 0., 0.05]) * sg); R = G @ b / np.sqrt(b @ P @ b)
print("desired-gains response (genetic SD)", np.round(R / sg, 2))
```
```text
yield only   b=[ 0.28 -0.07 -0.01] response (genetic SD)=[ 0.56 -0.36 -0.2 ] accuracy=0.56
economic     b=[0.16 0.33 0.12] response (genetic SD)=[-0.05  0.59  0.06] accuracy=0.43
desired-gains response (genetic SD) [0.28 0.   0.05]
```

The three traits are yield, protein concentration and fertility, with unfavourable genetic correlations of $-0.40$ and $-0.35$ between yield and the others. Selecting on yield alone reduces both, and fertility falls by 0.20 genetic standard deviations per unit of intensity although no one selected against it. That is a simplified account of what happened to dairy fertility before it entered national indices. The economic index stops the decline and improves protein.

Weights come from profit functions, as partial derivatives of profit per unit of each trait, or from desired gains, where the response vector is fixed and the implied weights computed. The second is common when prices for traits such as disease resistance or methane do not exist. Its cost is visible by computing the response it forgoes in yield. Independent culling, in which candidates must pass a threshold for each trait, is less efficient than an index on the same information. It remains standard where traits are recorded in sequence, because discarding early saves the cost of later records.

Two practical errors recur. Indices built from sampled $\mathbf G$ matrices exploit estimation error, particularly with many correlated traits, so shrinkage of $\mathbf G$ is needed. And an index assumes linear value; for traits with an optimum, such as flowering time or calf size, a quadratic index or mating to the optimum is appropriate.

## Diversity and optimal contributions

### Inbreeding as a rate

The relevant measure is the rate of inbreeding per generation, $\Delta F=1/(2N_e)$. A rate of 1% corresponds to an effective size of 50. The loss is of genic variance, plus inbreeding depression from exposed recessive alleles.

BLUP and genomic BLUP raise the correlation between estimated values of relatives, so truncation picks whole families. The gain is immediate and the cost arrives later. Optimal contribution selection (OCS) makes the trade explicit. Let $c_i$ be the share of the next generation's genes from candidate $i$, and $\hat u_i$ its breeding value (Meuwissen 1997, J Anim Sci 75:934; Woolliams et al. 2015, J Anim Breed Genet 132:89):

$$\max_{\mathbf c}\ \mathbf c'\hat{\mathbf u}\quad\text{s.t.}\quad \tfrac12\mathbf c'\mathbf G\mathbf c\le \bar C_{t+1},\quad \mathbf 1'\mathbf c=1,\quad \mathbf c\ge \mathbf 0,$$

with one sum-to-half constraint per sex where sexes are separate. $\tfrac12\mathbf c'\mathbf G\mathbf c$ is the mean coancestry of the parents, which becomes the inbreeding of their descendants under random mating. A constant rate sets $\bar C_{t+1}=\bar C_t+\Delta F(1-\bar C_t)$. This is a mean-variance portfolio problem with relationships as the risk matrix.

```python
def ocs(u, G, cmax):
    """Meuwissen (1997): maximise c'u subject to sum(c) = 1, c'Gc / 2 <= cmax, c >= 0."""
    act = np.arange(len(u))
    while True:
        Gi = np.linalg.inv(G[np.ix_(act, act)]); one = Gi.sum(1); s = one.sum(); ua = u[act]
        slack = 2 * cmax - 1 / s                                  # c'Gc allowed beyond the minimum attainable
        if slack <= 1e-9: c = one / s                             # target unreachable: minimum-coancestry solution
        else:
            quad = ua @ Gi @ ua - (one @ ua)**2 / s
            l0 = np.sqrt(max(quad, 1e-12) / (4 * slack)); l1 = (one @ ua - 2 * l0) / s
            c = Gi @ (ua - l1) / (2 * l0)
        if c.min() >= -1e-10: break
        act = np.delete(act, np.flatnonzero(c < 0)) if (c < 0).sum() < len(act) - 2 else np.delete(act, np.argmin(c))
    out = np.zeros(len(u)); out[act] = c.clip(0); return out / out.sum()

rng = np.random.default_rng(0)
fam = np.repeat(np.arange(20), 10); G = 0.5 * (fam[:, None] == fam) + 0.5 * np.eye(200)      # 20 full-sib families of 10
u = 0.7 * rng.normal(size=20)[fam] + 0.7 * rng.normal(size=200)
top = np.zeros(200); top[np.argsort(-u)[:10]] = 0.1
print(f"top 10 equally:        merit {top @ u:.2f}  coancestry {top @ G @ top / 2:.3f}  families used {len(set(fam[top > 0]))}")
for cmax in (0.08, 0.06, 0.04):
    c = ocs(u, G, cmax); k = c > 1e-6
    print(f"OCS, coancestry<={cmax:.2f}: merit {c @ u:.2f}  coancestry {c @ G @ c / 2:.3f}  parents {k.sum():3d}  families {len(set(fam[k])):2d}  largest c {c.max():.2f}")
```
```text
top 10 equally:        merit 1.91  coancestry 0.080  families used 5
OCS, coancestry<=0.08: merit 2.05  coancestry 0.080  parents  16  families 10  largest c 0.23
OCS, coancestry<=0.06: merit 1.89  coancestry 0.060  parents  19  families 11  largest c 0.18
OCS, coancestry<=0.04: merit 1.63  coancestry 0.040  parents  31  families 14  largest c 0.12
```

At the coancestry that truncation produces, OCS obtains more merit by weighting parents unequally. Tightening the constraint spreads contributions over more families and costs merit. The function solves the quadratically constrained problem in closed form and removes candidates with negative contributions in turn, which is Meuwissen's algorithm. General solvers use second-order cone programming.

### Which relationship matrix

The choice of $\mathbf A$ or $\mathbf G$ in the constraint is unsettled, because two studies answer different questions.

Sonesson, Woolliams and Meuwissen (2012, Genet Sel Evol 44:27) constrained inbreeding to 0.5% per generation by pedigree while selecting on genomic breeding values. The realised rate at identity-by-descent loci was 2.1%. Genomic selection fixes segments that a pedigree cannot see. With a genomic constraint the realised rate was 0.51%. They conclude that breeding values and diversity should be managed with the same information.

Henryon et al. (2019, Genet Sel Evol 51:39) compared the two at the same realised rate of true inbreeding. Pedigree control then gave 1.5 to 5.7% more gain with genomic breeding values, and 14 to 33% more with pedigree BLUP. A genomic constraint penalises every allele-frequency change, including the desired changes at markers linked to QTL, whereas pedigree control limits drift only.

Together they imply that pedigree control needs a tighter nominal target that is checked against genomic inbreeding, and that genomic control delivers the nominal target at some cost in gain.

### From contributions to matings

Contributions are real numbers and matings are integers. Salazar-Treviño and Gómez-Rocha (2026, bioRxiv 10.64898/2026.12.03.770843) bound the loss from rounding at 0.75% of gain with 150 or more matings, but find up to 9.9% at 30 matings. Rounded plans exceeded the coancestry budget by as much as 62%, so the constraint has to be recomputed on the final integer plan.

Mate allocation is a second step. Given the parents, pairs can be chosen to minimise progeny inbreeding, avoid carriers of the same recessive defect, exploit dominance, or maximise the best progeny.

### Choosing crosses

In crops the product is the best line in a cross, not the mean. The usefulness of a cross is $\mu+i\,r\,\sigma_{cross}$. Given marker effects and a genetic map the variance among recombinant progeny is available in closed form (Lehermeier, Teyssèdre and Schön 2017, Genetics 207:1651): for doubled haploid lines from an F1, $\sigma^2=\sum_{jk}d_jd_k(1-2r_{jk})$, with $d_j$ half the difference between the parents' homozygous values and $r_{jk}$ the recombination fraction.

```python
def cross_usefulness(hap1, hap2, beta, pos, i=2.06):
    """Mean and genetic SD of doubled haploids from an F1 of two inbreds (0/1 haplotypes, position in Morgans, one chromosome)."""
    d = (hap1 - hap2) * beta                                      # half the difference between homozygotes, signed by parent
    r = 0.5 * (1 - np.exp(-2 * np.abs(pos[:, None] - pos)))       # Haldane recombination fraction
    sd = np.sqrt(d @ (1 - 2 * r) @ d); mean = (hap1 + hap2) @ beta
    return mean, sd, mean + i * sd

pos = np.sort(rng.random(400)) * 1.5; beta = rng.normal(0, 0.1, 400); P = (rng.random((40, 400)) < 0.5).astype(float)
gv = 2 * P @ beta; pairs = [(i, j) for i in range(40) for j in range(i)]
U = np.array([cross_usefulness(P[i], P[j], beta, pos) for i, j in pairs])
bm, bu = U[:, 0].argmax(), U[:, 2].argmax()
print("best by parent mean:  mean %.2f  sd %.2f  usefulness %.2f" % tuple(U[bm])); print("best by usefulness:   mean %.2f  sd %.2f  usefulness %.2f" % tuple(U[bu]))
print("correlation of parent mean with usefulness: %.2f; range of within-cross sd %.2f to %.2f" % (np.corrcoef(U[:, 0], U[:, 2])[0, 1], U[:, 1].min(), U[:, 1].max()))
```
```text
best by parent mean:  mean -0.54  sd 1.17  usefulness 1.86
best by usefulness:   mean -2.29  sd 2.29  usefulness 2.43
correlation of parent mean with usefulness: 0.86; range of within-cross sd 0.39 to 2.50
```

The cross with the best parental mean is not the most useful one. Alleles in coupling raise the variance and alleles in repulsion cancel. Optimal cross selection adds a diversity constraint to usefulness over the whole crossing plan. With estimated effects, $\sigma_{cross}$ is shrunk and should be computed over posterior samples of the effects, because the variance of a shrunken estimate understates it.

## Cycle time against accuracy

### Decoupling improvement from product development

In inbred-line breeding a conventional cycle takes four to eight years: cross, derive lines, test in successively larger trials, and recycle the best. Genomic selection inserted at one trial stage improves accuracy or saves a year. A larger change is to separate the two purposes. Gaynor et al. (2017, Crop Sci 57:2372) define a two-part programme. A population-improvement part performs rapid recurrent genomic selection on seedlings, several cycles a year, and a product-development part extracts lines from it, tests them, and returns training data. In simulations at equal cost over 40 years the two-part design gave 2.36 to 2.47 times the gain of a conventional programme and 1.31 to 1.46 times that of the best single-pipeline genomic design. Gorjanc, Gaynor and Hickey (2018, Theor Appl Genet 131:1953) found that at four cycles per year optimal cross selection gave 78% more long-term gain than truncation when few parents were used, and 15% more when many were.

### Why speed alone fails

Rapid cycling spends variance and moves candidates away from the training set. The simulation compares four schemes with the same 200 candidates per cycle and a trait with $h^2=0.3$. Phenotypic selection takes four years per cycle. Genomic selection takes one, starting from 400 phenotyped individuals, with either no further phenotyping or 100 new records a year and an eight-year training window. OCS limits coancestry growth to 1% per cycle.

```python
C, L = 10, 200
def gametes(H, par, rng):
    n = len(par); sw = rng.random((n, C, L)) < 0.005; sw[:, :, 0] = rng.random((n, C)) < 0.5
    return np.where(np.cumsum(sw, 2) % 2 == 0, H[par, 0], H[par, 1])

def cross(H, c, n, rng):
    """n offspring; 2n gametes allocated to parents in proportion to c by systematic sampling, then paired at random."""
    par = np.searchsorted(np.cumsum(c), (np.arange(2 * n) + rng.random()) / (2 * n) * (1 - 1e-12)); par = rng.permutation(par)
    return np.stack([gametes(H, par[:n], rng), gametes(H, par[n:], rng)], 1)

geno = lambda H: H.sum(1).reshape(len(H), -1).astype(float)

def programme(scheme, years, rng_seed, n=200, h2=0.3):
    rng = np.random.default_rng(rng_seed)
    p = rng.beta(1, 1, (C, L)).clip(.05, .95); H = (rng.random((100, 2, C, L)) < p).astype(np.int8)
    for _ in range(20): H = cross(H, np.full(len(H), 1 / len(H)), 100, rng)
    H = cross(H, np.full(100, .01), n, rng); X = geno(H); p0 = X.mean(0) / 2; seg = np.flatnonzero((p0 > .02) & (p0 < .98))
    qtl = rng.choice(seg, 200, replace=False); mk = np.setdiff1d(seg, qtl); a = rng.normal(size=200)
    a /= (X[:, qtl] @ a).std(); g0 = (X[:, qtl] @ a).mean(); k = np.sqrt((2 * p0[mk] * (1 - p0[mk])).sum())
    tv = lambda X: X[:, qtl] @ a - g0; Zf = lambda X: (X[:, mk] - 2 * p0[mk]) / k; ve = (1 - h2) / h2
    phen = lambda X: tv(X) + rng.normal(0, np.sqrt(ve), len(X)); q = lambda X: X[:, qtl].mean(0) / 2
    genic0 = (2 * q(X) * (1 - q(X)) * a**2).sum(); log = []
    TZ, Ty, Tt = [Zf(X)], [phen(X)], [np.zeros(n)]                    # year-0 training set
    if scheme != "phenotypic": X1 = geno(cross(H, np.full(n, 1 / n), n, rng)); TZ.append(Zf(X1)); Ty.append(phen(X1)); Tt.append(np.zeros(n))
    step = 4 if scheme == "phenotypic" else 1
    for t in range(0, years + 1, step):
        X = geno(H); Z = Zf(X); G = Z @ Z.T
        if scheme == "phenotypic": u = phen(X)
        else:
            Zt, yt, tt = np.concatenate(TZ), np.concatenate(Ty), np.concatenate(Tt); D = (tt[:, None] == np.unique(tt)) * 1.0
            V = Zt @ Zt.T + ve * np.eye(len(yt)); ViD = np.linalg.solve(V, D); b = np.linalg.solve(D.T @ ViD, ViD.T @ yt)
            u = Z @ (Zt.T @ np.linalg.solve(V, yt - D @ b))
        log.append((t, tv(X).mean(), (2 * q(X) * (1 - q(X)) * a**2).sum() / genic0, np.corrcoef(u, tv(X))[0, 1]))
        if "OCS" in scheme:
            cbar = G.mean() / 2; c = ocs(u, G + 0.01 * np.eye(n), cbar + 0.01 * (1 - cbar))
        else: c = np.zeros(n); c[np.argsort(-u)[:10]] = 0.1
        if "retrained" in scheme:
            i = rng.choice(n, 100, replace=False); TZ.append(Z[i]); Ty.append(phen(X[i])); Tt.append(np.full(100, t + 1.0))
            TZ, Ty, Tt = TZ[-8:], Ty[-8:], Tt[-8:]
        H = cross(H, c, n, rng)
    return {t: v for t, *v in log}

print("scheme                    gain (SD) at year 4, 8, 20    genic variance left at 8, 20    accuracy at 0, 4, 20")
for s in ("phenotypic", "genomic, model frozen", "genomic, retrained", "genomic, retrained, OCS"):
    R = [programme(s, 20, r) for r in range(8)]; m = {t: np.mean([r[t] for r in R], 0) for t in R[0]}
    print(f"{s:25s} {m[4][0]:9.1f} {m[8][0]:5.1f} {m[20][0]:5.1f} {m[8][1]:23.2f} {m[20][1]:5.2f} {m[0][2]:21.2f} {m[4][2]:5.2f} {m[20][2]:5.2f}")
```
```text
scheme                    gain (SD) at year 4, 8, 20    genic variance left at 8, 20    accuracy at 0, 4, 20
phenotypic                      1.0   2.0   4.5                    0.87  0.63                  0.54  0.52  0.40
genomic, model frozen           2.4   2.9   3.3                    0.39  0.08                  0.66  0.08 -0.11
genomic, retrained              2.6   4.2   6.2                    0.23  0.01                  0.66  0.40  0.16
genomic, retrained, OCS         1.9   3.1   6.4                    0.86  0.62                  0.66  0.35  0.45
```

The frozen model gains rapidly and stalls: accuracy is 0.08 after four cycles and negative by the end, since the markers with estimated effects have been fixed and the remaining variance is what the model missed. Retraining nearly doubles the final gain. Truncation then exhausts the population, with 1% of genic variance left at year 20 and accuracy near 0.16. OCS trails until after year 8, is level by year 20, and still has 62% of the variance and an accuracy of 0.45 for the years that follow. The planning horizon decides which scheme is best, and a programme judged on a five-year grant will choose the wrong one.

Published optimisation shows the same pressure. Hassanpour et al. (2025, bioRxiv 10.1101/2025.05.01.651521) applied an evolutionary algorithm to an AlphaSimR wheat programme at a fixed budget of \$504,000. Optimising for gain alone raised it by 32.6% and lost 73% of genetic variance, against 43% in the baseline. The solution made many more, smaller families and replaced nearly all parents each cycle. An objective that weighted diversity raised gain by 4.5% and diversity by 9.1%.

## Stochastic simulation

### Why simulate

The breeder's equation predicts one cycle for one trait at equilibrium. Linkage, changing variance, multi-stage selection, retraining and overlapping generations interact, and field comparison of programmes takes decades. Simulation at the level of individual genomes has therefore become the standard evaluation method. AlphaSimR (Gaynor, Gorjanc and Hickey 2021, G3 11:jkaa017) provides coalescent-based founders, traits with additive, dominance, epistatic and GxE architecture, crossing, doubled haploids and genomic prediction. MoBPS (Pook, Schlather and Simianer 2020, G3 10:1915) is an alternative oriented to livestock, and ChromaX runs simulations in JAX on accelerators.

```r
library(AlphaSimR)
founders <- runMacs(nInd = 50, nChr = 21, segSites = 400, inbred = TRUE, species = "WHEAT")
SP <- SimParam$new(founders)
SP$addTraitAG(nQtlPerChr = 100, mean = 0, var = 1, varGxE = 1.5)    # additive trait with GxE
SP$addSnpChip(nSnpPerChr = 200)
varPlot <- 4                                                        # plot error variance

parents <- newPop(founders)
f1    <- randCross(parents, nCrosses = 100)
lines <- setPheno(makeDH(f1, nDH = 20), varE = varPlot, reps = 1)    # preliminary yield trial
train <- lines; out <- data.frame()

for (cycle in 1:20) {
  model <- RRBLUP(train, use = "pheno")
  f1    <- setEBV(f1, model)
  # population improvement: a genomic cycle on F1 plants with restricted loss of heterozygosity
  sel <- selectOC(f1, nInd = 30, use = "ebv", inbrTarget = 0.01)
  f1  <- setEBV(randCross(sel, nCrosses = 100), model)
  if (cycle %% 4 == 0) {                                            # product development and retraining
    lines <- setEBV(makeDH(selectInd(f1, nInd = 40, use = "ebv"), nDH = 25), model)
    trial <- setPheno(selectInd(lines, nInd = 200, use = "ebv"), varE = varPlot, reps = 4)
    train <- c(train, trial)
  }
  out <- rbind(out, data.frame(cycle, gain = meanG(f1), varG = drop(varG(f1)),
                               accuracy = drop(cor(gv(f1), ebv(f1)))))
}
```

The script follows the interface of AlphaSimR 3.0.2 (December 2026), where `selectOC` implements an equal-contribution approximation to OCS with the target expressed as proportional loss of heterozygosity. `setPheno` takes heritability relative to the founder population, so `varE` is the safer argument once variance has changed.

### Running a useful study

- **Burn-in.** Start comparison after several simulated decades of the existing programme, so that allele frequencies, LD and family structure resemble a selected population. Comparisons from unselected founders exaggerate variance and accuracy.
- **Common random numbers.** Run all schemes from the same burn-in replicate and compare within replicates; the variance of the difference falls by a large factor.
- **Equal cost.** Convert every scheme to plots, genotypes and crosses at stated prices.
- **Sensitivity.** Vary QTL number, effect distribution, GxE variance, and heritability. A ranking that reverses within the plausible range is the result to report.
- **Endpoints.** Mean gain, genic variance, accuracy per cycle, and the value of the best released line, with replicate intervals.

Simulations inherit their assumptions. When the simulated trait is the one that the prediction model assumes, additive with many small effects, accuracy is overstated relative to the field. New mutation, epistasis, unrecorded pedigree errors and changing breeding goals are usually absent.

### Optimising the design

Evaluating one design takes minutes to hours and returns a noisy value. Bayesian optimisation and evolutionary algorithms suit that regime for tens of continuous and categorical design variables. Reinforcement learning treats the programme as a sequential decision problem in which the action depends on the current population. Younis et al. (2024, arXiv:2406.03932) trained a policy that scores plants for selection over ten generations and obtained about 6% more than standard genomic selection. The marker effects were assumed known and the reward was the best individual in the last generation, a setting in which look-ahead selection also beats truncation. A baseline of OCS or optimal cross selection with the same horizon is the comparison that would show whether a learned policy adds anything, and robustness to a wrong simulator is the main obstacle to use.

## Realised gain in practice

### Dairy cattle

Dairy adopted genomic selection first because it had the right structure: very large phenotyped populations through artificial insemination, small $N_e$, a long interval to shorten and high value per bull. The gains in the United States are quoted above. In France, Doublet et al. (2019, Genet Sel Evol 51:52) report annual genetic gain higher by 33% in Holstein, 50% in Montbéliarde and 71% in Normande, with generation intervals divided by 1.7 to 2. Inbreeding measured from runs of homozygosity in Holstein rose from 0.080 to 0.55% per year, or from 0.39 to 1.36% per generation, above the usual 1% guideline. The other two breeds showed no significant change. García-Ruiz et al. saw little effect on pedigree inbreeding in the period they studied and noted that equilibrium had not been reached. Shorter intervals raise the annual rate of inbreeding even at a constant rate per generation.

### Pigs, poultry and beef

Pig and broiler nuclei already had short intervals, so genomic selection there works mainly through accuracy for traits measured on relatives: sex-limited, carcass, late-life and disease traits, and crossbred performance of purebred candidates. The genetic correlation between purebred and crossbred performance is below one, and training on crossbred records addresses it directly. Beef populations have weaker family structure, more breeds and patchier recording, and multi-breed single-step evaluations with metafounders are used.

### Aquaculture

Fish and shellfish have the most favourable biology for genomic selection within families. One pair produces thousands of offspring, so siblings of candidates can be challenged with a pathogen or slaughtered for fillet traits that cannot be recorded on the breeding animals. Pedigree evaluation gives all untested siblings the same value. Markers separate them, which exposes the half of $V_A$ that segregates within families.

Houston et al. (2020, Nat Rev Genet 21:389) compile species comparisons and report median increases in accuracy over pedigree of 24% for growth traits and 22% for disease resistance. They note that 1,000 to 2,000 SNPs are usually enough where training animals are close relatives. For sea-lice resistance in Atlantic salmon, Tsai et al. (2016, Genet Sel Evol 48:47) found a plateau near 5,000 SNPs. Accuracy was 0.34 to 0.61 within a population and 0.05 to 0.11 when predicting from one population to another, so training must be renewed each generation in the breeding population itself. Selective breeding is recent in most species. Houston et al. cite growth gains averaging 13% per generation in salmon, well above those in terrestrial livestock.

Large effects are more common than in long-selected livestock. A QTL for resistance to infectious pancreatic necrosis in salmon was moved into commercial use by marker-assisted selection. The design implication is a hybrid: fixed effects or direct selection for known major loci and GBLUP for the remainder.

### Crops

Genomic selection is routine in large private maize programmes and in several public ones. Reported realised gains are mixed. In Brazilian cassava, regressing genomic breeding values on selection cycle over four cycles from 2011 to 2024 gave a gain in dry root yield of 0.47 t/ha per cycle, 5.41% of the starting level, no significant change in total fresh root yield or dry matter content, and a decline of 3.97% per cycle in harvest index (de Freitas et al. 2026, bioRxiv 10.64898/2026.07.18.739356, Table 2). The text of that paper gives the slope as 0.44 and describes gains of 1.5 to 5% as cumulative, while its table and methods define them per cycle. Correlated losses in some traits are what the index calculation above predicts. The estimate also rests on model predictions, so it is not an independent check of the model.

Measuring realised gain needs a connection across years: long-term checks, era trials of varieties from different decades grown together, or a mixed model that separates genetic trend from year effects through relationships. A regression of trial means on year confounds gain with weather and management.

## Allocating the budget

Cycle time, the definition of the selection target, the number of plots and environments that generate training data, and intensity all enter the breeder's equation directly, while the choice among good prediction models moves $r$ by hundredths (Ch. 110, Ch. 111). Several consequences follow.

- **Phenotyping is the training set.** Genotyping without continued phenotyping reproduces the frozen model above.
- **Genotype to select, sparsely at high density.** Parents are sequenced or typed on a dense panel and candidates on a cheap one with imputation (Ch. 46).
- **Retain candidates near the training set.** Update training with the parents of the current cycle.
- **Protect the long term explicitly.** Set $\Delta F$ or an equivalent target before the cycle, and report it with the gain.
- **Introduce variation deliberately.** Elite by exotic crosses lower the mean at first; pre-breeding with genomic selection in a parallel population closes the gap before introduction. Edited alleles enter at the same point, with selection continuing around them (Ch. 115).
- **Keep the pipeline reproducible.** Selection decisions depend on versioned genotypes, pedigree, model settings and index weights, and a wrong sample label propagates through all descendants.
