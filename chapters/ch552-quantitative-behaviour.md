# Chapter 552 - Quantitative Behaviour

- [Supervised ethograms](#supervised-ethograms)
- [Unsupervised syllables](#unsupervised-syllables)
- [Do syllables beat distance travelled?](#do-syllables-beat-distance-travelled)
- [Behaviour as a phenotype for genetics](#behaviour-as-a-phenotype-for-genetics)
- [Reproducibility across laboratories](#reproducibility-across-laboratories)
- [What a behavioural result should state](#what-a-behavioural-result-should-state)

Behaviour is the most integrated phenotype an animal has and the least standardized one to measure. Pose tracking (Ch. 551) supplies coordinates. Turning coordinates into behaviour requires deciding what the units are, and the two available strategies answer that in opposite ways: supervised classifiers reproduce the categories a human already holds, and unsupervised models propose categories from the regularities of movement. Both now run at the scale of genetic and drug screens. The hard problems have become agreement, between annotators, between methods and between laboratories.

Neural correlates of behaviour are Ch. 557; this chapter concerns the measurement itself.

## Supervised ethograms

An ethogram is a list of behaviours with definitions. A supervised classifier learns to apply it from labelled frames, using pose-derived features such as distances, angles and speeds, or learned video features. The approach inherits its ceiling from the labels.

The disagreement in the labels has been measured. Eight trained annotators from one laboratory scored the same ten videos for attack, mounting and close investigation during development of the MARS system (Segalin et al., *eLife* 2021, 10:e63720). They differed on when behaviours start, on where investigation becomes attack and on whether to merge consecutive bouts. Agreement was lower between people than within one person rescoring ten or more months later, and it tracked bout length, since disputed boundaries are a larger share of short bouts. A classifier trained on one annotator's labels outperformed one trained on pooled labels. The pooled version was learning an average of incompatible definitions.

Across laboratories the problem grows. The Days of our Mice benchmark collected over 600 videos of social behaviour from 15 laboratories, and 121 raw label names collapsed to 46 distinct behaviours, 33 of them annotated consistently enough to use (2026, bioRxiv 10.64898/2026.10.18.758876). Some classifiers transferred to other laboratories' data at no loss and others failed, which could reflect a technical shift or a real difference in what "chase" means; the data cannot always say which. The best public classifiers reached a per-laboratory macro F1 of 0.66. Only 29 of 82 estimated total time in the behaviour to within 10%, and 12 of 82 estimated the number of bouts that well.

Those last figures point to a common mistake. Frame-level F1 is a measure of labels, and experiments report durations and counts. A classifier with a stable known error can still give an unbiased duration if the error is corrected for, while bout counts are very sensitive to flicker.

```python
import numpy as np


def bouts(x):
    """(start, end) pairs of runs of True."""
    d = np.diff(np.r_[0, np.asarray(x, int), 0])
    return np.c_[np.flatnonzero(d == 1), np.flatnonzero(d == -1)]


def merge_gaps(x, gap):
    y = np.asarray(x, bool).copy()
    b = bouts(y)
    for (_, e), (s, _) in zip(b[:-1], b[1:]):
        if s - e < gap:
            y[e:s] = True
    return y


def corrected_fraction(pred, sens, spec):
    """Rogan-Gladen: true time fraction from a classifier's, given its
    sensitivity and specificity measured on held-out animals."""
    return float(np.clip((pred.mean() + spec - 1) / (sens + spec - 1), 0, 1))


rng = np.random.default_rng(0)
fps, T = 30, 30 * 1800
truth = np.zeros(T, bool)
for s in rng.choice(T - 90, 60, replace=False):
    truth[s:s + rng.integers(20, 90)] = True
flip = np.where(truth, rng.random(T) < 0.15, rng.random(T) < 0.03)
pred = truth ^ flip
tp = (pred & truth).sum()
print("frame F1 %.2f" % (2 * tp / (pred.sum() + truth.sum())))
print("time fraction: truth %.3f, raw %.3f, corrected %.3f" % (
    truth.mean(), pred.mean(), corrected_fraction(pred, 0.85, 0.97)))
print("bouts: truth", len(bouts(truth)), "| raw", len(bouts(pred)))
```

The correction requires sensitivity and specificity to be the same in both experimental groups. If a mutant is smaller or moves differently, they are not, and a classifier trained on controls can manufacture or hide an effect. Validating on held-out animals from each group is the control for this, and it is seldom reported.

## Unsupervised syllables

Unsupervised methods look for structure in movement without a list of names. Motion Sequencing, MoSeq, rests on an empirical observation: in three-dimensional depth video, mouse pose changes in blocks of roughly 200 to 900 ms, with a mean near 350 ms, separated by fast transitions (Wiltschko et al., *Neuron* 2015, 88:1121). The model that captures this is an autoregressive hidden Markov model. Each hidden state, or syllable, is a linear dynamical rule for how pose evolves, and a sticky transition matrix sets how long states persist:

x<sub>t</sub> = A<sub>z(t)</sub> x<sub>t−1</sub> + b<sub>z(t)</sub> + noise,  z<sub>t</sub> ~ π<sub>z(t−1)</sub>

In the original study about 60 syllables were used reliably. The model found that homozygous *Ror1b* mutants had acquired a distinct waddling gait and that heterozygotes, previously described as normal, paused more. It also distinguished two kinds of change: exposure to fox odour introduced no new syllables, and altered the order in which existing ones occurred.

Applying the model to two-dimensional keypoints failed at first, for a reason belonging to Ch. 551. Keypoints jitter at frequencies above about 8 Hz, and the model interpreted jitter as switching. Filtering did not fix it. Keypoint-MoSeq (Weinreb et al., *Nat. Methods* 2024, 21:1329) adds a layer in which keypoints are noisy observations of a latent pose, with noise estimated per keypoint and per frame, and so attributes an implausible jump to the camera. The effect can be reproduced in a small model.

```python
def fit_arhmm(x, K, kappa=0.98, iters=40, seed=0):
    """EM for a Gaussian AR(1)-HMM with sticky transitions of fixed weight.
    x (T, d). Returns the most probable state per frame."""
    rng = np.random.default_rng(seed)
    X = np.c_[x[:-1], np.ones(len(x) - 1)]; Y = x[1:]
    n, d = Y.shape
    # initialise from k-means on local velocity
    v = Y - x[:-1]
    C = v[rng.choice(n, K, replace=False)]
    for _ in range(20):
        a = ((v[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.stack([v[a == k].mean(0) if (a == k).any() else C[k] for k in range(K)])
    g = np.eye(K)[a] * 0.9 + 0.1 / K
    P = kappa * np.eye(K) + (1 - kappa) / K
    for _ in range(iters):
        L = np.empty((n, K))
        for k in range(K):
            w = g[:, k:k + 1]
            W = np.linalg.solve((w * X).T @ X + 1e-3 * np.eye(d + 1), (w * X).T @ Y)
            r = Y - X @ W
            S = (w * r).T @ r / w.sum() + 1e-4 * np.eye(d)
            _, ld = np.linalg.slogdet(S)
            L[:, k] = -0.5 * ((r @ np.linalg.inv(S) * r).sum(1) + ld)
        B = np.exp(L - L.max(1, keepdims=True))
        f, c = np.empty((n, K)), np.empty(n)              # scaled forward pass
        p = np.full(K, 1 / K)
        for t in range(n):
            q = (p if t == 0 else f[t - 1] @ P) * B[t]
            c[t] = q.sum(); f[t] = q / c[t]
        b = np.ones(K); g = np.empty((n, K))              # scaled backward pass
        for t in range(n - 1, -1, -1):
            g[t] = f[t] * b
            b = P @ (B[t] * b) / c[t]
        g /= g.sum(1, keepdims=True)
    return g.argmax(1)


def durations(z):
    e = np.flatnonzero(np.diff(z)) + 1
    return np.diff(np.r_[0, e, len(z)])


# Three movement programmes with 12-frame (400 ms) minimum bouts at 30 fps.
rates = np.array([[1.2, 0.0], [-0.8, 0.9], [-0.3, -1.1]])
z = np.concatenate([np.full(rng.integers(12, 40), k)
                    for k in rng.integers(0, 3, 160)])[:3000]
pose = np.empty((3000, 2)); pose[0] = 0
for t in range(1, 3000):
    pose[t] = 0.97 * pose[t - 1] + rates[z[t]] + rng.normal(0, 0.15, 2)
jump = np.zeros((3000, 2))                               # tracker alternates between
for t in rng.choice(2985, 90, replace=False):            # two candidate locations
    jump[t:t + 14] = 3.5 * (rng.random((14, 1)) < 0.5)
for name, obs in [("clean pose", pose), ("with jitter", pose + jump)]:
    d = durations(fit_arhmm(obs, 6)) / 30 * 1000
    print(f"{name:12s} states entered {len(d):4d} (true {len(durations(z))})"
          f" | median {np.median(d):4.0f} ms | shorter than 100 ms {(d < 100).mean():.2f}")
```

The behaviour is identical in both runs. Hopping between two candidate locations has consistent dynamics of its own, so the model spends states on it and enters more than twice as many bouts as occurred.

Two modelling choices determine what comes out. The first is timescale. The stickiness parameter is set by the user to give a median duration near 400 ms, which the authors describe as a target they chose. At longer targets a fly's stride cycle merges from six phases to two, and at shorter ones mouse syllables become coupled to breathing. Behaviour is organized at several timescales, and a single-timescale model reports the one it was asked for. The second is initialization. Different random seeds give somewhat different segmentations, and the authors recommend fitting many and choosing a consensus model.

Alternatives use different objectives. MotionMapper embeds wavelet spectra of posture and finds density peaks, B-SOiD clusters pose features with a density-based method, and VAME fits a recurrent variational model. On the same open-field data these produced median state durations of 33 to 100 ms against about 400 ms for Keypoint-MoSeq, whose boundaries aligned better with changes in inertial sensor and dopamine signals. The comparison was made by the developers of one of the methods, who also state that its advantage on supervised benchmarks was modest overall.

A syllable is a statistical object. Naming it "rear" or "scrunch" after watching examples is an annotation step with the reliability problems of any other, and syllable 17 in one fit has no relation to syllable 17 in another. Studies that compare groups have to fit one model to all animals together, or apply a frozen model to new data.

## Do syllables beat distance travelled?

The central claim for unsupervised segmentation in pharmacology is that it carries more information than classical summaries. It has been re-examined.

Wiltschko et al. (*Nat. Neurosci.* 2020, 23:1433) recorded hundreds of mice given one of 15 drugs or vehicle and reported that syllable usage identified the treatment far better than scalar measures such as speed and position. Ritter and Bogadhi reanalysed the public data (2026, bioRxiv 10.64898/2026.08.12.744023). They reproduced the original gap, F1 of about 0.45 for scalars against 0.66 for syllables, and traced most of it to analysis choices that disadvantaged the scalar features: the regularization search did not extend far enough to reach the scalar optimum, and histogram counts were not rescaled before a scale-sensitive classifier. With a nearest-centroid classifier the scalars rose to 0.59 and the syllables stayed where they were, an 11% advantage in place of about 50%. For their two best classifiers the difference became significant only when more than six to ten treatment groups had to be told apart. The authors work at a pharmaceutical company and could not obtain data for some of the original animals. They conclude that syllables are useful and that their advantage depends on the density of the comparison.

A separate experiment by the same group compared scalar aggregation, Keypoint-MoSeq, VAME, SimBA and A-SOiD on 157 mice given amphetamine, modafinil or seltorexant, and found no significant difference between methods in detecting or discriminating treatments (2026, bioRxiv 10.64898/2026.07.20.739643). Groups were small and stimulants dominated the set, which favours locomotion as a readout.

The practical reading is that a tuned scalar baseline is a required control. When a segmentation method wins, the paper should show that it wins over distance, speed, position and body length given the same classifier search.

## Behaviour as a phenotype for genetics

Behavioural traits are heritable and polygenic, and measuring them automatically changes what mapping can reach. Geuther et al. (*eLife* 2021, 10:e63207) trained a video network to detect grooming at the level of agreement between human observers, applied it to 2,457 mice from 62 strains, and mapped the results. Heritability ranged from 6% to 68% over 24 grooming and open-field traits, with 22 of them above 20%, and association mapping gave 130 loci. Season, time of day and room of origin also affected grooming. Hand scoring 2,252 hours of video would not have been attempted.

Three considerations carry over from other high-dimensional phenotypes (Ch. 113, Ch. 533). Traits from one video are strongly correlated, so the number of independent tests is far below the number of traits. Many behavioural differences between genotypes are consequences of body size, vision, hearing or motor ability, so a change in exploration needs sensory and motor controls before it is attributed to cognition or affect. And the unit of replication is the litter or cage where treatment or genotype is assigned at that level.

Behaviour also reaches drug discovery as a screen in its own right. Rihel et al. (*Science* 2010, 327:348) recorded rest and activity of zebrafish larvae in multiwell plates over days, clustered compounds by profile, and recovered shared mechanisms, including roles for ERG channels and inflammatory signalling in regulating rest and activity. Profiling of this kind works by similarity to known compounds. It proposes mechanism, and it cannot distinguish a specific effect from general sickness without a concentration series and a toxicity profile.

## Reproducibility across laboratories

In 1999 three laboratories tested eight mouse strains on the same behavioural battery with matched equipment, protocols and as much of the environment as could be equalized. Strain differences were large, and their pattern still varied between laboratories (Crabbe, Wahlsten and Dudek, *Science* 284:1670). The experiment showed that standardization within a laboratory does not remove the interaction between genotype and laboratory. It hides it, since each laboratory holds its own unrecorded factors constant.

The consequence is statistical. A difference between genotypes in one laboratory contains the genotype effect and the genotype-by-laboratory interaction, and the usual test charges only the within-group variance. The interaction variance *σ*²<sub>G×L</sub> has to be added to the squared standard error, and since one laboratory cannot estimate it, it is borrowed from multi-laboratory databases as a ratio *γ* = *σ*<sub>G×L</sub>/*σ*.

```python
from scipy import stats


def gxl_test(a, b, gamma):
    """Two-group test whose standard error includes genotype-by-laboratory
    variance, gamma^2 * s^2 per group; Satterthwaite degrees of freedom with
    gamma treated as estimated from ~20 laboratories' worth of contrasts."""
    na, nb = len(a), len(b)
    s2 = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    w, g = s2 * (1 / na + 1 / nb), 2 * gamma ** 2 * s2
    df = (w + g) ** 2 / (w ** 2 / (na + nb - 2) + g ** 2 / 20)
    return 2 * stats.t.sf(abs(a.mean() - b.mean()) / np.sqrt(w + g), df)


def error_and_power(effect, n, gamma, reps=3000, seed=0):
    r = np.random.default_rng(seed)
    p = np.array([[gxl_test(x, y, 0.0), gxl_test(x, y, gamma)] for x, y in (
        (r.normal(r.normal(0, gamma), 1, n),
         r.normal(effect + r.normal(0, gamma), 1, n)) for _ in range(reps))])
    return (p < 0.05).mean(0).round(2)


for n in (10, 40):
    e, w = error_and_power(0, n, 0.4), error_and_power(1.2, n, 0.4)
    print(f"n={n:2d} per group | false positives: standard {e[0]}, adjusted {e[1]}"
          f" | power: standard {w[0]}, adjusted {w[1]}")
```

More animals in one laboratory make the ordinary test worse, because they shrink the part of the variance that was already counted. Jaljuli et al. (*PLoS Biol.* 2023, 21:e3002082) tested the correction by repeating 152 single-laboratory comparisons in three laboratories. Of the 99 that did not replicate, 60% had been significant originally; with the adjustment 12% were. Power on the 53 that did replicate fell from 87% to 66%.

Design can address the cause. Simulations from preclinical data found that splitting a fixed number of animals across two to four laboratories raised the probability that the confidence interval contained the true effect from 0.48 to between 0.73 and 0.87 (Voelkl et al., *PLoS Biol.* 2018, 16:e2003693). Within one laboratory, spreading animals across batches, seasons and experimenters is the available approximation.

Longer observation helps through a different route. Three companies tracked cages of three strains continuously for about three weeks under a shared protocol. Genotype explained 81.3% of the variance in 24-hour activity and technical factors 3.9%. The median number of cages needed to replicate the genotype effect at all three sites fell from 39 for single-day experiments to 8 for the longest, and day-time measurements, when people are in the room, were the least reproducible (2025, bioRxiv 10.1101/2025.10.29.685181). Several authors have interests in the monitoring system, and strain differences in activity are large effects.

Training animals to a criterion is a third route. Seven laboratories teaching mice a visual decision task found that learning speed varied significantly between laboratories, for reasons they could not identify, while trained performance did not, to the point that a classifier could not tell which laboratory a mouse came from (International Brain Laboratory, *eLife* 2021, 10:e63711). The mice that did not reach criterion, 66 of 206 on the basic task, are absent from the second statement. What reproduces is the behaviour of animals selected to behave the same.

## What a behavioural result should state

A quantitative behavioural claim depends on a chain of decisions, and each can be varied cheaply once the video exists. The report should give the operational definition or the frozen model that produced the categories; classifier error on held-out animals from every group; the scalar baseline; the effect at more than one timescale; the unit of replication; and the size of genotype-by-laboratory variance assumed. Archiving the raw video matters most of all. It is the only form of the data to which a better definition of the behaviour can later be applied.
