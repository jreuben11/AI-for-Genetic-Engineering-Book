# Chapter 547 - Bioacoustic Monitoring

- [Recording as a sampling design](#recording-as-a-sampling-design)
- [The classifier stack](#the-classifier-stack)
- [Embeddings and transfer to unseen taxa](#embeddings-and-transfer-to-unseen-taxa)
- [A score is not a probability](#a-score-is-not-a-probability)
- [False positives that follow the gradient](#false-positives-that-follow-the-gradient)
- [Spending the review budget](#spending-the-review-budget)
- [From calls to animals](#from-calls-to-animals)
- [What the detections support](#what-the-detections-support)

An autonomous recorder converts a population of vocalizing animals into a stream of pressure samples, and everything of ecological interest has to be recovered from that stream: which windows contain the target, how many calls were made, how far away they were, and how many animals made them. Classification of the window is now the strongest link in that chain. The weak links are the ones on either side of it — the calibration of a score across sites, and the conversion of calls to animals — and a survey that reports classifier output as abundance has skipped both.

## Recording as a sampling design

Passive acoustic monitoring (PAM) fixes three parameters before any model runs. Sample rate bounds the taxa: a 48 kHz recorder has a Nyquist limit of 24 kHz and is blind to most bat echolocation, which needs 192 kHz or more, while baleen whale work runs at a few kHz to make multi-year hydrophone deployments storable. Duty cycle trades temporal coverage against battery and storage, and interacts with calling behaviour: a one-in-ten-minute schedule estimates the mean call rate of a species that sings all morning and routinely misses one that calls in short bouts. Spacing determines whether two recorders hear the same animal, which decides whether they are replicates or duplicates.

The detection radius is not a constant of the instrument. It depends on source level, call frequency, vegetation, wind, temperature gradient and the background chorus, so a recorder in open grassland and one in closed forest survey different areas. Pérez-Granados broadcast three bird species at 10 to 150 m and found BirdNET's mean recall fell from 92.2% at 50 m or less to 34.9% beyond it (*Ardeola* 2023, 70:257, as reported by Gharibyan and Krishnamachari, arXiv:2611.26757). A between-habitat contrast in detections is therefore a contrast in density multiplied by a contrast in area, and nothing in the detections separates them.

## The classifier stack

The dominant representation is a log-mel spectrogram over a fixed window, and the dominant model is a convolutional network trained as a species classifier on citizen-science recordings.

BirdNET (Kahl et al., *Ecol. Inform.* 2021, 61:101236) established the pattern: a residual network over 3 s windows, trained on focal recordings of 984 North American and European species with heavy mixing and noise augmentation to survive the move to soundscapes. Later releases widened the species list and exposed the penultimate-layer embedding, which has become as important as the label output.

Perch 2.0 (van Merriënboer et al., arXiv:2508.04665) is the clearest current statement of the approach. It consumes 5 s of 32 kHz audio as a 500-frame, 128-bin log-mel spectrogram from 60 Hz to 16 kHz, passes it through a 12-million-parameter EfficientNet-B3 and emits a 1,536-dimensional embedding. Training used 1.54 million recordings from Xeno-Canto, iNaturalist, the Tierstimmenarchiv and FSD50K, covering 14,597 species, of which 1.37 million recordings are birds and 15,389 are mammals. Bats were removed, because their calls lie outside the spectrogram's range. Three objectives are combined: species cross-entropy, self-distillation from a prototype-learning head into the linear head, and prediction of which source recording a window came from.

Two results from that work generalize beyond the model. The authors tried masked autoencoding, HuBERT-style and contrastive self-supervision and could not consistently beat supervised training; their explanation is that fine-grained species labels, with small between-class differences and very many classes, force the network to encode acoustic detail that other tasks reuse. And random window selection matched energy-based peak selection once self-distillation was used, although a random window from a weakly labelled recording may not contain the labelled bird at all.

On the BirdSet soundscape benchmark Perch 2.0 averaged 0.908 AUROC but 0.431 class-mean average precision. Both figures are true and they describe different things. AUROC is insensitive to prevalence; average precision is not, and soundscape prevalence is low. A ranking that is excellent by AUROC still places many negatives above the threshold a survey would use, which is the origin of the review burden below.

## Embeddings and transfer to unseen taxa

A fixed embedding turns building a detector into logistic regression. Ghani et al. (*Sci. Rep.* 2023, 13:22876) showed that embeddings from bird classifiers transfer to bats, marine mammals and frogs better than embeddings from general audio models, and the pattern has held for later models under harder tests.

The marine case is the most demanding, because the training data contain only a few cetacean recordings, mostly made with telephones above the water. With 16 labelled examples per class and a linear probe, Perch 2.0 embeddings reached an AUROC of 0.977 for species on the DCLDE 2026 killer whale and humpback set and 0.945 for killer whale ecotype, against 0.914 and 0.821 for a dedicated multispecies whale model (Burns et al., arXiv:2512.03219). BirdNET V2.3 was the best model on one of the tasks. Applied off the shelf to the same data, the whale model's own classification head scored 0.612 while a probe on its embeddings reached 0.954 on one label set, a gap the authors attribute to possible overfitting to particular microphones. The representation transferred; the decision layer did not.

These are few-shot AUROCs over class-balanced or annotated sets. They support choosing an embedding, not deploying a threshold. Examples drawn from the same hydrophone on the same day also share background, so support and query sets have to be split by site and deployment (Ch. 14, Ch. 476).

```python
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.optimize import minimize


def fit_probe(E, y, l2=1e-2):
    """L2-regularized logistic regression on standardized embeddings."""
    mu, sd = E.mean(0), E.std(0) + 1e-6
    Z = jnp.asarray((E - mu) / sd)
    t = jnp.asarray(y, dtype=jnp.float32)
    # Reweight so that a handful of positives is not swamped by negatives.
    w = jnp.where(t == 1, 0.5 / t.mean(), 0.5 / (1 - t.mean()))

    def loss(theta):
        s = Z @ theta[:-1] + theta[-1]
        nll = w * (jax.nn.softplus(s) - t * s)
        return nll.mean() + l2 * jnp.sum(theta[:-1] ** 2)

    theta = minimize(loss, jnp.zeros(Z.shape[1] + 1), method="BFGS").x
    return lambda Q: np.asarray((Q - mu) / sd @ theta[:-1] + theta[-1])


def grouped_auc(E, y, site, k=16, trials=20, seed=0):
    """Few-shot AUROC with support and query drawn from disjoint sites."""
    rng = np.random.default_rng(seed)
    sites, out = np.unique(site), []
    for _ in range(trials):
        held = rng.permutation(sites)[: len(sites) // 2]
        sup, qry = ~np.isin(site, held), np.isin(site, held)
        pos = np.flatnonzero(sup & (y == 1))
        neg = np.flatnonzero(sup & (y == 0))
        if min(len(pos), len(neg)) < k or len(np.unique(y[qry])) < 2:
            continue
        idx = np.r_[rng.choice(pos, k, False), rng.choice(neg, k, False)]
        s = fit_probe(E[idx], y[idx])(E[qry])
        rank = s.argsort().argsort() + 1.0
        n1 = (y[qry] == 1).sum()
        n0 = (y[qry] == 0).sum()
        out.append((rank[y[qry] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(out)), float(np.std(out))
```

The operational form is what Dumoulin et al. call agile modelling (arXiv:2505.03071): embed the entire archive once, retrieve candidates by vector search from a single example clip, label them, fit a linear classifier and iterate. In their Hawaiian honeycreeper study, scanning recordings by hand found a common species at about 109 s per positive and vector search at about 2.5 s. Review across the case studies averaged 4.79 s per clip, and the final detectors for two Hawaiian species reached AUROCs between 0.826 and 0.982 depending on species and age class. The choice of what to label next depends on regime. Uncertainty sampling fails for very rare signals, because the uncertain region contains no positives; labelling the most confident candidates works there and saturates later. The authors recommend a mixture of the top ten candidates and a sample across score quantiles.

## A score is not a probability

BirdNET confidences lie between 0 and 1 and are not probabilities (Wood and Kahl, *J. Ornithol.* 2024). The mapping from score to probability of a correct identification is specific to the species, the recorder, the site and the season, because it depends on prevalence and on what else is calling.

Write *z* for the score, ⊕ for a window containing the target and ⊖ for one that does not. The detection rate above threshold *t* is

P(z > t) = P(z > t | ⊕) P(⊕) + P(z > t | ⊖) (1 − P(⊕))

Navine, Denton et al. (arXiv:2402.15360) draw the consequence. A detection rate equals the call density P(⊕) only for a perfect classifier. For a real one, the threshold that minimizes error depends on the unknown density. And a change in detection rate between two sites can come from any of the three terms on the right: more calls, a different call type or range, or a different confusing species.

Their alternative discards the threshold. Rank all windows, split them into bins whose population halves toward the top, validate a fixed number at random within each bin, and recombine: P(⊕) = Σ<sub>b</sub> P(⊕ | b) P(b). Beta posteriors per bin give an interval. Coverage was good above a density of 0.1 for any reasonable prior and at lower densities with a Beta(0.1, 0.1) prior; four bins sufficed for a good classifier, after which extra labels per bin helped more than extra bins.

```python
def log_bins(scores, n_bins=4):
    """Bin index per window; each bin above the first halves the remainder,
    so review effort concentrates where the classifier is confident."""
    q = 1.0 - 0.5 ** np.arange(1, n_bins)
    return np.searchsorted(np.quantile(scores, q), scores, side="right")


def call_density(scores, label_fn, n_bins=4, per_bin=50, prior=0.1,
                 draws=4000, seed=0):
    """Threshold-free estimate of the fraction of windows holding the target.

    label_fn(idx) returns human labels (0/1) for the requested windows."""
    rng = np.random.default_rng(seed)
    b = log_bins(scores, n_bins)
    total = np.zeros(draws)
    p_pos = np.zeros(n_bins)
    for j in range(n_bins):
        members = np.flatnonzero(b == j)
        idx = rng.choice(members, min(per_bin, len(members)), replace=False)
        k, n = label_fn(idx).sum(), len(idx)
        post = rng.beta(k + prior, n - k + prior, draws)
        p_pos[j] = post.mean()
        total += post * len(members) / len(scores)
    return total.mean(), np.quantile(total, [0.05, 0.95]), p_pos


rng = np.random.default_rng(1)
for site, density, shift in [("quiet", 0.05, 0.0), ("confuser", 0.05, 0.8)]:
    truth = rng.random(40_000) < density
    # Same species and call rate; the second site has a similar-sounding one.
    z = np.where(truth, rng.normal(2.0, 1, truth.size),
                 rng.normal(shift, 1, truth.size))
    est, ci, _ = call_density(z, lambda i: truth[i])
    print(f"{site:9s} truth {truth.mean():.3f} | z>1.5 rate "
          f"{(z > 1.5).mean():.3f} | density {est:.3f} "
          f"[{ci[0]:.3f}, {ci[1]:.3f}]")
```

The two simulated sites have the same call density. The thresholded rate differs by more than a factor of two between them, and the binned estimate does not.

The estimator is honest only at the level where the validation was done. Applying study-level bin precisions to a single site assumes P(⊕ | b) is constant across sites, which cannot hold at a site the species does not occupy, where it is zero in every bin. The Hawaiian data show the failure physically: for the ʻUaʻu, a nocturnal petrel breeding on windswept summits, wind itself pushed windows into the top bin, and 97.5% of all windows at one site landed there.

## False positives that follow the gradient

Occupancy models with a false-positive parameter, fitted to classifier detections plus a verified subset, are the standard repair (Ch. 101 for the likelihood and its identifiability). They usually assume one false-positive rate for all sites. Provete et al. (2026, bioRxiv 10.64898/2026.12.11.773427) tested what happens when the rate rises along the same environmental gradient whose effect is being estimated, as it does when a similar-sounding species shares the gradient.

With 300 sites, a true gradient effect of −0.8 on the logit scale and strong confusion, the constant-rate model returned a mean estimate near −0.37 when the average false-positive rate was 0.05 and +0.11 when it was 0.20: attenuation in the first case, a reversed sign in the second. Intervals were slightly narrower than under homogeneous error, so nothing in the output signalled a problem. Raising verification from 10% to 90% of sites moved the bias at the lower rate only from +0.43 to +0.38. Modelling the false-positive rate on the confusing covariate restored 90–97% coverage; modelling it on the occupancy covariate, which is always available, removed 34–62% of the bias and cost almost nothing when error was in fact homogeneous. Weak confusion did no harm. The lesson is about specification rather than effort: more labels cannot inform a parameter the model lacks.

False-positive models are also not automatically better than avoiding false positives. For howler monkeys at 58 sites in Belize, Katsis et al. (*Sci. Rep.* 2025, 15:14700) compared standard, binary false-positive, count-based and continuous-score models. Against a heavily verified occupancy of 0.55, a standard model fed by manually checking the classifier's highest-ranked clips gave 0.54 and 0.57 under two listening rules. A continuous-score model gave 0.72 without verification and 0.53 with it, and other variants failed to converge. The study covers one loud species and one strong classifier, which its authors state as the limit of its generality.

## Spending the review budget

Human listening is the scarce input, and the right use of it depends on the estimand. Precision at a threshold needs a random sample of detections. Call density needs samples across the score range. Occupancy at a site needs one confirmed detection, so checking the top-scoring clip per site-visit is efficient, provided the confirmed absence of a detection is modelled as non-detection rather than absence.

Choosing clips by their expected effect on the ecological posterior improves on all fixed rules at small budgets. ACORN (Haucke et al., arXiv:2609.25657) combines classifier scores as noisy evidence in the occupancy likelihood, following the continuous-score model of Rhinehart et al. (*Methods Ecol. Evol.* 2022), with selection by expected information gain about the target quantities. On 50 species in 1,302 ten-minute recordings, the median number of reviews needed to reach 0.90 agreement with the fully labelled occupancy estimate was 35, against 130 for reviewing the highest scores first and 305 for random review, all under the same score-aware model. The high-score heuristic overtook it on some metrics at larger budgets. One finding is a warning for anyone fitting scores and occupancy jointly: windows without a labelled detection scored higher at occupied sites than at apparently unoccupied ones, and a joint fit let that heterogeneity distort occupancy. Calibrating the scores outside the occupancy posterior removed the feedback.

Two practices keep the review auditable. The random component of any verified sample should be recorded with its inclusion probabilities, because clips selected by score cannot estimate a false-negative rate. And the recordings should be archived, since a re-embedding with a better model costs compute while a re-survey of a past season is impossible.

## From calls to animals

A call density is not a population density. Marques et al. (*Biol. Rev.* 2013, 88:287) give the general form for cue counting:

D = n (1 − f) / (K π w² p T r)

with *n* detected cues, *f* the proportion that are false positives, *K* sensors, *w* the truncation radius, *p* the mean probability of detecting a cue within *w*, *T* the recording time and *r* the cue rate per animal per unit time. Every term other than *n* must be estimated, and *p* and *r* carry most of the uncertainty.

Detection probability can come from playback or tagged animals at known distances, from an array that localizes sources, or from spatially explicit capture–recapture, where the pattern of which synchronized sensors heard a call carries information about its origin. Lone recorders give none of these. Johnston et al. (arXiv:2612.02854) propose a two-stage design for that case: measure how detection probability and mean classifier score fall with distance in a small calibration survey, convert the product into an effective radius, and divide the summed scores at every recorder by the corresponding area. In simulation this was more precise than thresholding, with a 3–7% negative bias when the score–distance relationship had substantial unmodelled variation. It assumes the same hardware, classifier and range of conditions in both stages.

Cue rate is the least transferable term. It varies with season, time of day, density, breeding status, sex and disturbance, and the direction can be perverse: unpaired males of many songbirds sing more than paired ones, so a declining population with a skewed sex ratio may produce more song per male. Marques et al. recommend estimating it concurrently with the survey. The propagation of these terms is mechanical and should always be shown.

```python
def cue_density(n_by_sensor, hours, w_km, p, p_se, f, f_se, r, r_se,
                draws=20_000, seed=0):
    """Animals per km^2 from cue counts, with uncertainty from sensor-to-sensor
    variation, detectability, false positives and cue rate (calls/animal/h)."""
    rng = np.random.default_rng(seed)
    n = np.asarray(n_by_sensor, float)
    K = len(n)
    boot = n[rng.integers(0, K, (draws, K))].mean(1)

    def beta(m, s):
        nu = m * (1 - m) / s ** 2 - 1
        return rng.beta(m * nu, (1 - m) * nu, draws)

    logsd = np.sqrt(np.log1p((r_se / r) ** 2))
    cue = rng.lognormal(np.log(r) - logsd ** 2 / 2, logsd, draws)
    area = np.pi * w_km ** 2
    D = boot * (1 - beta(f, f_se)) / (area * beta(p, p_se) * hours * cue)
    parts = {"sensors": boot, "p": beta(p, p_se), "cue rate": cue}
    cv = {k: float(v.std() / v.mean()) for k, v in parts.items()}
    return np.quantile(D, [0.5, 0.025, 0.975]), cv


counts = np.random.default_rng(3).negative_binomial(4, 4 / 604, 40)
(D, lo, hi), cv = cue_density(counts, hours=60, w_km=0.15, p=0.35, p_se=0.04,
                              f=0.08, f_se=0.02, r=22.0, r_se=6.6)
print(f"D = {D:.1f} per km^2 [{lo:.1f}, {hi:.1f}]",
      {k: round(v, 2) for k, v in cv.items()})
```

With 40 sensors and a cue rate known to 30%, the cue rate dominates the interval. Adding recorders narrows a component that was already small.

## What the detections support

The claims that can be made form a ladder, and each rung needs an extra measurement. Verified presence needs one confirmed clip. Occupancy needs replicate visits and a false-positive treatment. An index of vocal activity needs calibration that is stable across the comparison. A trend in abundance needs that index plus evidence that cue rate and detection radius did not trend with it. Absolute density needs all of the terms above. Acoustic indices that summarize spectral energy without identifying species sit off the ladder altogether, because they respond to insects, rain and traffic as readily as to richness.

The strengths of the method are the ones a human point count lacks: continuous coverage, nocturnal and remote sampling, a permanent record, and an observer that does not change between years unless someone updates the model. The last qualification matters. A classifier upgrade halfway through a monitoring series is a change of observer, and the whole archive has to be reprocessed with one version before the trend is read.
