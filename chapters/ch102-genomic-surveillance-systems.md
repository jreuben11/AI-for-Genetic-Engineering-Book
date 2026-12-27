# Chapter 102 - Genomic Surveillance Systems

- [Sampling designs and what each can estimate](#sampling-designs-and-what-each-can-estimate)
- [Mechanisms of bias](#mechanisms-of-bias)
- [Detection power](#detection-power)
- [The detection floor and what cannot be observed](#the-detection-floor-and-what-cannot-be-observed)
- [Library preparation and the quality of a surveillance genome](#library-preparation-and-the-quality-of-a-surveillance-genome)
- [Turnaround as a hard constraint](#turnaround-as-a-hard-constraint)
- [Metadata standards](#metadata-standards)
- [What a surveillance database is and is not](#what-a-surveillance-database-is-and-is-not)

A genomic surveillance system is an estimator. It takes a population of infections, passes them through a chain of conditional filters — who gets symptoms, who seeks care, who gets tested, which positive specimens reach a sequencing laboratory, which of those yield a usable genome, which genomes are submitted with usable metadata — and returns a set of sequences from which someone computes a lineage frequency, a growth rate, a date of introduction or a transmission link. The estimator's sampling design is the composition of those filters. Almost every published surveillance inference treats the resulting convenience sample as if it were a probability sample, and the design metadata needed to do otherwise is routinely absent from the database.

The filters are mostly necessary and sometimes deliberately chosen: targeting travellers, outbreaks or severe cases is correct practice for detection and wrong practice for frequency estimation, and the damage comes from merging both into one database with no field recording which was which. The quantities a surveillance system can recover, and the prevalence floor below which it recovers nothing, follow from the design and the number of genomes, and both can be computed before a specimen is collected.

Nomenclature and lineage assignment are Ch. 103; `pangolin` and `nextclade` appear below as pipeline components only. Phylodynamics is Ch. 104, transmission reconstruction Ch. 105, resistance prediction Ch. 107, wastewater and metagenomic biosurveillance Ch. 108, pandemic-scale placement Ch. 94. Read mapping is Ch. 23 and variant calling in general Ch. 38-41; amplicon-scheme primer dropout belongs here, because it determines what a surveillance genome contains. Public repositories are Ch. 13, pipeline engineering Ch. 18.

## Sampling designs and what each can estimate

Two designs dominate, and they answer disjoint questions.

**Representative or baseline sampling** draws specimens from the pool of diagnosed infections by a rule that does not depend on the sequence or on any correlate of the sequence: every n-th positive specimen, or a fixed random fraction stratified by jurisdiction and week. Its sampling probability is known by construction, so lineage proportions in the sample are unbiased estimates of lineage proportions among diagnosed infections. Note the denominator: not infections, but *diagnosed* infections. Representative sampling removes the selection introduced downstream of diagnosis and leaves ascertainment untouched.

**Targeted sampling** selects on a property correlated with what is being looked for: international travellers, contacts in a declared outbreak, specimens flagged by a lineage-specific PCR assay (S-gene target failure for Alpha and BA.1 being the canonical case), hospitalised or fatal cases, vaccine breakthroughs, reinfections, immunocompromised patients with persistent infection, or specimens with low cycle threshold. Enrichment is exactly what first detection wants: it raises the prevalence of the target in the sampling pool above its prevalence in the population, which reduces the number of genomes needed to see one. It also makes the sample's lineage proportions uninterpretable as population proportions, by a factor that depends on the enrichment.

Wohl, Lee, DiPrete and Lessler (medRxiv 10.1101/2021.12.30.21268453) formalise the enrichment as a single scalar. Their *coefficient of detection* collects the variant-specific parameters — asymptomatic fraction, testing rate by symptom status, test sensitivity, probability of meeting a quality threshold — into one number per variant, and only the ratio between variants enters any calculation, so most component parameters never need to be estimated. Writing the ratio as the odds multiplier, observed prevalence in the sampling pool relates to true population prevalence by

odds\* = odds × (C<sub>V1</sub> / C<sub>V2</sub>)

which inverts exactly, giving a correction factor from observed to true prevalence. Their point is sharp: a biased pool can be *better* for detection and is never fixable for prevalence by sequencing more. "Even sequencing every sample available will not overcome the biases in the sampling pool itself."

Mixing the designs in one database without a design field destroys both. The enrichment factor becomes unknown because the mixture weight is unknown; and the targeted fraction varies over time with outbreak activity and travel policy, introducing a time-varying multiplier on apparent lineage frequency that is indistinguishable from real growth. PHA4GE's `purpose of sequencing` field (below) exists for this, and is the field most often left as free text or omitted.

Inward, Parag and Faria (*Nat. Commun.* 2022, doi 10.1038/s41467-022-32812-0) measured the consequence for downstream estimation on SARS-CoV-2 from Hong Kong and Amazonas state, Brazil, comparing proportional, uniform and reciprocal-proportional subsampling against using all available sequences, with case-data estimates from EpiFilter as reference. Basic reproduction number, clock rate and time of most recent common ancestor were robust, all schemes giving overlapping credible intervals. Time-varying reproduction number and growth rate were not, and in both settings the *unsampled* dataset — opportunistic sampling, which is what a merged database is — gave the estimates furthest from the case-data reference. Their conclusion is that sampling design is "an influential yet neglected component of sequencing analysis pipelines", and that related parameters may require different designs to estimate well.

## Mechanisms of bias

The filters differ in whether they can be corrected, and in whether they bias detection, frequency or both.

**Ascertainment by healthcare access and testing behaviour.** Everything upstream of a positive test. Representative sampling of positives cannot touch it and no sequence-level method recovers it; its magnitude is epidemiological rather than genomic, and it correlates with age, income, occupation, insurance status and distance to a testing site.

**Clinical versus community sampling frames.** Kirsch et al. (preprint doi 10.64898/2026.11.11.26367863) compared whole genomes from community-based surveillance studies in the Seattle area with Washington State Department of Health clinical sequences over matched periods: 538 RSV, 1,506 influenza and 8,660 SARS-CoV-2 genomes (5,923 community, 2,737 clinical). Clade proportions were statistically indistinguishable between frames for RSV and influenza but differed for SARS-CoV-2, with Delta (21J) and BA.1 (21K) more frequent in community samples and BA.5 (22B) in clinical samples. Their prior hypothesis — that severe infection is a bottleneck and clinical samples would therefore be less diverse — failed: rarefaction of clusters at fewer than five SNPs showed clinical SARS-CoV-2 clusters *more* diverse, which they attribute to hospitalised patients being drawn from a broader cross-section than the campus and kiosk populations enrolled in community testing. Several spike substitutions associated with monoclonal antibody resistance, including R346K, Q493R and G496S, were more prevalent in community samples. Neither frame dominates: for seasonal pathogens in a partly immune population the two largely agree, and during pandemic-scale transmission in a susceptible population they do not.

**Geographic concentration of capacity.** Brito et al. (*Nat. Commun.* 2022, doi 10.1038/s41467-022-33713-y) quantified this globally for SARS-CoV-2: only 13 of 189 countries (6.8%) sequenced 5% or more of their confirmed cases, 86 countries sequenced under 0.5%, and high-income countries submitted roughly tenfold more sequences per case than low- and middle-income countries (3.53% versus 0.35% of cases sequenced). Sequencing share correlated with research and development spending per capita (r = 0.47) and GDP per capita (r = 0.37), correlations the authors state "cannot be interpreted as causal".

**Laboratory batching.** Specimens accumulate until a flow cell is full, so collection dates within a submitted batch cluster, and the clusters are not aligned across laboratories. The effect is temporal clumping in the collection-date distribution that no analysis reading collection dates as independent draws will model.

**Selection on viral load.** Sequencing success rises steeply with template concentration, so laboratories triage by cycle threshold. Choi et al. (*J. Clin. Microbiol.* 2022;60(4):e00025-22, doi 10.1128/jcm.00025-22) sequenced 121 specimens spanning Ct 11-45 on two amplicon panels: 107 of 121 reached greater than 95% genome coverage with one panel and 89 of 121 with the other, every specimen at Ct ≤ 35 cleared 95% on the better-performing panel, and digital PCR cutoffs for 95% coverage were about 10.5 and 147 copies/µL. A Ct threshold is therefore a selection on viral load, and viral load correlates with time since infection, symptom severity, age, vaccination status and specimen type. Kirsch et al. found Ct values significantly lower in clinical than community specimens for multiple clades of all three viruses, with no clade lower in community samples. Selecting high-titre specimens selects for earlier-sampled, more symptomatic infections — a selection on epidemiology wearing the costume of a quality filter.

**Outbreak-driven oversampling.** A declared cluster triggers dense sampling of that cluster. The resulting sequences are genuinely closely related, so the database shows a tight clade; a database with many such episodes shows many tight clades, and clustering statistics computed over it measure investigation intensity. This is the mechanism behind Liu, Song, Colijn and MacPherson's phylogeographic result below.

**Reporting lag, and whether it biases what people think it biases.** Lag is non-random: Brito et al. report median collection-to-submission turnaround falling from 20 to 10 days in Northern Europe between the first and second pandemic years while rising from 71 to 109 days in low-income countries, so a snapshot of a global database at any instant is enriched for fast-reporting jurisdictions. Whether lag biases a growth-rate estimate is more subtle. Valaška and Boďová (arXiv:2608.30085) show that when both competing variants grow exponentially with constant rates and delayed counts are aggregated before frequencies are formed, a type-specific observation delay shifts the intercept of the log-odds trajectory and leaves its slope exactly equal to the difference of growth rates. Under SIR dynamics, where per-capita growth rates vary as susceptibles deplete, the delay compares the two variants at different dynamical phases and the fitted logit slope moves substantially: relative slope errors from −47.3% to +60.7% across their scenarios, and in one case +31.1% with the delayed trajectory still fitting a straight line at R² = 0.9999. A good logistic fit is not evidence that the slope is unbiased, so reading such a slope as a difference in fitness carries the exponential-growth assumption with it.

**What biased sampling does to phylogeography.** Liu, Song, Colijn and MacPherson (*PLOS Glob. Public Health* 2022, doi 10.1371/journal.pgph.0000577) simulated two-location phylogenies with known histories, downsampled them with a controlled geographic bias, and reconstructed ancestral locations. At a low-to-moderate migration rate, halving the share of tips from one location relative to its true share dropped mean ancestral-state accuracy from above 90% to approximately 80%, more than doubling the misplaced internal nodes. Under bias, migration *out of* an undersampled jurisdiction is systematically underestimated while migration *into* it from the well-sampled jurisdiction is captured accurately, and the oversampled jurisdiction appears to host long sustained transmission chains while the undersampled one appears to host short ones. Oversampling travellers — tips whose location differs from their parent's — reduced accuracy further, and in their Ebola reanalysis of 262 West African taxa, downsampling recent migrants flipped the inferred source of one introduction into Guinea from Liberia to Sierra Leone. Their Discussion notes that these results come from an idealised setting with no tree-reconstruction uncertainty, so real accuracy is lower, and that pathogens "are likely to be overly estimated to be in jurisdictions that contribute more data".

## Detection power

The detection question has an exact answer under random sampling, and is the one quantity in surveillance design fixable in advance.

Let a variant have prevalence *p* among the infections eligible for sampling. Drawing *n* genomes independently, the probability that at least one is the variant is 1 − (1 − p)<sup>n</sup>, so the number of genomes needed for confidence *c* is

n = ⌈ log(1 − c) / log(1 − p) ⌉

This is the form Wohl et al. take as their Equation 1, and the first thing it says is that *p* and *c* alone determine *n*. The size of the population does not appear. Detecting a variant at 1% with 95% confidence takes 299 genomes whether the jurisdiction has ten thousand or ten million infections — which is why a small jurisdiction sequencing a high *fraction* of its cases still detects late: a high fraction of a small case count is a small *n*. Brito et al.'s simulations against Danish data put the same requirement at about 300 genomes per week for a lineage at 1% weekly prevalence at 95% probability, and about 75 at 5% where the plain binomial asks 59, the gap coming from their simulation's additional sampling structure. Their estimate that low-income countries sequencing about 10 genomes per week could miss lineages circulating at up to 21.7% prevalence is the same arithmetic run backwards.

The population size enters only as a correction, and only in the direction of making detection easier. With *N* eligible infections of which *K* = round(pN) are the variant, sampling without replacement gives a hypergeometric probability of at least one hit, 1 − C(N−K, n)/C(N, n), which converges to the binomial form as n/N → 0 and matters when a jurisdiction sequences a double-digit percentage of its cases; Wohl et al. note explicitly that they apply no finite-population correction. The correction has a second and more important consequence: when pN < 1 there is no variant infection in the population to sample, so no sequencing effort detects it. The binomial form hides this by treating *p* as a continuous property of an infinite pool.

Two real-system adjustments follow. Imperfect sequencing success multiplies through: if each selected specimen yields a submittable genome with probability ω independent of lineage, the per-specimen probability of a usable variant observation is pω, and the number of *specimens to select* is the number of genomes needed divided by ω. Lineage-dependent success is exactly the coefficient-of-detection ratio, so it enters through the prevalence correction rather than through ω. Turnaround delay the published framework does not cover: Wohl et al. state that their model "does not explicitly account for turnaround time" and that conclusions apply to the day of collection. The extension below converts the policy target — know about the variant before its true prevalence exceeds some threshold — into a collection-date target set earlier by the turnaround time.

```python
"""Detection power for a genomic surveillance system.

Cross-sectional and periodic sample sizes follow Wohl, Lee, DiPrete and
Lessler, medRxiv 10.1101/2021.12.30.21268453 (R package `phylosamp`).
The finite-population form, the turnaround-delay extension and the design
effect are added here; the source framework assumes an infinite population,
no turnaround time, and homogeneous representative sampling.
"""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.special import gammaln
from scipy.stats import norm


# --- cross-sectional detection -------------------------------------------

def detect_prob(p: float, n: int) -> float:
    """P(>=1 variant genome) for n independent draws at prevalence p."""
    return -np.expm1(n * np.log1p(-p))


def samplesize_detect(p: float, conf: float = 0.95) -> int:
    """Genomes needed to detect a variant at prevalence p with confidence."""
    if not 0 < p < 1:
        raise ValueError("prevalence must be in (0, 1)")
    return ceil(np.log1p(-conf) / np.log1p(-p))


def samplesize_prevalence(p: float, precision: float, conf: float = 0.95) -> int:
    """Genomes needed to estimate prevalence p to relative `precision`.
    Normal approximation to the binomial proportion; the estimate it sizes is
    of prevalence in the *pool*, which equals population prevalence only when
    the coefficient-of-detection ratio is 1."""
    z = norm.ppf(0.5 + conf / 2.0)
    d = precision * p
    return ceil(z * z * p * (1.0 - p) / (d * d))


def _log_choose(n: float, k: float) -> float:
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def detect_prob_finite(p: float, n: int, pop: int) -> float:
    """Hypergeometric form: sampling n of `pop` infections without
    replacement, K = round(p * pop) of which carry the variant."""
    k = round(p * pop)
    if k == 0 or n > pop:
        return 0.0 if k == 0 else float("nan")
    if n > pop - k:          # more draws than non-variant infections exist
        return 1.0
    log_miss = _log_choose(pop - k, n) - _log_choose(pop, n)
    return -np.expm1(log_miss)


def samplesize_detect_finite(p: float, pop: int, conf: float = 0.95) -> int:
    """Smallest n <= pop reaching `conf`, or pop if unreachable."""
    lo, hi = 1, pop
    if detect_prob_finite(p, pop, pop) < conf:
        return pop
    while lo < hi:
        mid = (lo + hi) // 2
        if detect_prob_finite(p, mid, pop) >= conf:
            hi = mid
        else:
            lo = mid + 1
    return lo


# --- sampling-pool bias ---------------------------------------------------

def observed_prevalence(p_true: float, cdr: float) -> float:
    """Prevalence in the pool of high-quality detected infections, given the
    coefficient-of-detection ratio C_V1 / C_V2. cdr > 1 means the variant is
    enriched by the detection process, so it is found with fewer genomes."""
    odds = p_true / (1.0 - p_true) * cdr
    return odds / (1.0 + odds)


def true_prevalence(p_obs: float, cdr: float) -> float:
    """Invert `observed_prevalence`: no amount of sequencing does this for
    you, because the bias is in the pool and not in the sample size."""
    odds = p_obs / (1.0 - p_obs) / cdr
    return odds / (1.0 + odds)


# --- periodic surveillance of a growing variant ---------------------------

def logistic_prevalence(t: np.ndarray, p0: float, r: float) -> np.ndarray:
    """Logistic trajectory from initial prevalence p0 at growth rate r/day."""
    odds0 = p0 / (1.0 - p0)
    odds = odds0 * np.exp(r * t)
    return odds / (1.0 + odds)


def detect_prob_periodic(n_per_day: float, days: int, p0: float, r: float,
                         cdr: float = 1.0, omega: float = 1.0) -> float:
    """P(detection on or before `days`) when n_per_day *specimens* are
    selected each day and each yields a usable genome with probability omega.
    Survival form: 1 - prod_t (1 - p*_t)^n, with p*_t the pool prevalence."""
    t = np.arange(1, days + 1)
    p_pool = observed_prevalence(logistic_prevalence(t, p0, r), cdr)
    log_miss = n_per_day * np.sum(np.log1p(-omega * p_pool))
    return -np.expm1(log_miss)


def samplesize_periodic(days: int, p0: float, r: float, conf: float = 0.95,
                        cdr: float = 1.0, omega: float = 1.0,
                        cap: int = 10 ** 6) -> int:
    """Specimens per day needed for detection by `days` with confidence."""
    lo, hi = 1, cap
    if detect_prob_periodic(cap, days, p0, r, cdr, omega) < conf:
        raise ValueError("target unreachable below the cap")
    while lo < hi:
        mid = (lo + hi) // 2
        if detect_prob_periodic(mid, days, p0, r, cdr, omega) >= conf:
            hi = mid
        else:
            lo = mid + 1
    return lo


# --- turnaround delay -----------------------------------------------------

@dataclass
class TurnaroundPlan:
    specimens_per_day: int
    collection_deadline_day: int
    prevalence_at_collection: float
    prevalence_at_report: float


def plan_with_turnaround(p_target: float, p0: float, r: float, tat_days: float,
                         conf: float = 0.95, cdr: float = 1.0,
                         omega: float = 1.0) -> TurnaroundPlan:
    """Size a programme so the variant is *reported* before its true
    prevalence passes p_target. Detection is dated by collection, so the
    collection deadline sits `tat_days` earlier than the prevalence deadline;
    everything collected after it reports too late to count."""
    odds0 = p0 / (1.0 - p0)
    odds_t = p_target / (1.0 - p_target)
    day_target = np.log(odds_t / odds0) / r          # p crosses p_target here
    deadline = int(np.floor(day_target - tat_days))
    if deadline < 1:
        raise ValueError("turnaround exceeds the whole growth window")
    n = samplesize_periodic(deadline, p0, r, conf, cdr, omega)
    return TurnaroundPlan(
        specimens_per_day=n,
        collection_deadline_day=deadline,
        prevalence_at_collection=float(logistic_prevalence(
            np.array([deadline]), p0, r)[0]),
        prevalence_at_report=p_target,
    )


# --- effective sample size ------------------------------------------------

def effective_n(n: int, mean_batch: float, icc: float) -> float:
    """Kish's design effect for clustered selection: outbreak investigations
    and laboratory batches make genomes correlated, so n genomes carry the
    information of fewer. Wohl et al. apply Kish's equation to weighted
    multi-week estimates; the same correction applies to clustering."""
    deff = 1.0 + (mean_batch - 1.0) * icc
    return n / deff


if __name__ == "__main__":
    # Reproduces the worked example in Wohl et al.: a variant at 2% true
    # prevalence, enriched by higher test sensitivity (0.975 vs 0.95) and a
    # higher chance of meeting the Ct quality threshold (0.8 vs 0.6).
    cdr = (0.975 * 0.8) / (0.95 * 0.6)
    p_pool = observed_prevalence(0.02, cdr)
    n_seq = samplesize_detect(p_pool, 0.95)
    print(f"pool prevalence {p_pool:.4f}; {n_seq} genomes; "
          f"{ceil(n_seq / 0.8)} specimens at 80% success")

    # Prevalence estimation at 10% with 25% relative precision.
    print(samplesize_prevalence(0.10, 0.25))

    # Unenriched, and with a finite population of diagnosed infections.
    print(samplesize_detect(0.01), samplesize_detect_finite(0.01, 2000))

    # A variant introduced once into 10,000 infections, growing at 0.1/day,
    # to be reported before it passes 1% of the population.
    plan = plan_with_turnaround(p_target=0.01, p0=1e-4, r=0.1, tat_days=14,
                                conf=0.95, omega=0.8)
    print(plan)
```

Running the cross-sectional example returns a pool prevalence of 0.0272, 109 genomes and 137 specimens, and the prevalence calculation at 10% with 25% relative precision returns 554 sequences, both matching Wohl et al.'s published figures exactly. The periodic form agrees only approximately, and the discrepancy is instructive: `samplesize_periodic` evaluates the survival product day by day, where Wohl et al. approximate the product with a continuous function of the growth curve's cumulative density, so the exact discrete form asks 27 genomes a day against their 28 for their worked example of a variant growing at 0.1 per day from a single introduction into 10,000 infections, to be detected before it passes 1% of the population on day 47.

The turnaround extension is where the operational cost shows. Their example sizes the programme on collection date; requiring the *report* to arrive before 1% subtracts the turnaround from the collection deadline, and because prevalence is growing exponentially in that window, every day of turnaround has to be bought back with a sharply larger daily sample. At 80% sequencing success, `plan_with_turnaround` asks 37 specimens per day with no delay, 74 at a 7-day turnaround, 152 at 14 days and 319 at 21 days — an eightfold budget increase for three weeks of courier, batching and queueing, because the variant to be caught before day 46 must instead be caught at 0.12% prevalence on day 25.

The surface over (sample size, day) is what a surveillance programme chooses on, and it is cheap to compute densely with JAX.

```python
import jax
import jax.numpy as jnp


def detection_surface(n_grid, day_grid, p0=1e-4, r=0.1, cdr=1.0, omega=1.0):
    """P(detect by day d) over a grid of per-day sample sizes.
    Rows are sample sizes, columns are days."""
    t = jnp.arange(1, day_grid.max() + 1)
    odds = (p0 / (1.0 - p0)) * jnp.exp(r * t)
    p_pool_odds = odds * cdr
    p_pool = p_pool_odds / (1.0 + p_pool_odds)
    # cumulative log-probability of missing, per genome, up to each day
    cum_log_miss = jnp.cumsum(jnp.log1p(-omega * p_pool))
    sel = cum_log_miss[day_grid - 1]                      # (days,)
    return -jnp.expm1(jnp.outer(n_grid, sel))             # (n, days)


surface = jax.jit(detection_surface, static_argnums=())(
    jnp.arange(1, 401), jnp.arange(1, 91)
)
# Smallest per-day sample size reaching 95% by each day.
reaches = jnp.argmax(surface >= 0.95, axis=0) + 1
print(reaches[::10])
```

What the model does not cover is the gap between a sequence count and an effective sample size. Every assumption behind the binomial — independent draws, uniform selection probability, prevalence constant over the collection window, homogeneity within the stratum — is violated by outbreak investigation, laboratory batching and jurisdictional concentration, and all the violations act in the same direction. Wohl et al. state the assumption plainly: "sampling is homogeneous and representative across the relevant time period, geography of interest, and any other factors not explicitly included as model parameters." A programme that sequences 500 genomes a week, half of them from two outbreak investigations, has the detection power of considerably fewer than 500 draws, and the design effect is the right way to express the gap.

## The detection floor and what cannot be observed

Detection power bounds what a surveillance system can know in principle, and the bound is set by prevalence at the time of sampling rather than by sequence quality or model sophistication.

A variant's growth advantage is estimable from frequency trajectories only once there are several time points at which its frequency is measurably above zero, which requires prevalence above the detection floor set by the weekly genome count. Below that floor the system returns zero observations, which is consistent with absence, with one introduction, and with slow growth from several introductions. Emergence — the interval between a lineage's most recent common ancestor and its first sequenced case — is therefore unobservable by design, and is reconstructed after the fact by molecular clock methods (Ch. 104). Gu et al. (arXiv:2502.00934) put numbers on the components of that lag in a calibrated metapopulation model of global BA.1 and BA.2 spread: 40.7 and 30.1 days respectively from emergence to first arrival in a new region, then 11.0 and 9.0 days from arrival to diagnosis, then 16.7 and 11.7 days from diagnosis to sequencing. Reducing diagnostic capacity alone barely changed identification lags while sequencing effort dominated them, which identifies the binding filter. Under baseline surveillance early detection came overwhelmingly from community outbreaks rather than travellers — only five regions diagnosed BA.1 first in a traveller — so their traveller-targeted strategies improve on that baseline rather than describing it.

Brito et al.'s detection simulations show the same bound as a joint function of effort and delay: at 0.05% of cases sequenced with a 7-day turnaround, the probability of detecting a lineage before it reached 100 cases was 4%, falling to 2.0% at 35 days; at 0.5% with a 21-day turnaround it was 34%; at 5% with a 7-day turnaround, detection before 100 cases was certain. Their recommended benchmark — 0.5% of confirmed cases with turnaround under 21 days — was met for only 25% of genomes from high-income countries and 5% from lower-middle-income countries.

## Library preparation and the quality of a surveillance genome

Three library strategies are in routine public-health use, and the choice determines both the Ct range that yields a genome and the failure mode when the pathogen evolves.

**Amplicon tiling** amplifies the genome as overlapping PCR products in two or more pools, following the multiplex scheme design of Quick et al. (*Nat. Protoc.* 2017, doi 10.1038/nprot.2017.066), of which the ARTIC SARS-CoV-2 schemes are the best-known instance; the Midnight scheme uses 1,200 bp amplicons with rapid barcoding for nanopore throughput (Freed et al., 2020, *Biol. Methods Protoc.* 5:bpaa014). It is cheapest per genome and reaches the highest Ct, and it fails when the pathogen mutates a primer site.

**Metagenomic sequencing** needs no pathogen-specific design and detects anything present, at the cost of host-read dominance; it is the agnostic-detection route of Ch. 108. **Capture enrichment** with tiled biotinylated probes tolerates primer-site divergence far better, because hybridisation survives mismatches that block polymerase extension, at higher per-sample cost.

Amplicon dropout corrupts surveillance silently, because the pipeline produces a consensus genome and the lost region appears as ambiguity rather than as an error. Two documented episodes show both directions of damage.

Sanderson and Barrett (*Wellcome Open Res.* 2021;6:305, doi 10.12688/wellcomeopenres.17295.1) traced apparent amino-acid variation at spike position 142 in Delta genomes to a technical artefact. A Delta-lineage deletion at nucleotides 22029-22034 shortens the binding site of the right-hand primer of ARTIC amplicon 72 by five nucleotides, dropping its melting temperature from 66°C to 60°C; amplicon 72 coverage fell more than fiftyfold relative to its neighbours, and about one third of Delta sequences had coverage too low to call a consensus base at the affected site. About 65% of UK Delta sequences carried the real A at position 21987 and nearly all the remainder carried N rather than the reference G — yet about 16% of global Delta sequences in GISAID carried the reference base, which the authors attribute mainly to untrimmed primer sequence. A primer-derived base passed through to consensus is worse than a missing one, because it reads as a reversion.

Ulhuq et al. (*Microb. Genom.* 2023, doi 10.1099/mgen.0.000991) measured the same mechanism across an Omicron primer-scheme transition. Under ARTIC V4, amplicons 76 and 90 dropped out entirely for BA.1; positions with under 50× coverage in 15% or more of samples numbered 2,668 under V4 against 1,085 under V4.1, and masked variant-defining bases fell from 138 to 12. The operational consequence is the one that matters: 16 of 106 BA.1 specimens (15.1%) could only be reported as a *probable* rather than confirmed variant call under V4. V4.1 then met BA.2, where amplicon 15 dropped out completely because C4321T — present in 163 of 168 specimens (97%) — sits 9 bp into the forward primer, and 80 of 168 BA.2 specimens received probable rather than confirmed calls. Their conclusion names a standing requirement: "ongoing surveillance of primer matches as circulating variants evolve and change."

Detecting this at database scale means scanning consensus FASTA for runs of ambiguity that align with amplicon boundaries, across millions of genomes. The inner loop is a byte scan with no allocation per record.

```rust
//! Per-amplicon masking rates over a stream of consensus genomes.
//! Flags amplicons whose interiors are ambiguous in an unusual fraction of
//! submissions, which is the signature of primer-site divergence rather than
//! of low template: dropout is amplicon-shaped, low titre is genome-wide.

use std::io::{self, BufRead, Write};

#[derive(Clone, Copy)]
pub struct Amplicon {
    pub index: u32,
    /// Half-open interior interval in reference coordinates, primers excluded.
    pub start: usize,
    pub end: usize,
}

pub struct Tally {
    amplicons: Vec<Amplicon>,
    /// Genomes in which this amplicon's interior was >= `frac` ambiguous.
    dropped: Vec<u64>,
    genomes: u64,
    /// Genomes whose whole sequence was >= `frac` ambiguous: low template,
    /// counted separately so it is not read as a primer problem.
    low_template: u64,
    frac: f64,
}

impl Tally {
    pub fn new(amplicons: Vec<Amplicon>, frac: f64) -> Self {
        let n = amplicons.len();
        Tally { amplicons, dropped: vec![0; n], genomes: 0, low_template: 0, frac }
    }

    /// One consensus genome, aligned to the reference (surveillance consensus
    /// sequences are reference-length by construction).
    pub fn push(&mut self, seq: &[u8]) {
        self.genomes += 1;
        let total_n = seq.iter().filter(|&&b| is_ambiguous(b)).count();
        if total_n as f64 >= self.frac * seq.len() as f64 {
            self.low_template += 1;
            return;
        }
        for (i, amp) in self.amplicons.iter().enumerate() {
            let end = amp.end.min(seq.len());
            if amp.start >= end {
                continue;
            }
            let span = end - amp.start;
            let ns = seq[amp.start..end].iter().filter(|&&b| is_ambiguous(b)).count();
            if ns as f64 >= self.frac * span as f64 {
                self.dropped[i] += 1;
            }
        }
    }

    pub fn report(&self, out: &mut impl Write) -> io::Result<()> {
        writeln!(out, "# genomes\t{}\tlow_template\t{}", self.genomes, self.low_template)?;
        let usable = (self.genomes - self.low_template).max(1) as f64;
        for (i, amp) in self.amplicons.iter().enumerate() {
            writeln!(out, "{}\t{}\t{}\t{:.4}",
                     amp.index, amp.start, amp.end, self.dropped[i] as f64 / usable)?;
        }
        Ok(())
    }
}

#[inline]
fn is_ambiguous(b: u8) -> bool {
    !matches!(b.to_ascii_uppercase(), b'A' | b'C' | b'G' | b'T')
}

fn main() -> io::Result<()> {
    // ARTIC-style interiors; load the real scheme from its BED file in use.
    let amplicons: Vec<Amplicon> = (0..98u32)
        .map(|i| {
            let start = 30 + i as usize * 294;
            Amplicon { index: i + 1, start, end: start + 350 }
        })
        .collect();
    let mut tally = Tally::new(amplicons, 0.5);

    let mut seq: Vec<u8> = Vec::with_capacity(32_000);
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.starts_with('>') {
            if !seq.is_empty() {
                tally.push(&seq);
                seq.clear();
            }
        } else {
            seq.extend_from_slice(line.trim_end().as_bytes());
        }
    }
    if !seq.is_empty() {
        tally.push(&seq);
    }
    tally.report(&mut io::stdout().lock())
}
```

Submission thresholds encode the same tradeoff. A consensus genome is typically required to exceed a coverage breadth (commonly 90% or 95% of the reference at some minimum depth) and to fall below an ambiguity ceiling, and raising the completeness bar raises mean genome quality while biasing the surviving set further toward high-titre specimens.

Consensus calling also discards information other chapters need. A consensus assigns one base per position, so within-host minor variants — the raw material for transmission bottleneck estimation in Ch. 105 and for detecting mixed infections and contamination — exist only in the BAM or VCF, which most surveillance programmes do not submit. GISAID holds consensus genomes and not reads; the INSDC holds raw reads when submitters deposit them, which many do not.

Routine analysis is pipeline work (Ch. 18). The parameters that matter for surveillance quality are the ones naming the primer scheme, because the mask applied to primer positions and the dropout detection both depend on it.

```bash
# Amplicon surveillance run. The scheme version is not cosmetic: it sets the
# primer coordinates that are trimmed and the regions reported as low-coverage.
nextflow run nf-core/viralrecon -r 2.6.0 -profile singularity \
  --input samplesheet.csv \
  --platform illumina \
  --protocol amplicon \
  --primer_set artic \
  --primer_set_version 4.1 \
  --genome 'MN908947.3' \
  --variant_caller ivar \
  --consensus_caller bcftools \
  --outdir results/

# Clade and lineage assignment on the resulting consensus set (Ch. 103).
nextclade run \
  --input-dataset data/sars-cov-2 \
  --output-tsv nextclade.tsv \
  --output-fasta aligned.fasta \
  results/variants/ivar/consensus/bcftools/*.consensus.fa

pangolin results/consensus.fasta --outfile pangolin.csv --threads 8
```

`nf-core/bacass` fills the bacterial equivalent, with assembly and typing in place of reference-based consensus; bacterial surveillance substitutes core-genome MLST for lineage assignment (Ch. 103) and has identical sampling-design problems.

## Turnaround as a hard constraint

Turnaround decomposes into specimen collection, transport to the diagnostic laboratory, diagnostic result, selection for sequencing, transport to the sequencing laboratory, library preparation, the sequencer run, bioinformatics, interpretation, and reporting to whoever acts. The dominant terms are not the ones a sequencing budget addresses.

Colton et al. (*J. Hosp. Infect.* 2022;131:34-42, doi 10.1016/j.jhin.2022.09.022), analysing the COG-UK HOCI study across UK NHS hospitals, measured a median 5.1 days from specimen collection to report receipt by infection control over 429 reported samples, with a range to 29.0 days; only 2.1% were returned within 48 hours and 47.6% within 120 hours. Phase medians were 0.7 days diagnostic, 4.0 days sequencing and 0.4 days reporting, and within the sequencing phase the largest and most variable single step was transit — 20.8 hours median from PCR result to arrival at the sequencing laboratory, with an upper range of 88.7 hours — ahead of pre-sequencing at 22.3 hours and time on the sequencer at 17.1 hours. Analysis had a median of 4.6 hours and an upper range of 135.8 hours, which is a queueing figure rather than a compute figure. Courier schedules and batching dominate; faster chemistry does not fix either.

The policy consequence is categorical rather than gradual. Infection-control decisions, outbreak closure, contact tracing and variant-specific therapeutic guidance each have a window after which the decision has already been made on other evidence, and a result arriving after that window is a research output. Turnaround therefore belongs in the sample-size calculation rather than in a separate operational review: a programme sized to detect a variant at 1% prevalence on collection date, reporting 21 days later into a doubling time of a week, is reporting on a variant that has passed 5%.

## Metadata standards

A sequence without a collection date and a location is not surveillance data, because every phylodynamic and phylogeographic method requires both at usable granularity (Ch. 104, Ch. 105), and both are routinely absent, coarsened to month or country, or recorded as the submission date.

**PHA4GE's SARS-CoV-2 contextual data specification** (Griffiths et al., *GigaScience* 2022;11:giac003, doi 10.1093/gigascience/giac003) is the public-health-specific answer. It defines 14 required fields — `specimen collector sample ID`, `sample collected by`, `sequence submitted by`, `sample collection date`, `geo_loc name (country)`, `geo_loc name (state/province/region)`, `organism`, `isolate`, `host (scientific name)`, `host disease`, `purpose of sequencing`, `sequencing instrument`, `consensus sequence software name` and `consensus sequence software version` — above a larger set of strongly recommended and optional fields covering collection and processing methods and host epidemiology. Its pick-list values are drawn from 24 OBO Foundry ontologies including GenEpiO, OBI, GAZ, ENVO and NCBITaxon, and from version 3.0.0 terms are rendered as `Label [ontology ID]` so the free-text ambiguity the specification exists to remove cannot creep back in. The required set is chosen so that provenance, reproducibility (instrument, consensus software and version) and *design* (`purpose of sequencing`) survive into the repository.

```yaml
# One record against the PHA4GE specification; required fields only, with
# the two that make the record usable for inference set at full granularity.
specimen_collector_sample_id: "WA-PHL-2026-0118-0447"
sample_collected_by: "Washington State Public Health Laboratories"
sequence_submitted_by: "Washington State Public Health Laboratories"
sample_collection_date: "2026-01-18"        # ISO 8601, collection not receipt
geo_loc_name_country: "USA [GAZ:00002459]"
geo_loc_name_state_province_region: "Washington"
organism: "Severe acute respiratory syndrome coronavirus 2 [NCBITaxon:2697049]"
isolate: "hCoV-19/USA/WA-PHL-2026-0118-0447/2026"
host_scientific_name: "Homo sapiens [NCBITaxon:9606]"
host_disease: "COVID-19 [MONDO:0100096]"
purpose_of_sequencing: "Baseline surveillance (random sampling) [GENEPIO:0100005]"
sequencing_instrument: "Illumina NextSeq 2000 [GENEPIO:0100107]"
consensus_sequence_software_name: "iVar"
consensus_sequence_software_version: "1.4.2"
# Strongly recommended, and the ones a reanalysis will want:
amplicon_pcr_primer_scheme: "ARTIC v5.3.2"
diagnostic_pcr_ct_value_1: 21.4
```

**MIxS**, the Genomic Standards Consortium framework (Yilmaz et al., *Nat. Biotechnol.* 2011;29:415, doi 10.1038/nbt.1823), is the general-purpose layer beneath. It unifies the earlier MIGS (genome) and MIMS (metagenome) checklists, adds MIMARKS in survey and specimen variants for marker-gene data, and pairs any checklist with one or more of fourteen environmental packages — air, human-gut, wastewater/sludge, water, soil, sediment and the rest — that standardise habitat measurements. Mandatory items include `Collection date[ISO8601]` and `Geographic location (latitude and longitude)`. The granularity mismatch with clinical surveillance is structural: MIxS wants coordinates, and a public health laboratory cannot release a patient's coordinates, so clinical records degrade to administrative units while environmental records (Ch. 101, Ch. 108) carry points.

**Repository terms.** INSDC — GenBank, ENA and DDBJ — stores contextual data as BioSample attributes with consistent names and standardised values, and places sequences in the public domain, so anyone can download, redistribute and republish them. GISAID requires registration and acceptance of a Database Access Agreement that obliges users to make best efforts to collaborate with and acknowledge every data contributor, and does not permit redistribution of the sequences themselves. The reproducibility consequence is concrete: a GISAID-based analysis is published as an `EPI_SET` identifier with a DOI, which names the accession set and credits contributors but requires the reader to hold GISAID credentials to retrieve it, where an INSDC-based analysis publishes accessions anyone can fetch. Griffiths et al. note that many SARS-CoV-2 sequences exist only in GISAID, and that its structure, built originally for influenza, differs from the INSDC's — while the ENA checklist is very close to GISAID's requirements.

**Pathoplexus**, announced by a non-profit association with members from ten countries across five continents (PHA4GE, 27 August 2024), is designed around that split. Submitters choose per-record: *open* data flows immediately to the INSDC, while *restricted* data can be withheld from INSDC release until a date the submitter chooses, during which others may use it in bulk and contextual analyses but not as focal data in a publication. All users can download everything it hosts; it ingests INSDC records and deposits its own back with provenance links in both directions, and runs on Loculus, an open-source package any group can use to launch an equivalent database. It launched with Ebolavirus sudan, Ebolavirus zaire, West Nile virus and Crimean-Congo haemorrhagic fever virus, and now hosts a wider set including dengue, measles, mpox, MERS-CoV, Marburg, Oropouche, RSV and Zika. It decouples the two things GISAID bundled: a contributor-credit mechanism that persuaded reluctant depositors to share, and a licence that constrains what analysts can do with what was shared.

A BioSample submission is where the granularity decision becomes irreversible, since the repository stores what it is given.

```json
{
  "bioproject": "PRJNA716984",
  "sample_name": "WA-PHL-2026-0118-0447",
  "package": "SARS-CoV-2.cl.1.0",
  "attributes": {
    "organism": "Severe acute respiratory syndrome coronavirus 2",
    "isolate": "SARS-CoV-2/human/USA/WA-PHL-2026-0118-0447/2026",
    "collection_date": "2026-01-18",
    "geo_loc_name": "USA: Washington, King County",
    "host": "Homo sapiens",
    "host_disease": "COVID-19",
    "isolation_source": "nasopharyngeal swab",
    "purpose_of_sequencing": "Baseline surveillance (random sampling)",
    "sequencing_technology": "Illumina NextSeq 2000",
    "amplicon_pcr_primer_scheme": "ARTIC v5.3.2"
  }
}
```

A record with `collection_date: 2026-01` and `geo_loc_name: USA` is accepted by every repository and close to useless for any method that reads dates or places. Coarsening is no rounding error there: it silently reassigns the observation to the middle of a window, which in a doubling epidemic is a different epidemiological world, and to a centroid that may be a thousand kilometres from where the infection occurred.

## What a surveillance database is and is not

A surveillance database is a record of sequencing effort crossed with epidemiology, and the two cannot be separated without design information that is usually absent. A cluster of near-identical genomes from one county in one week is consistent with a real transmission chain and with an outbreak investigation that sequenced forty contacts; a lineage's rise in a database is consistent with real growth and with a laboratory switching from targeted to baseline sampling mid-quarter. Nothing in the sequences distinguishes these. `purpose of sequencing`, a sampling fraction and a batch identifier do, which is why they are required fields rather than nice-to-have ones, and why Liu et al. conclude that adjustment "is likely to be feasible only when those differences are known".

Sequence counts are used as denominators when they are not denominators. Lineage proportions are computed over sequences; the sequenced set is a biased sample of the diagnosed set, which is a biased sample of the infected set, and the two biases change over time. Reporting a proportion as "X% of cases" when it is X% of sequences, from a pool selected on travel history, Ct and outbreak status, is the single most common misstatement in surveillance output.

Capacity is pathogen-specific and does not transfer automatically. The amplicon scheme, the reference genome, the mapping and consensus parameters, the nomenclature and its assignment tool, and the quality thresholds are all specific to the pathogen; the instrument, the trained staff and the courier network are not. A laboratory that sequenced SARS-CoV-2 at scale has a real head start on the next respiratory virus and no scheme, no curated reference set, no clade definitions and no validated thresholds for it — and the primer-dropout episodes above show that even within one pathogen the scheme is a maintained artefact whose failure mode activates whenever the target evolves under it.
