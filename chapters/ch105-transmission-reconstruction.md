# Chapter 105 - Transmission Reconstruction

- [Transmission divergence and the resolution limit](#transmission-divergence-and-the-resolution-limit)
  - [The probability of a direct link given a mutation count](#the-probability-of-a-direct-link-given-a-mutation-count)
  - [Exclusion is what sequence resolves](#exclusion-is-what-sequence-resolves)
- [Unsampled cases](#unsampled-cases)
- [Joint genomic and epidemiological models](#joint-genomic-and-epidemiological-models)
- [Within-host diversity and transmission bottlenecks](#within-host-diversity-and-transmission-bottlenecks)
  - [Estimators](#estimators)
  - [The estimates are contested, and the shared-variant signal is the suspect one](#the-estimates-are-contested-and-the-shared-variant-signal-is-the-suspect-one)
  - [Methods that consume within-host frequencies](#methods-that-consume-within-host-frequencies)
- [Sampling the space of transmission trees](#sampling-the-space-of-transmission-trees)
- [What validation shows](#what-validation-shows)
- [Failure modes](#failure-modes)

Three distinct trees are in play whenever a sequence dataset is used to ask who infected whom, and conflating any two of them is the most common error in the field.

The **phylogeny** relates the sampled sequences: tips are samples, internal nodes are coalescences of pathogen lineages, branch lengths are evolutionary time or substitutions. Reconstructing it is Ch. 93; placing new sequences onto a pandemic-scale one is Ch. 94.

The **transmission tree** relates hosts. Its nodes are infected individuals, its edges infection events, its time axis infection times. It is not bifurcating: a superspreader has many children, and a host that infects nobody is a leaf whether or not it was sampled.

The **within-host genealogy** relates the pathogen lineages inside one host between infection and sampling. It is a coalescent process (Ch. 97) in a population founded by whatever crossed the transmission bottleneck and then grown.

The phylogeny is the within-host genealogies of all hosts stitched together at transmission events. Three consequences follow, each routinely violated in published outbreak reports. An internal node is a coalescence, not a transmission event; under a complete bottleneck the coalescence of the lineages ancestral to two recipients happens at or before the donor's own infection, not when the donor infected them. A host occupies a connected *region* of the phylogeny rather than a point, so two sequences from one host need not be sister tips. And topology does not determine the transmission tree: many transmission trees are compatible with one phylogeny, differing in where along each branch the host changes and in how many unsampled hosts intervene.

The representation that makes this precise is the coloured phylogeny of Didelot et al. (*Mol. Biol. Evol.* 2014, 10.1093/molbev/msu121): each branch of the timed phylogeny is coloured by the host it was in, each host's colour class is a connected subtree, and a transmission event is a colour change on a branch. Hall, Woolhouse and Rambaut (*PLoS Comput. Biol.* 2015, 11(12):e1004613) give the equivalent formulation as a partition of the node set.

## Transmission divergence and the resolution limit

The quantity that bounds everything is the number of mutations expected to separate a donor's sequence from that of the host they infected. Campbell et al. (*PLoS Pathog.* 2018, 14(2):e1006885) name it *transmission divergence*; its expectation is the product of substitution rate per site per unit time, genome length, and the time separating the two infections. Taking rates and generation times as given (clocks are Ch. 104), the product for the ten pathogens in that paper's Table 1 is:

| Pathogen | Generation time, days (SD) | Rate, subs site⁻¹ day⁻¹ | Genome, bp | Expected divergence per transmission |
|---|---|---|---|---|
| Influenza A (H1N1) | 3.0 (1.5) | 1.19 × 10⁻⁵ | 13,155 | 0.47 |
| SARS-CoV | 8.7 (3.6) | 1.14 × 10⁻⁵ | 29,714 | 2.95 |
| MERS-CoV | 10.7 (6.0) | 0.25 × 10⁻⁵ | 30,115 | 0.81 |
| EBOV | 14.4 (8.9) | 0.31 × 10⁻⁵ | 18,958 | 0.85 |
| MRSA | 15.6 (10.0) | 5.21 × 10⁻⁹ | 2,842,618 | 0.23 |
| *K. pneumoniae* | 62.7 (24.0) | 6.30 × 10⁻⁹ | 5,305,677 | 2.10 |
| *S. pneumoniae* | 6.6 (1.8) | 5.44 × 10⁻⁹ | 2,126,652 | 0.076 |
| *M. tuberculosis* | 324.4 (384.5) | 0.24 × 10⁻⁹ | 4,411,621 | 0.34 |
| *S. sonnei* | 8.5 (3.0) | 1.64 × 10⁻⁹ | 4,825,265 | 0.067 |
| *C. difficile* | 28.4 (14.9) | 0.88 × 10⁻⁹ | 4,290,252 | 0.107 |

The products are computed from that table's values. The paper reports mean transmission divergence below one for eight of the ten, with *K. pneumoniae* and SARS-CoV reaching as many as 15 mutations between pairs and phybreak-simulated means of 4.83 and 3.40 for those two — higher than the bare product because within-host coalescence adds evolutionary time above the generation interval. Over 90% of sequences in simulated *S. sonnei* and *S. pneumoniae* outbreaks were identical under both within-host models, and 30% to 50% in MERS-CoV and EBOV outbreaks. Campbell et al.'s Discussion calls low transmission divergence "a hard limit to the resolution of various reconstruction methods" and reports that beyond the first mutation "diversity between transmission pairs seemed to provide limited additional information": the gain in reconstruction accuracy is a saturating exponential, `i − i·exp(−a·K)`, with almost all of it between zero and one mutation.

A 2026 reconstruction of the 2014 Kenema Government Hospital Ebola outbreak puts this in operational form: about 1.2 × 10⁻³ substitutions per site per year across the 18.9 kb genome is roughly one consensus substitution every 16 days, against serial intervals of 14–15 days, so "successive infections could carry identical consensus genomes, while differences of one or two substitutions could not distinguish direct transmission from chains involving unsampled intermediates" (Shin et al., medRxiv `10.64898/2026.10.26.26366557`).

Whether two isolates fall inside the same cluster, by allele or SNP threshold or by nomenclature, is Ch. 103; what can be inferred about transmission *within* a cluster is the subject here. A threshold permissive enough to catch real transmission pairs admits many unlinked pairs with them.

### The probability of a direct link given a mutation count

The decision-relevant quantity is the posterior probability that a pair separated by *m* mutations is a direct transmission pair. Wohl, Giles and Lessler (*PLoS Comput. Biol.* 2021, 17(7):e1009182) assemble it from a *generation-separation distribution* g(i), the probability that two sampled cases are separated by *i* transmission generations, and the distribution of mutation counts given *i*. They take the second as Poisson with mean *i*·μ for μ substitutions per genome per generation, and note that obtaining g(i) "is a non-trivial task", estimating it by simulation.

The Poisson is exact only if elapsed time is fixed, and it is not: every pathogen in the table above has a generation-interval standard deviation comparable to its mean. Integrating Poisson mutation accumulation over a Gamma-distributed elapsed time gives a negative binomial exactly, the form Tran-Kiem et al. derive for the analogous between-group problem (medRxiv `10.1101/2025.08.07.25333239`), where conditional on the number of generations both the mutation count and the number of group jumps are negative binomial.

```python
import numpy as np
from scipy.stats import nbinom

def generation_separation(off_r, off_p, rho, n_cases, reps, rng, g_max=10):
    """g[i] = P(two sampled cases are i transmission generations apart).

    Galton-Watson outbreak with the negative-binomial offspring distribution
    used by TransPhylo (Didelot et al., Mol. Biol. Evol. 2017,
    10.1093/molbev/msw275), mean R = off_r*off_p/(1-off_p); each case sampled
    independently with probability rho. Separation is the path length between
    the pair in the transmission tree, so a donor-recipient pair gives 1 and
    two cases infected by the same host give 2.

    Conditioning on reaching n_cases biases toward large outbreaks; the bias is
    in g(i)'s tail, not in g(1), which is what the link posterior leans on.
    """
    counts = np.zeros(g_max + 1)
    for _ in range(reps):
        parent, frontier = [-1], [0]
        while frontier and len(parent) < n_cases:
            nxt = []
            for host in frontier:
                for _ in range(rng.negative_binomial(off_r, 1.0 - off_p)):
                    if len(parent) >= n_cases:
                        break
                    parent.append(host)
                    nxt.append(len(parent) - 1)
            frontier = nxt
        sampled = np.flatnonzero(rng.random(len(parent)) < rho)
        if sampled.size < 2:
            continue
        lineage = {}
        for h in sampled:
            chain, u = [], int(h)
            while u != -1:
                chain.append(u)
                u = parent[u]
            lineage[int(h)] = chain
        for j, a in enumerate(sampled):
            depth_a = {u: k for k, u in enumerate(lineage[int(a)])}
            for b in sampled[j + 1:]:
                for k, u in enumerate(lineage[int(b)]):
                    if u in depth_a:
                        d = depth_a[u] + k
                        if 1 <= d <= g_max:
                            counts[d] += 1
                        break
    return counts / counts.sum()


def mutation_pmf(m, g, clock, genome_len, gen_mean, gen_sd, extra_shape=0.0):
    """P(m mutations | g generations), integrating Poisson over elapsed time.

    Generation intervals are Gamma with the given mean and SD; g of them sum to
    Gamma(g*shape, rate). Mutations arrive at rate clock*genome_len per unit
    time, so marginally the count is negative binomial. extra_shape adds
    sampling-delay time in the same rate units: it lengthens both branches of
    the pair and inflates m without carrying information about the link.
    """
    shape = (gen_mean / gen_sd) ** 2
    rate = gen_mean / gen_sd ** 2
    lam = clock * genome_len
    return nbinom.pmf(m, g * shape + extra_shape, rate / (rate + lam))


def p_direct(m, g_dist, **kw):
    """Posterior P(direct transmission | m mutations separate the pair)."""
    g = np.arange(1, len(g_dist))
    post = g_dist[1:] * np.array([mutation_pmf(m, int(i), **kw) for i in g])
    return post[0] / post.sum()


PATHOGENS = {  # Campbell et al., PLoS Pathog. 2018 14(2):e1006885, Table 1
    "influenza A H1N1": dict(clock=1.19e-5, genome_len=13_155,    gen_mean=3.0,   gen_sd=1.5),
    "SARS-CoV":         dict(clock=1.14e-5, genome_len=29_714,    gen_mean=8.7,   gen_sd=3.6),
    "EBOV":             dict(clock=0.31e-5, genome_len=18_958,    gen_mean=14.4,  gen_sd=8.9),
    "MRSA":             dict(clock=5.21e-9, genome_len=2_842_618, gen_mean=15.6,  gen_sd=10.0),
    "K. pneumoniae":    dict(clock=6.30e-9, genome_len=5_305_677, gen_mean=62.7,  gen_sd=24.0),
    "S. pneumoniae":    dict(clock=5.44e-9, genome_len=2_126_652, gen_mean=6.6,   gen_sd=1.8),
    "M. tuberculosis":  dict(clock=0.24e-9, genome_len=4_411_621, gen_mean=324.4, gen_sd=384.5),
}

rng = np.random.default_rng(11)
g_dist = generation_separation(off_r=2, off_p=0.5, rho=0.5, n_cases=200,
                               reps=400, rng=rng)

for name, par in PATHOGENS.items():
    mu_lt = par["clock"] * par["genome_len"] * par["gen_mean"]
    p_ident = mutation_pmf(0, 1, **par)          # P(identical | direct pair)
    print(f"{name:18s} E[m|direct]={mu_lt:7.3f}  P(m=0|direct)={p_ident:5.3f}"
          f"  P(direct|m=0)={p_direct(0, g_dist, **par):5.3f}"
          f"  P(direct|m=1)={p_direct(1, g_dist, **par):5.3f}")
```

Two regimes fall out and neither resolves transmission. When the product is well below one, most direct pairs are genetically identical: identity is weak evidence of a link, because unlinked pairs a few generations apart are identical too, and *direction* carries no genetic signal at all, since an identical pair reads the same either way. When the product is well above one — SARS-CoV and *K. pneumoniae* in the table — single mutations do separate hosts, but within-host diversity now contributes comparable divergence, so the mutations distinguishing two samples may have arisen inside one host rather than between them, and an unsampled intermediate becomes indistinguishable from a long sampling delay. There is no regime in which sequence alone resolves who infected whom for every pair.

Wohl et al. convert this into positive predictive value and find it low where sensitivity and specificity look excellent. Their mumps example uses 4.76 × 10⁻⁴ substitutions per site per year over 15,384 sites and an 18-day generation interval, or 0.36 substitutions per genome per generation; with R = 1.70, a two-mutation cutoff gives sensitivity 0.95 and specificity 0.95, and at 93% sampling of 66 genomes the true discovery rate is 0.35. For SARS-CoV-2 they use 24.896 substitutions per genome per year and a 5-day generation time, so 0.34 per generation; with R = 3 the same cutoff gives sensitivity 0.95 and specificity 0.84, and they state that an outbreak of 120 infections cannot reach a 0.9 true discovery rate under "not even perfect sampling". A specificity of 0.84 sounds high and is catastrophic: unlinked pairs grow quadratically with sample size while linked pairs grow linearly, so false links accumulate faster than true ones as surveillance improves.

Tran-Kiem et al. collapse rate and generation time into p, the probability that transmission occurs before a mutation, and mixing into ω, the probability that transmission stays within a group. For identical sequences at p = 0.8, positive predictive value is 0.02 at ω = 0.2 and 0.44 at ω = 0.8; influenza A/H3N2 sits at p = 0.82 for the whole genome and 0.92 for HA alone, one mutation every 19 and 48 days. They call this a *horizon of observability* and "an inherent limit to the resolution genomic data can provide".

### Exclusion is what sequence resolves

What makes genomic outbreak investigation useful despite all of the above is that ruling a link out is far easier than establishing one. A pair separated by more mutations than the clock and generation interval can plausibly produce is not a direct pair, and that inference needs only an upper bound on the clock and a lower bound on the time available, both robust. Establishing a link requires excluding every alternative donor, which requires knowing that none exists — a statement about sampling, not about sequence.

Every systematic comparison recovers this asymmetry in the same statistic: high specificity, low sensitivity. Sobkowiak et al. (*Epidemiol. Infect.* 2023, 151:e105, 10.1017/S0950268823000900) compared seqTrack, TransPhylo, outbreaker2, phybreak, SCOTTI and BEASTLIER on 20 simulated outbreaks with known networks and on 1,014 *M. tuberculosis* genomes from British Columbia. Median sensitivity in either direction reached 0.425 (IQR 0.33–0.52) for outbreaker2 and 0.40 for phybreak on phybreak-generated outbreaks, and 0.26 and 0.23 for TransPhyloMT and TransPhylo on TransPhylo-generated ones; specificity exceeded 0.95 for every model but BEASTLIER. Their conclusion is that all models "may be most useful for ruling out transmission" and that probabilities of linkage should be reported rather than binary calls. Worby, Lipsitch and Hanage (*PLoS Comput. Biol.* 2014, 10(3):e1003549) reached the stronger version a decade earlier: with within-host diversity present, sequencing a single isolate per case "may be little better than random link selection", 99 of 112 nodes in one example outbreak had posterior entropy within one bit of random guessing, and "individual transmission routes cannot be resolved by sequence data alone".

## Unsampled cases

A reconstruction conditioned on the sampled cases alone forces every case to have been infected by another sampled case, biasing the posterior toward direct links and inflating the apparent density of the network. Unsampled cases are the rule in surveillance data (Ch. 102), so the bias is the default.

TransPhylo (Didelot et al., *Mol. Biol. Evol.* 2017, 10.1093/molbev/msw275) lets the number of hosts vary. Transmission is a branching process with negative-binomial offspring α(k) = C(k+r−1, k) pᵏ (1−p)ʳ of mean R = rp/(1−p), a generation-time density γ(τ) and a sampling-time density σ(τ), each case sampled with probability π. The central object is the probability that an infected individual is *excluded* — unsampled, with no sampled descendant — satisfying ω* = (1−π)·G(ω*) for G the offspring probability generating function, solved numerically. A *modified offspring function* α*(d) = Σ_{k≥d} C(k,d) α(k) ω*^{k−d} collects the probability of d included offspring, and the transmission-tree probability factorises over included nodes:

p*(T|θ) = ∏ᵢ (1−π)^{1−sᵢ} (π σ(t^sam_i − t^inf_i))^{sᵢ} α*(dᵢ) ∏ⱼ γ(t^inf_j − t^inf_i)

For an outbreak still running at time T, sampling becomes time-dependent, π_t = π ∫₀^{T−t} σ(τ)dτ, because individuals infected shortly before T have had less chance to be detected. With the number of hosts unfixed, the MCMC needs reversible jumps adding and removing transmission events; the acceptance ratio for an addition carries |P|/(n + 1 − Σsᵢ), with |P| the phylogeny's total branch length and the denominator the number of removable events in the reverse move.

π is estimated from the data, and on simulations with R = 2 and 100 sampled genomes TransPhylo showed no bias up to π = 0.6 but underestimated higher values with R overestimated in compensation, which the authors attribute to the residual possibility that an unsampled individual acted as an intermediate in any chain. It is also the parameter the result is most sensitive to and the one least often known: the posterior π = 0.93 for the Hamburg tuberculosis outbreak is a value only a densely investigated outbreak in a well-resourced setting supports, while the Kenema analysis worked at 47% of confirmed district cases and 44% of infected healthcare workers, "leaving unsampled intermediates plausible for many links".

SCOTTI (De Maio, Wu and Wilson, 2016, arXiv:1603.01994; *PLoS Comput. Biol.* 2016) routes around the same problem differently: each host is a deme of the structured coalescent, transmission is migration between demes, and unsampled hosts are extra demes whose number is estimated within a user-specified range. Lineages may occupy or enter a host only during its exposure interval [d_r, d_i], supplied as data — arrival at and departure from a ward, in a nosocomial outbreak — which rules out impossible links directly. All demes share one effective size and migration rate, so the model estimates where lineages were, not who was more infectious. Its inaccuracy concentrates in attributing sources to unsampled hosts, which makes it conservative rather than wrong: 95% credible sets contained the true origin 90–100% of the time against Outbreaker's roughly half. On the 2011–2012 Nepali neonatal unit *K. pneumoniae* outbreak it made an unsampled source most likely for the majority of patients against Outbreaker's near-certain assignments among sampled hosts — a disagreement driven entirely by whether unsampled hosts are in the model.

## Joint genomic and epidemiological models

outbreaker2 (Campbell et al., *BMC Bioinformatics* 2018, 19(Suppl 11):363, 10.1186/s12859-018-2330-z; Campbell et al., *PLoS Comput. Biol.* 2019, 10.1371/journal.pcbi.1006930) makes the likelihood modular, as a product of per-case terms that can be swapped independently:

- genetic, p(sᵢ | αᵢ, s_{αᵢ}, κᵢ, μ) = (κᵢμ)^{d} (1 − κᵢμ)^{l−d} for d mutations over l comparable sites across κᵢ generations;
- temporal, the incubation-period density f(tᵢ − T^inf_i) times the κ-fold generation-time convolution w^κ(T^inf_i − T^inf_{αᵢ});
- reporting, p(κᵢ | π) = NB(1 | κᵢ − 1, π), the probability of having missed κᵢ − 1 intermediate cases;
- contact, p(c_ij | αᵢ, κᵢ, ε, λ), with ε the contact reporting coverage and λ the probability of contact between sampled cases that are not a transmission pair. Under the simplifying assumptions that contact is necessary for transmission and false reports are negligible, a direct pair reports contact with probability ε and any other pair with probability λε.

The gain is large where genomic resolution is absent. On simulated Ebola and SARS outbreaks, temporal data alone identified 9% and 10% of infectors correctly; contact data at 60% coverage with about two non-infectious contacts per person raised Ebola accuracy from 9% to 44%, and at 80% coverage with genetic data from 28% to 79%. Contact data was "frequently equally or more informative than fully sampled and error-free genetic sequence data".

That gain is also the hazard. On the 2003 Singapore SARS data — 13 cases, symptom onset dates, genomes, six reported contacts — fixing λ = 0 forced the transmission tree onto the contact network, giving a log-likelihood of −647.4 against −579.2 and, in the authors' reading, ancestries "highly unlikely under the genetic and temporal likelihoods". With a weaker Beta(1, 10) or an uninformative prior on λ, the result was "essentially identical to those inferred in the absence of contact data". The posterior therefore moves between reproducing the contact assumptions and ignoring them as a function of one prior, and the paper's own instruction is that "the sensitivity of the algorithm outputs to the prior distributions should be noted". A reconstruction with a tight contact prior is a contact network with a genomic decoration; reporting it as a genomic result misstates where the inference came from.

```r
# Timed phylogeny first (Ch. 104 for clock models and convergence), then
# transmission events overlaid on it.
library(ape); library(TransPhylo)

phy   <- read.nexus("timetree.nexus")          # e.g. from BEAST or treetime
ptree <- ptreeFromPhylo(phy, dateLastSample = 2014.874)

# Generation time and sampling time as Gamma(shape, scale), in years.
# These priors do much of the inferential work: vary them and re-run.
res <- inferTTree(ptree,
                  w.shape = 1.3, w.scale = 1 / 0.3,      # generation time
                  ws.shape = 1.1, ws.scale = 1 / 0.4,    # infection -> sampling
                  dateT = 2014.96,                       # observation stops here
                  startPi = 0.5, updatePi = TRUE,        # sampling proportion
                  mcmcIterations = 1e5, thinning = 10, verbose = TRUE)

plotTraces(res, burnin = 0.3)
wiw  <- computeMatWIW(res, burnin = 0.3)   # posterior P(i infected j), direct
tdst <- computeMatTDist(res, burnin = 0.3) # posterior generations between pairs
summary(res)                               # R, pi, within-host Ne*g
```

```r
library(outbreaker2); library(ape); library(adegenet)

dna   <- fasta2DNAbin("cluster.fasta")
dates <- as.integer(read.csv("onset.csv")$day)
names(dates) <- read.csv("onset.csv")$id
ctd   <- as.matrix(read.csv("contacts.csv"))        # infector, infectee

data <- outbreaker_data(dates = dates, dna = dna, ctd = ctd,
                        w_dens = dgamma(1:30, shape = 4.0, rate = 0.8),
                        f_dens = dgamma(1:30, shape = 3.0, rate = 0.6))

# Run the same data three ways and compare: the difference between them is the
# weight the contact prior is carrying, not a property of the genomes.
fits <- list(
  genomic_only = outbreaker(outbreaker_data(dates = dates, dna = dna,
                                            w_dens = data$w_dens,
                                            f_dens = data$f_dens),
                            create_config(n_iter = 5e4, sample_every = 50)),
  contact_weak = outbreaker(data, create_config(
                   n_iter = 5e4, sample_every = 50, max_kappa = 5,
                   ctd_directed = TRUE, prior_lambda = c(1, 10))),
  contact_hard = outbreaker(data, create_config(
                   n_iter = 5e4, sample_every = 50, max_kappa = 5,
                   ctd_directed = TRUE, init_lambda = 1e-4,
                   move_lambda = FALSE))        # forces the contact network
)
lapply(fits, function(f) summary(f, burnin = 1e4)$tree)
```

```bash
# SCOTTI: hosts as demes, exposure intervals as data. Install into BEAST 2 and
# build the XML from four CSV/FASTA inputs.
packagemanager -add SCOTTI

python SCOTTI_generate_xml.py \
  --fasta ward.fasta --dates ward_dates.csv \
  --hosts ward_hosts.csv --hostTimes ward_hostTimes.csv \
  --output ward --maxHosts 40 --numIter 20000000 \
  --tracelog 2000 --treelog 20000 --screenlog 20000
beast -beagle ward.xml

# BadTrIP consumes per-sample, per-position nucleotide counts rather than
# consensus sequences, plus sampling dates and exposure intervals per host.
packagemanager -add BadTrIP
```

## Within-host diversity and transmission bottlenecks

Consensus pipelines discard within-host variation (Ch. 102); recovering it is low-frequency variant calling on deep sequence data, with the machinery of Ch. 43. The transmission bottleneck is the number of founding genomes establishing the infection in the recipient, and it fixes how much of the donor's diversity is visible downstream. A bottleneck of one erases within-host diversity at every transmission — the "complete bottleneck" assumption that makes TransPhylo's phylogeny likelihood separable into per-host subtrees and JUNIPER's correspondence between network and tree shape valid. A wide bottleneck leaves shared minority variants between donor and recipient, which is extra evidence for a link and also breaks that separability.

### Estimators

Two estimators dominate. The presence/absence estimator asks only whether each donor variant was detected in the recipient and fits N_b to the pattern of transmitted and lost variants. The beta-binomial estimator of Sobel Leonard et al. (*J. Virol.* 2017, 91(14):e00171-17, 10.1128/JVI.00171-17; correction *J. Virol.* 2019, 93(17):e00936-19) uses the recipient's frequency as well, and its exact form accounts for finite read depth. For a donor variant at site *i*,

L(N_b)ᵢ = Σ_{k=0}^{N_b} p_betabin(R_var,ᵢ | R_tot,ᵢ, k, N_b − k) · p_bin(k | N_b, ν_D,ᵢ)

when the variant is detected in the recipient, and the same sum with the beta-binomial CDF evaluated at the read count corresponding to the calling threshold T when it is not. The binomial term is the probability that *k* of the N_b founders carried the variant; the beta-binomial is the read-sampling distribution given a recipient population founded by *k* variant and N_b − k reference genomes. Their approximate form assumes infinite read depth and uses the Beta density of the recipient frequency directly.

```python
import numpy as np
from scipy.stats import betabinom, binom

def site_loglik(nb, nu_d, r_var, r_tot, thresh):
    """Exact beta-binomial likelihood at one donor-variant site.

    Sobel Leonard et al., J. Virol. 2017 91(14):e00171-17, Eqs. 3-4.
    nu_d    donor variant frequency; only sites above thresh in the donor are used
    r_var   variant reads in the recipient; r_tot total reads there
    thresh  variant calling threshold; r_var below thresh*r_tot is "absent"
    """
    k = np.arange(nb + 1)
    w = binom.pmf(k, nb, nu_d)
    detected = r_var >= np.ceil(thresh * r_tot)
    terms = np.zeros(nb + 1)
    mid = (k > 0) & (k < nb)
    if detected:
        # k = 0 fixes the recipient at the reference allele, k = nb at the
        # variant; neither is a mixture, so the beta-binomial degenerates.
        terms[mid] = betabinom.pmf(r_var, r_tot, k[mid], nb - k[mid])
        terms[0] = float(r_var == 0)
        terms[nb] = float(r_var == r_tot)
    else:
        cut = int(np.ceil(thresh * r_tot)) - 1
        terms[mid] = betabinom.cdf(cut, r_tot, k[mid], nb - k[mid])
        terms[0] = 1.0
        terms[nb] = float(cut >= r_tot)
    return np.log(max(np.dot(w, terms), 1e-300))

def bottleneck_mle(sites, thresh, nb_max=400):
    """MLE and likelihood-ratio 95% interval for N_b from one pair.

    sites: iterable of (nu_d, r_var, r_tot) for donor variants above thresh.
    """
    grid = np.arange(1, nb_max + 1)
    ll = np.array([sum(site_loglik(int(nb), *s, thresh) for s in sites)
                   for nb in grid])
    inside = grid[ll >= ll.max() - 1.92]      # chi2_1, one parameter
    return int(grid[np.argmax(ll)]), (int(inside.min()), int(inside.max()))

# One donor-recipient pair. The two high-frequency variants show the signature
# of a narrow bottleneck -- each is either lost or fixed in the recipient, never
# polymorphic in both. The low-frequency variants are "shared" faithfully, which
# only a wide bottleneck explains, and they are also exactly what contamination,
# index misassignment and a recurrent library artefact would produce.
strong = [(0.42, 0, 10_000),          # donor variant lost in the recipient
          (0.31, 10_000, 10_000)]     # donor variant fixed in the recipient
weak   = [(0.018, 150, 10_000)] * 8
for thresh in (0.01, 0.03, 0.06):
    kept = [s for s in strong + weak if s[0] >= thresh]
    print(thresh, len(kept), bottleneck_mle(kept, thresh))
# 0.01 10 (9, (6, 14))
# 0.03  2 (1, (1, 2))
# 0.06  2 (1, (1, 2))
```

Threshold choice is not a tuning detail. Sobel Leonard et al.'s Methods state that "conservative variant calling thresholds will bias N_b estimates toward lower values" and that "simply excluding variants that are called absent from the analysis, however, will also bias bottleneck size estimates, this time toward higher values", while warning against lowering the threshold because "NGS sequencing errors can also give rise to false positives". Both biases act on the same data in opposite directions.

### The estimates are contested, and the shared-variant signal is the suspect one

For influenza A in natural human infection the two published estimates differ by two orders of magnitude. Sobel Leonard et al. report maximum-likelihood bottlenecks from 49 to 276 virions across nine H1N1pdm pairs and 107 to 370 across seven H3N2 pairs, pooled means 142 and 256, overall mean 196. McCrone et al. (*eLife* 2018, 10.7554/eLife.35962), from 43 high-quality household pairs with coverage above 1000× and a 2% frequency floor validated against plasmid controls, estimate a mean of 1.68 under presence/absence (λ = 1.15; 95% CI 0.49–2.14) and 1.75 under the beta-binomial (λ = 1.25; 95% CI 0.55–2.28), the beta-binomial fitting no better (AIC 80.2 against 74.5). Their estimate "differs substantially from the only other study of bottlenecks in natural human infection", which they attribute to cohort design, season and sequencing method. The mechanistic observation is sharper: donor minority variants were either absent or fixed in the recipient, with "few minority iSNV where polymorphic in both the donor and recipient populations", and relaxing the calling criteria "only led to the inclusion of false positive variants".

SARS-CoV-2 followed the same trajectory. Lythgoe et al. (*Science* 2021, 372(6539):eabg0821, 10.1126/science.abg0821), from 1,313 samples and 14 usable household pairs, put maximum-likelihood bottlenecks "between one and eight" by the exact beta-binomial; only one iSNV was shared by two members of the same household, and of 261 iSNVs appearing in at least two individuals none showed a significant phylogenetic association after multiple-testing correction. Martin and Koelle (*Sci. Transl. Med.* 2021, 13:eabh1803, 10.1126/scitranslmed.abh1803) reanalysed the Austrian superspreading data that had reported bottlenecks on the order of 1,000 virions: estimates dropped for all 13 pairs with donor iSNVs above 6% when the threshold moved from 1% to 3% (paired t-test, p = 0.004), and at 6% the estimate was N_b = 1 for 12 of the 13, mean 1.21, with three or fewer virions in over 99% of successful transmissions. They read the low-frequency shared iSNVs driving the large estimates as "either spurious, potentially arising from systematic issues related to the sequencing protocol" or independent homoplasies, argue against homoplasy from the similarity of frequencies, and note that the variants cluster in a small number of amplicons.

The methodological point generalises beyond any one dispute: **the shared low-frequency variant signal that supports a wide bottleneck is the same signal produced by cross-sample contamination, index misassignment and recurrent library or mapping artefacts.** A shared variant is evidence for a link only if it could not have arisen in both samples independently of transmission, and processing shared between two samples produces exactly that correlation. Lythgoe et al. controlled for it with unique dual indexes, in-run HIV controls showing fewer than 3 SARS-CoV-2 reads in any HIV control, batch separation of linked samples, negative controls, and masking of 18 recurrently variable sites plus 112 vulnerable to in vitro variation; they still attributed two samples with 15 and 18 iSNVs to coinfection or contamination and estimated 1–2% of samples affected.

Anker et al. (bioRxiv `10.64898/2026.03.13.711550`) quantify the residue across sequencing centres. Most iSNVs appeared in fewer than 1% of samples, but "some centres exhibited numerous iSNV positions that were highly recurrent, appearing in as many as 20-50% of samples", mainly at minor allele frequencies of 3–5%, with recurrent clusters near positions ~18,600 and ~25,200. The sets were largely centre-specific, consistent with local library preparation rather than biology: strand bias explained part of them, peaks 150–170 bp from primers and amplicon ends matched Illumina end-of-read error under a non-fragmentation protocol, and overlap with primer-binding regions was close to random. Masking positions shared by more than 1.5% of a centre's samples — 26 to 83 positions per centre-protocol combination, under 0.3% of the genome — removed apparent shared variants between unrelated pairs, and in three household pairs "reduced the estimated bottleneck from over 20 virions in one case to roughly 2–5 virions across all three", while in one pair a shared iSNV survived masking and still supported a direct link. Failure to account for recurrent artefactual iSNVs, they conclude, "qualitatively alters downstream inferences, including estimates of within-host diversity and transmission bottleneck sizes".

### Methods that consume within-host frequencies

BadTrIP (De Maio, Worby, Wilson and Stoesser, *PLoS Comput. Biol.* 2018, 14(4):e1006117) is the direct approach: within-host evolution is a PoMo virtual population of N units (15 or 25 in the paper) with each genome position treated as unlinked, the bottleneck is a drift-only branch of inferred length B, and the likelihood is built from per-base read counts with a sequencing error rate, using the two most common alleles per site and requiring no minimum variant frequency. Simulated accuracy was roughly 50–90% against SCOTTI's 25–70% on consensus sequences and 20–45% for shared-variant clustering, on 10–20 outbreaks per scenario — too few, the authors note, to pin scenario-level patterns. Its constraints are severe: sites assumed unlinked, all hosts observed, no multiple infection of one host, contamination screened beforehand, and fewer than about 100 cases.

JUNIPER (Specht et al., medRxiv `10.1101/2025.03.02.25323192`) removes the scale constraint. Within-host effective population size after inoculation is a pure-birth process e^{βt}; if the first mutation at a site occurs at time t, the mutant fraction at sampling is drawn Beta(1, e^{βt}), a model validated against over 160,000 deep-sequenced SARS-CoV-2 genomes. Phylogeny and transmission network are inferred jointly, which TransPhylo with a fixed input tree cannot do, and are put in one-to-one correspondence by assuming a single inoculating particle per host and all within-host coalescences at inoculation. The transmission and sampling model is TransPhylo's; parallelisation follows from replacing the coalescent prior, which does not factor over subtrees, with the transmission-tree likelihood, which does. Over 23 synthetic outbreaks with targeted inputs, donor-recipient accuracy was 52.2% for direct links, most-likely-donor accuracy 63.9% and donor *set* accuracy 99.2% — the gap between the last two being the exclusion asymmetry — with runtime 2.36 hours per 100 effective samples against 21.3 for BadTrIP and 194 for TransPhylo, and default rather than targeted interval distributions costing about 1%. Its own warning is that the optional incomplete-bottleneck setting "currently requires making several additional assumptions and approximations that may result in overconfidence in the existence of transmission links between hosts with shared intra-host variants", and that assuming complete bottlenecks restricts the tool to pathogens known to have narrow ones.

Its iSNV filters are the operational answer to the artefact problem: LoFreq calls dropped at read depth below 100, fewer than 10 minor-allele reads, or strand-bias Fisher p below 0.05, then a mask on sites whose probability of being drawn more than once in 1,000 trials exceeded 5% — calibrated to the chance of the same iSNV arising de novo twice in an outbreak of 1,000 people.

## Sampling the space of transmission trees

Given a fixed timed phylogeny and a complete bottleneck, the transmission tree is a colouring: an assignment of hosts to internal nodes such that each host's node set is connected and contains its own tips. Sampling that space directly makes the geometry visible — the proposal moves one node's colour to a neighbour's, the connectivity constraint rejects most such moves, and the posterior trades the within-host coalescent off against the generation-time density.

```python
import numpy as np
from math import lgamma

class TransmissionColouring:
    """MCMC over transmission trees given a fixed timed phylogeny.

    parent[i]  parent of node i, -1 at the root
    time[i]    node time, increasing forward; tips are sampling times
    host[i]    host at node i; fixed at tips, sampled at internal nodes

    Transmission events are placed at the child node of a colour change. This is
    the approximation of JUNIPER and Stolz et al. -- that all coalescence in a
    host happens at inoculation -- not TransPhylo, which integrates over the
    position of the event along the branch. Every case is assumed sampled and
    the outbreak over; unsampled hosts need the reversible-jump moves of
    Didelot et al. (Mol. Biol. Evol. 2017, 10.1093/molbev/msw275).
    """

    def __init__(self, parent, time, host, is_tip):
        self.parent = np.asarray(parent, int)
        self.time = np.asarray(time, float)
        self.host = np.asarray(host, int).copy()
        self.is_tip = np.asarray(is_tip, bool)
        self.children = [[] for _ in self.parent]
        for i, p in enumerate(self.parent):
            if p >= 0:
                self.children[p].append(i)
        self.internal = np.flatnonzero(~self.is_tip)
        self.hosts = np.unique(self.host)

    def _root_of(self, h):
        """Top node of host h's colour class, or None if the class is broken."""
        nodes = np.flatnonzero(self.host == h)
        tops = [u for u in nodes
                if self.parent[u] < 0 or self.host[self.parent[u]] != h]
        return int(tops[0]) if len(tops) == 1 else None

    def valid(self):
        return all(self._root_of(h) is not None for h in self.hosts)

    def infector(self, h):
        top = self._root_of(h)
        p = self.parent[top]
        return None if p < 0 else int(self.host[p])

    def within_host_loglik(self, h, neg):
        """Serially-sampled constant-size coalescent inside one host.

        Going backward from the host's most recent event: a branch leaving the
        colour class (a transmission out, or a tip) adds a lineage; an internal
        node of the class merges two, contributing 1/neg.
        """
        nodes = np.flatnonzero(self.host == h)
        events = []
        for u in nodes:
            if self.is_tip[u]:
                events.append((self.time[u], +1))
            else:
                events.append((self.time[u], -1))
                for c in self.children[u]:
                    if self.host[c] != h:
                        events.append((self.time[c], +1))
        events.sort(key=lambda e: -e[0])
        ll, k, t_prev = 0.0, 0, events[0][0]
        for t, kind in events:
            if k >= 2:
                ll -= k * (k - 1) / 2.0 * (t_prev - t) / neg
            if kind == -1:
                ll -= np.log(neg)
            k += kind
            t_prev = t
        return ll

    def loglik(self, neg, gen_shape, gen_rate, off_r, off_p):
        """Within-host coalescent times the branching-process transmission term."""
        ll = 0.0
        offspring = {int(h): 0 for h in self.hosts}
        for h in self.hosts:
            ll += self.within_host_loglik(int(h), neg)
            inf = self.infector(int(h))
            if inf is None:
                continue
            offspring[inf] += 1
            dt = self.time[self._root_of(int(h))] - self.time[self._root_of(inf)]
            if dt <= 0:
                return -np.inf
            ll += (gen_shape * np.log(gen_rate) - lgamma(gen_shape)
                   + (gen_shape - 1) * np.log(dt) - gen_rate * dt)
        for d in offspring.values():   # NB offspring pmf, mean r*p/(1-p)
            ll += (lgamma(d + off_r) - lgamma(d + 1.0) - lgamma(off_r)
                   + d * np.log(off_p) + off_r * np.log(1.0 - off_p))
        return ll

    def step(self, rng, cur_ll, **par):
        """One Metropolis-Hastings recolouring of a single internal node."""
        u = int(rng.choice(self.internal))
        nb = list(self.children[u]) + ([int(self.parent[u])]
                                       if self.parent[u] >= 0 else [])
        cols = [int(self.host[v]) for v in nb]
        new = int(rng.choice(cols))
        old = int(self.host[u])
        if new == old:
            return cur_ll, False
        self.host[u] = new
        if not self.valid():
            self.host[u] = old
            return cur_ll, False
        prop = self.loglik(**par)
        # Neighbour colours are unchanged by recolouring u itself, so the
        # Hastings ratio is just the ratio of their multiplicities.
        log_q = np.log(cols.count(old)) - np.log(cols.count(new))
        if np.log(rng.random()) < prop - cur_ll + log_q:
            return prop, True
        self.host[u] = old
        return cur_ll, False

    def run(self, n_iter, rng, thin=10, **par):
        ll = self.loglik(**par)
        trace, trees = [], []
        for it in range(n_iter):
            ll, _ = self.step(rng, ll, **par)
            if it % thin == 0:
                trace.append(ll)
                trees.append({int(h): self.infector(int(h)) for h in self.hosts})
        return np.array(trace), trees


# Four hosts, one tip each, phylogeny ((A,B),(C,D)): nodes 0-3 are tips for
# hosts 0-3, node 4 joins 0 and 1, node 5 joins 2 and 3, node 6 is the root.
parent = [4, 4, 5, 5, 6, 6, -1]
time   = [10.0, 12.0, 15.0, 18.0, 4.0, 7.0, 1.0]
is_tip = [True, True, True, True, False, False, False]
host   = [0, 1, 2, 3, 0, 2, 0]             # one valid starting colouring
par = dict(neg=2.0, gen_shape=2.0, gen_rate=0.4, off_r=2.0, off_p=0.5)

rng = np.random.default_rng(3)
tc = TransmissionColouring(parent, time, host, is_tip)
trace, trees = tc.run(20_000, rng, thin=20, **par)

from collections import Counter
tally = Counter(tuple(sorted(t.items())) for t in trees)
for topology, n in tally.most_common(4):
    print(round(n / len(trees), 3), topology)
# 0.400 ((0, 1), (1, 3), (2, 3), (3, None))
# 0.224 ((0, 3), (1, 0), (2, 3), (3, None))
# 0.185 ((0, 1), (1, 2), (2, None), (3, 2))
# 0.120 ((0, 2), (1, 0), (2, None), (3, 2))
```

Four hosts and one fixed phylogeny support four transmission topologies with appreciable posterior mass, disagreeing about the index case and about the direction of every link. The single maximum-posterior tree conventionally drawn from such a posterior carries 40% of the mass here.

Posterior support for a pair is the fraction of sampled trees in which it appears, which is what TransPhylo's `computeMatWIW` returns. phybreak (Klinkenberg et al., *PLoS Comput. Biol.* 2017, 13(5):e1005495) samples the same space but infers the phylogeny jointly and replaces the constant within-host size with linear growth at slope *r*, which controls whether coalescences cluster near transmission events (small *r*) or soon after the infector's own infection (large *r*); posterior *r* ran from about 0.3 to 1.1 across their datasets. With few mutations per host the data carry little information about within-host branch lengths, which is why that model is reduced to one parameter.

```r
library(phybreak)

dataset   <- phybreakdata(sequences = snp_matrix, sample.times = sample_days)
MCMCstate <- phybreak(data = dataset)
MCMCstate <- burnin.phybreak(MCMCstate, ncycles = 5000)
MCMCstate <- sample.phybreak(MCMCstate, nsample = 2000, thin = 10)

transtree(MCMCstate, method = "mpc", infection.times = "infector.sd")
infectorsets(MCMCstate)        # credible set of infectors per case
```

```bash
# Timed tree for TransPhylo, from a Nextstrain-style build. The clock rate is
# supplied rather than estimated when the cluster is too shallow to estimate it
# (Ch. 104), and that choice propagates into every transmission probability.
augur refine --tree cluster.raw.nwk --alignment cluster.fasta \
  --metadata cluster.tsv --timetree --coalescent skyline \
  --clock-rate 8.0e-4 --clock-std-dev 1.2e-4 --date-confidence \
  --root best --output-tree cluster.timed.nwk --output-node-data branch.json
```

## What validation shows

Datasets with independently established transmission are rare, and every quantitative accuracy claim rests on a handful of them.

The strongest controlled case is a bovine respiratory syncytial virus experiment in nine cows, infected by co-housing or bronchoalveolar lavage from infectious animals at seven-day intervals and otherwise housed in separate pens. All consensus sequences were identical, leaving shared minority variants and timing as the only evidence. JUNIPER's donor-recipient accuracy — the average posterior probability on the true donor — was 59.5% with the incomplete-bottleneck setting and 55.1% and 53.8% under its others, against 44.5% for outbreaker2, 40.1% for BadTrIP and 25.4% for TransPhylo. A ceiling near 60% on nine animals with known links, fixed intervals and no community background is the realistic upper bound for a slowly-diverging pathogen.

For a field dataset, Sobkowiak et al. used 120 epidemiologically linked case-contact pairs from the British Columbia tuberculosis collection as proxy validation. phybreak identified the most, 17 of 120 (14%); TransPhylo, outbreaker2 and BEASTLIER each identified 14 of 120 (12%); TransPhyloMT had the highest proportion of its own predicted links supported, 31%. The paper's Results gives phybreak's figure as 14% and its Discussion as 17% — an inconsistency in the source, not a transcription error here — and both readings leave recovery of known links in the low teens.

Household studies set the limit empirically. Bendall et al. (medRxiv `10.1101/2022.08.09.22278452`) sequenced SARS-CoV-2 from 706 households with 2,369 participants; 26 households yielded high-quality sequences from at least two contemporaneous infections, of which 15 had indistinguishable consensus sequences among all cases and the remaining 11 differed by one or two mutations. (The abstract summarises this as "0-1 mutations" where the Results give one to two, an inconsistency in the source.) Only one household had two participants sharing a minority iSNV, and iSNV analysis improved inference in 2 of the 15 indistinguishable-consensus households and 6 of the 11 distinct-consensus ones. The Discussion states that "sequence identity can only confirm transmission if the metapopulation is highly sampled and genetically diverse", and that even at community sampling below 5% they "frequently found multiple sequences from the community that were indistinguishable to those within the household".

A structural problem sits underneath all these numbers: the ground truth is itself inferred. Karim (alphaXiv preprint `2606.30842`) audits 75 epidemiologically linked inter-host pairs from the 2022 New York City mpox outbreak and finds 41 of 75 (54.67%, exact 95% CI 42.75–66.21%) genomically unresolved or unsupported as direct links. Accuracy reported against epidemiologically "known" transmission is agreement with a contact investigation, not with transmission.

Simulation-based validation has the complementary weakness. Hozé, Guedj and Opatowski (medRxiv `10.64898/2026.10.18.26364899`) report that adding longitudinal quantitative viral load to household studies raised perfect reconstruction of transmission chains to 87–93%, against 46–57% from symptom onset alone and 68–78% from qualitative PCR. Their own limitation decides how that reads: "the simulated outbreaks were generated under the same viral-kinetic and transmission assumptions used for inference". Sobkowiak et al.'s simulations show the same artefact from the other side — outbreaker2 and phybreak led on phybreak-generated outbreaks, TransPhylo variants on TransPhylo-generated ones.

## Failure modes

**Direction is frequently unidentifiable.** Two identical sequences are identical in both readings, so direction comes entirely from the temporal model — sampling and onset order through the generation-time and sampling-time densities — and sampling order is not infection order. SCOTTI is accurate when sampling is late in infection and poor when it is early; Outbreaker is the reverse, with "acceptable accuracy when the order of transmission is largely reflected by the order of sampling, and low accuracy otherwise". Sobkowiak et al. quote sensitivity "in either direction" for this reason. The Kenema analysis records the honest version pair by pair: a driver and the nurse who cared for him had identical consensus genomes and a documented care relationship eleven days apart, and "the sequence data alone could not establish direction".

**Sampling density determines the answer.** The same data at π = 0.9 and π = 0.4 give different topologies, not just different uncertainty, because the model must decide whether an unsampled intermediate or a direct link explains each gap. π is usually unknown and often not estimable: TransPhylo's own simulations underestimate it above 0.6, and its posterior depends on the sampling-time prior.

**The epidemiological priors do much of the inferential work.** Generation-time and sampling-time distributions enter every method here, and where transmission divergence is below one they carry most of the signal. The λ sensitivity in outbreaker2 is the explicit case; TransPhylo's `w.shape`/`ws.shape` are the same lever less visibly. The minimum reporting standard is the same reconstruction under several prior settings, with the variation shown.

**Recombination breaks the single-tree assumption.** Every method above overlays transmission on one genealogy, while bacterial recombination and viral reassortment produce different genealogies at different loci; phybreak attributes a parsimony surplus in its H7N7 avian influenza analysis to unmodelled reassortment. MxSure (Khurram et al., bioRxiv `10.64898/2026.06.24.734158`) estimates within-host substitution rates and SNP thresholds from pairwise distances while modelling strain replacement explicitly: on a longitudinal infant carriage cohort it recovered 5.12 SNPs year⁻¹ genome⁻¹ for *S. pneumoniae* (95% CI 4.13–6.74) from a recombination-corrected tree, and its 95th-percentile one-year threshold of 9 SNPs gave a false positive rate of 0.08% against 17.18% for a Youden-index threshold.

**Superinfection and reinfection violate one infection per host.** TransPhylo, phybreak and BadTrIP assume a single infection per host; SCOTTI allows a host-deme to be colonised more than once, and an unsampled deme with unbounded exposure can stand for several intermediates. Chronic and carriage infections break the assumption worst where within-host diversity is largest: *S. aureus* hosts can carry multiple distinct lineages and transmit different ones at different times, so the single sequenced genome need not represent what was transmitted.

**The output is read as attribution.** A posterior over donor-recipient pairs is produced for infection control, used to decide whether a ward closes or a practice changes, and in some settings entered into legal proceedings about who infected whom. What it reports is support for a link conditional on a sampling proportion, a generation-time prior, an assumed bottleneck, a variant-calling threshold and a mask; it is not a statement that one person infected another. Three results above make the gap concrete. Donor *set* accuracy of 99.2% alongside most-likely-donor accuracy of 63.9% on the same synthetic outbreaks means a method reliable about which group contains the infector and unreliable about which member of it. A specificity of 0.84 with sensitivity 0.95 produces a true discovery rate that falls as sampling improves. And masking under 0.3% of the genome moved a bottleneck estimate from over 20 founding virions to roughly 2–5, so a shared variant reported as evidence of a link can be an artefact of the centre that sequenced both samples. The output the inference supports is a ranked set of plausible infectors with its posterior mass, the assumed sampling proportion and priors named, and the pairs that are excluded stated rather than the pairs that are linked.
