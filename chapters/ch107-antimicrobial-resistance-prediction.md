# Chapter 107 - Antimicrobial Resistance Prediction

- [Mechanisms, ordered by how legible they are in a genome](#mechanisms-ordered-by-how-legible-they-are-in-a-genome)
- [What a catalogue is, and what it cannot contain](#what-a-catalogue-is-and-what-it-cannot-contain)
  - [Grading, and the WHO tuberculosis catalogue](#grading-and-the-who-tuberculosis-catalogue)
- [A rules engine that can decline to answer](#a-rules-engine-that-can-decline-to-answer)
- [The error framework, and why it is asymmetric](#the-error-framework-and-why-it-is-asymmetric)
- [MIC regression, and what essential agreement hides](#mic-regression-and-what-essential-agreement-hides)
- [The accuracy gradient, by organism and drug](#the-accuracy-gradient-by-organism-and-drug)
- [Learned classifiers learn lineage](#learned-classifiers-learn-lineage)
- [Running the tools](#running-the-tools)
- [What a laboratory may report](#what-a-laboratory-may-report)
- [Failure modes](#failure-modes)

The quantity a clinical laboratory measures is the minimum inhibitory concentration (MIC): the lowest antibiotic concentration that prevents visible growth of an isolate after overnight incubation. Reference broth microdilution tests a geometric series of concentrations, each twice the last — 0.25, 0.5, 1, 2, 4 mg/L — so an MIC is a censored, discretised observation whose resolution is one doubling dilution and whose reproducibility is about the same. Repeating the test on the same isolate in the same laboratory moves the answer by one dilution often enough that agreement within one doubling dilution, not exact agreement, is the accepted standard of equivalence between methods (ISO 20776-2:2021 defines essential agreement as a device MIC "within plus or minus one two-fold dilution step from the MIC value established with the reference method").

A breakpoint converts that number into a category. A committee — the Clinical and Laboratory Standards Institute (CLSI) in the United States, the European Committee on Antimicrobial Susceptibility Testing (EUCAST) in much of Europe — fixes concentrations above which an isolate is reported resistant (R) and below which susceptible (S), with an intermediate band (EUCAST now reads I as "susceptible, increased exposure"). Breakpoints are set from pharmacokinetics, attainable dosing, and clinical outcome data, not from the MIC distribution alone, and they are revised. The purely microbiological boundary is the epidemiological cut-off (ECOFF), the upper edge of the wild-type MIC distribution for a species. The aggregate of categorical results across a laboratory's isolates, tabulated as percentage susceptible per organism-drug pair, is the antibiogram, and it is what empirical therapy is chosen from.

Predicting resistance from a genome therefore means predicting a noisy physical measurement and then applying a policy that can change without any change in biology. The two halves fail differently and the literature routinely conflates them. The committees also disagree with each other: across 356 clinical Enterobacteriaceae interpreted under both systems, CLSI-EUCAST agreement was slight for fosfomycin (κ = 0.1261; 7.1% resistant under CLSI against 54.2% under EUCAST) and moderate for amikacin (κ = 0.4704) and amoxicillin-clavulanate (κ = 0.4475) (*Cureus* 2023, PMC10149341). A classifier trained on CLSI labels and scored against EUCAST labels shows errors that are purely interpretive.

A resistance gene detected in a metagenome sits outside this frame: it is not attributable to an organism and predicts no phenotype for any organism (Ch. 108). The subject here is a cultured isolate, or a sequence that stands for one.

## Mechanisms, ordered by how legible they are in a genome

Prediction accuracy tracks mechanism, along a gradient from directly readable to invisible.

**Acquired genes** are horizontally transferred enzymes and modifying proteins — β-lactamases, aminoglycoside-modifying enzymes, *mecA* encoding a penicillin-binding protein with low β-lactam affinity, *tet* efflux and ribosomal protection proteins. Presence is the signal. The protein either exists in the cell or does not, its biochemistry is characterised, and homology search finds it. This is the easy case, and it is where genomic prediction works.

**Target-site point mutations** alter the drug's binding site: *rpoB* for rifampicin, *gyrA*/*parC* for fluoroquinolones, 23S rRNA for macrolides, *katG* and *inhA* for isoniazid. Tractable, but presence of the gene is uninformative — the specific substitution matters, and each one has to be in a catalogue before it can be interpreted. The organism must also be known, because the same codon in a different species means something else.

**Efflux up-regulation and porin loss** are the first hard class. Both usually arise through loss of function in a regulator (*mexR*, *nalD*, *mexZ*, *ramR*, *acrR*) or in a porin itself, and loss of function is reachable by a large and open set of frameshifts, premature stops, insertion-sequence disruptions and deletions distributed over many genes. A catalogue of substitutions does not enumerate it. Detection requires scoring gene *function* rather than gene sequence, and the scoring is unreliable in draft assemblies where a contig break mimics a truncation.

**Expression and copy number** are the second hard class, and they defeat sequence-presence logic outright. *E. coli* carrying *bla*<sub>TEM-1</sub> as its only acquired β-lactamase spans the whole co-amoxiclav MIC range; in 377 bacteraemia isolates, Matlock et al. (2025, *Nat. Commun.* 16:8669) found 38.2% at 8/2 mg/L, 22.8% at 16/2 and 19.9% above 32/2, with expression varying across the phylogeny even after promoter variants and copy number were accounted for, and phylogenetic effects alone moving 19% (55/292) of isolates across the EUCAST breakpoint. Davies et al. (2020, *Antimicrob. Agents Chemother.* 64:e02026-19) quantified the same system over 976 isolates: β-lactamase presence/absence alone gave 23% sensitivity (78/339) for amoxicillin-clavulanate resistance, while adding promoter mutations, relative coverage as a copy-number proxy and porin loss reached 82% sensitivity and 93% specificity, and they conclude that "amoxicillin-clavulanate resistance in *E. coli* is quantitative, rather than qualitative". Copy number can be extreme: tandem amplification of a 10 kb module carrying *bla*<sub>TEM-1</sub> reached an estimated 113 copies per cell under piperacillin-tazobactam selection, a state short reads cannot assemble and that subculture without antibiotic erases (*mBio* 2018, 10.1128/mbio.00583-18).

**Heteroresistance** is not representable in a per-isolate call at all. A resistant subpopulation at a frequency of 10<sup>−7</sup> or higher, growing at concentrations at least eightfold above those that stop the majority, does not map to one S or R label. Pereira et al. (2021, *Commun. Biol.* 4:521) show these subpopulations are unstable — copy number fell at an average 0.31% per generation without selection, and roughly 20 generations of growth in blood culture reverted isolates that had tested resistant back to susceptible — and in all 11 confirmed heteroresistant *E. coli* isolates, "heteroresistance was not detected by this method" when tested by disk diffusion. The sequenced colony is a sample of the population, and a consensus assembly discards the frequency information a call would need.

## What a catalogue is, and what it cannot contain

A catalogue entry binds a genetic observation to a drug, with a grade expressing how much evidence supports the binding. Two architecturally distinct kinds exist, and conflating them causes real errors.

A **presence catalogue** is a set of reference protein or nucleotide sequences plus thresholds; a hit means "this gene is here". NCBI's Reference Gene Catalog is the exemplar, searched by AMRFinderPlus (Feldgarden et al., 2021, *Sci. Rep.* 11:12728) with BLASTP or translated BLASTX plus curated HMMs; at database version 2020-07-16.2 it held 6,428 genes, 627 HMMs and 682 point mutations, of which 5,588 were AMR genes covering 31 drug classes. Naming is resolved through the Reference Gene Hierarchy, a tree of alleles, genes and families that "drives the gene identification and naming algorithm of AMRFinderPlus": where a hit lands in the tree determines whether the report says `blaCTX-M-15`, `blaCTX-M-1 family` or only `class A beta-lactamase`. The precision of the name is the precision of the phenotypic claim.

A **mutation catalogue** enumerates specific variants at specific loci. ResFinder handles acquired genes and PointFinder the chromosomal mutations, split deliberately; at the version evaluated by Bortolaia et al. (2020, *J. Antimicrob. Chemother.* 75:3491) PointFinder held 266 mutations in 39 genes, for a short list of species. CARD spans both: v3.2.4 carried 6,627 ontology terms, 5,010 reference sequences and 5,057 detection models under "nine possible detection model types" (Alcock et al., 2023, *Nucleic Acids Res.*), including the protein homolog model for presence, the protein variant model for substitutions, the rRNA gene variant model, the protein overexpression model and the protein knockout model — a model-type taxonomy corresponding exactly to the mechanism gradient above. The Resistance Gene Identifier (RGI) resolves hits into Perfect (exact match to a curated sequence or mutation), Strict (within CARD's curated bit-score cut-off) and Loose (below it); only Perfect and Strict count as findings. MEGARes v3.0 targets a third input — 8,733 accessions in an acyclic hierarchy of 4 types, 59 classes, 233 mechanisms and 1,448 gene groups, 589 of them carrying resistance-conferring variants with flanking context so variants can be checked on unassembled metagenomic reads, where RGI and PointFinder "required high-quality assembled and/or translated data" (Bonin et al., 2023, *Nucleic Acids Res.* 51:D744).

The databases disagree on names. A comparative review of ARGminer, CARD, MEGARes, NDARO, ResFinder/PointFinder and SARG concludes that "major differences can be observed in ARG nomenclature between databases" and that "a standardization procedure would be advantageous" (Papp and Solymosi, 2022, *Antibiotics* 11:339). Coverage of mutation-mediated resistance is narrower and more uneven than gene coverage — CARD covers 37 genera, NDARO 11 and PointFinder 10 — so switching databases switches which mechanisms a pipeline can see at all. Harmonisation runs through the Reference Gene Hierarchy on NCBI's side and the Antibiotic Resistance Ontology on CARD's, with `argNorm` mapping third-party output onto ARO terms.

### Grading, and the WHO tuberculosis catalogue

The best-evidenced catalogue in the field is the WHO *Catalogue of mutations in Mycobacterium tuberculosis complex and their association with drug resistance*. The second edition (WHO, 2023) was built from 52,567 isolates with paired whole-genome sequencing and phenotypic drug susceptibility testing; the third edition (WHO, 30 October 2026) draws on "more than 71 000 clinical isolates from over 75 countries" and extends evidence to bedaquiline, linezolid, delamanid, pretomanid and cycloserine.

Its grading system is the model worth copying. Every observed variant is placed in one of five groups: 1, associated with resistance; 2, associated with resistance (interim); 3, uncertain significance; 4, not associated with resistance (interim); 5, not associated with resistance. Groups 1 and 2 are "markers of clinically relevant phenotypic resistance", groups 4 and 5 are "not markers of resistance", and of group 3 the report says only that "the role of Group 3 mutations remains uncertain from the available evidence". Promotion to group 1 requires at least five resistant and five susceptible isolates carrying the mutation *solo* — with no other resistance-associated variant for that drug — a lower 95% bound on the solo positive predictive value of at least 25%, and an odds ratio significantly above 1 after false-discovery-rate correction. The solo criterion is the methodological core: without it, a variant that merely co-travels with a genuine determinant inherits its predictive value.

The grade distribution shows where the evidence is. For rifampicin, the second edition graded 26 variants into group 1 and 110 into group 2 against 4,484 left in group 3; for isoniazid, 7 and 135 against 5,404; for linezolid, 1 and 7 against 844. Most observed variation is uninterpretable.

Performance follows. Treating groups 1 and 2 as predicting resistance, the second edition's own evaluation reports sensitivity and specificity of 93.3% and 96.9% for rifampicin, 91.6% and 97.9% for isoniazid, 81.1% and 91.6% for ethambutol, 78.0% and 97.9% for pyrazinamide, 84.8% and 96.9% for levofloxacin, 85.7% and 93.5% for moxifloxacin, 79.7% and 94.1% for streptomycin, 74.8% and 85.9% for ethionamide, 72.8% and 98.3% for amikacin — and then 49.4% and 98.7% for bedaquiline, 34.0% and 99.8% for linezolid, 17.0% and 98.7% for clofazimine, 14.7% and 99.9% for delamanid. The gradient is the catalogue's own account of itself: high sensitivity where resistance runs through a few well-sampled target-site mutations, collapsing sensitivity with near-perfect specificity for the newer agents where resistance is rare, mechanistically heterogeneous and barely sampled. A catalogue holds only mechanisms someone has characterised, so its blind spots appear as false susceptibility — preferentially for the drugs a patient is switched to when the first-line drugs fail.

Applying a catalogue is not a lookup. The WHO catalogue ships additional grading rules — loss-of-function rules, rules for non-silent variation in defined resistance-determining regions, epistasis caveats — and Laurent et al. (2025, *J. Clin. Microbiol.*, PMC12054046) argue that published evaluations have under-applied them, that "numerous false-susceptible results appear to be due to missed variants rather than limitations of the two catalogs", and that "epistasis must also be considered when interpreting some mutations". Their own run of TB-Profiler v6.3.0 against the second edition gives 99% sensitivity and 100% specificity for rifampicin, 89% and 100% for isoniazid, 94% and 71% for ethambutol, and 97% and 62% for moxifloxacin — specificities that diverge sharply from the catalogue's own, on a much smaller and differently composed panel.

The rules themselves misfire on edge cases. In the Dutch national reference database, a low-frequency *rpoB* 1346 T→A call appeared at allele frequency ≥1% in 57% of 2016-2021 genomes and in under 1% of 2022-2024 genomes, triggering the emerging-resistance rule although all 1,115 isolates with susceptibility data were susceptible except 14 resistant for other reasons; and deletion of one copy of the *fbiC* tandem repeat, present in 1,962 of 7,329 genomes and in all 1,054 lineage 3 genomes, annotates as a frameshift and fires the loss-of-function rule for delamanid and pretomanid although the coding region is intact (*Microbiol. Spectr.* 2026, 10.1128/spectrum.01821-26). Both are artefacts of the reference and the annotator, both lineage-correlated, and both produced false resistance at scale until the catalogue and TB-Profiler were patched.

## A rules engine that can decline to answer

What distinguishes a clinically usable catalogue system from a classifier is that it can return nothing. Three outcomes — resistant, susceptible, no confident call — let the system separate "the genome shows a mechanism" from "the genome shows no mechanism and the catalogue is complete enough here for that to mean something" from "the genome shows no mechanism and that is uninformative".

```python
"""Catalogue-based genotype resolution with an explicit no-call outcome."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Entry:
    """One catalogue row. `grade` follows the WHO 1-5 convention: 1/2 are
    resistance markers, 3 is uncertain, 4/5 are not resistance markers."""
    feature: str          # "mecA" or "rpoB_S450L" or "ompK36_truncation"
    drug: str
    grade: int
    organism: str | None = None   # None = applies to any organism


@dataclass
class Observation:
    """What the pipeline found in one isolate."""
    organism: str
    features: set[str] = field(default_factory=set)
    # Loci the pipeline attempted and could NOT call confidently: low depth,
    # a contig boundary inside the locus, or a mixed allele fraction.
    unresolved_loci: set[str] = field(default_factory=set)


class Catalogue:
    """Resolves observations to S / R / no-call for one drug at a time."""

    def __init__(self, entries, rule_out_drugs, locus_of):
        # rule_out_drugs: drugs whose catalogue coverage has been shown
        # adequate to report susceptibility from the absence of markers,
        # i.e. where a measured very-major-error rate bounds the risk.
        self._by_drug = {}
        for e in entries:
            self._by_drug.setdefault((e.drug, e.organism), []).append(e)
        self.rule_out_drugs = set(rule_out_drugs)
        self.locus_of = locus_of   # feature -> locus that must be callable

    def _entries(self, drug, organism):
        return (self._by_drug.get((drug, organism), [])
                + self._by_drug.get((drug, None), []))

    def call(self, obs, drug):
        """Return (call, reason) with call in {'R', 'S', None}."""
        entries = self._entries(drug, obs.organism)
        if not entries:
            return None, f"no catalogue entries for {drug} in {obs.organism}"

        hits_r = [e.feature for e in entries
                  if e.grade in (1, 2) and e.feature in obs.features]
        if hits_r:
            return "R", "resistance marker(s): " + ", ".join(sorted(hits_r))

        hits_u = [e.feature for e in entries
                  if e.grade == 3 and e.feature in obs.features]
        if hits_u:
            return None, "uncertain-grade variant(s): " + ", ".join(sorted(hits_u))

        # Absence of evidence is only evidence of absence if the loci that
        # could have carried evidence were actually interrogable.
        blind = sorted({self.locus_of[e.feature] for e in entries
                        if e.grade in (1, 2) and e.feature in self.locus_of}
                       & obs.unresolved_loci)
        if blind:
            return None, "marker loci not callable: " + ", ".join(blind)

        if drug not in self.rule_out_drugs:
            return None, f"catalogue coverage for {drug} not validated for rule-out"

        return "S", "no resistance marker at fully callable marker loci"


CATALOGUE = Catalogue(
    entries=[
        Entry("mecA", "cefoxitin", 1, "Staphylococcus aureus"),
        Entry("mecC", "cefoxitin", 1, "Staphylococcus aureus"),
        Entry("blaZ", "penicillin", 1, "Staphylococcus aureus"),
        Entry("gyrA_S84L", "ciprofloxacin", 1, "Staphylococcus aureus"),
        Entry("grlA_S80F", "ciprofloxacin", 1, "Staphylococcus aureus"),
        Entry("gyrA_E88K", "ciprofloxacin", 3, "Staphylococcus aureus"),
        Entry("blaKPC", "meropenem", 1, None),
        Entry("blaNDM", "meropenem", 1, None),
        Entry("ompK36_truncation", "meropenem", 3, "Klebsiella pneumoniae"),
    ],
    # Methicillin resistance in S. aureus is reportable in both directions;
    # carbapenem susceptibility in Klebsiella is not, because porin and
    # expression contributions are not catalogued.
    rule_out_drugs={"cefoxitin", "penicillin"},
    locus_of={"mecA": "SCCmec", "mecC": "SCCmec", "blaZ": "blaZ",
              "gyrA_S84L": "gyrA", "gyrA_E88K": "gyrA", "grlA_S80F": "grlA",
              "blaKPC": "blaKPC", "blaNDM": "blaNDM"},
)

cases = [
    (Observation("Staphylococcus aureus", {"mecA", "blaZ"}), "cefoxitin"),
    (Observation("Staphylococcus aureus", {"blaZ"}), "cefoxitin"),
    (Observation("Staphylococcus aureus", {"blaZ"},
                 unresolved_loci={"SCCmec"}), "cefoxitin"),
    (Observation("Staphylococcus aureus", {"gyrA_E88K"}), "ciprofloxacin"),
    (Observation("Staphylococcus aureus", set()), "ciprofloxacin"),
    (Observation("Klebsiella pneumoniae", set()), "meropenem"),
    (Observation("Klebsiella pneumoniae", {"blaKPC"}), "meropenem"),
]
for obs, drug in cases:
    call, why = CATALOGUE.call(obs, drug)
    print(f"{obs.organism:26s} {drug:14s} {str(call):4s}  {why}")
```

Three design decisions carry the clinical weight. An uncertain-grade hit blocks a susceptible call rather than being ignored, because group 3 exists to mark variants that might be mechanisms. A locus the pipeline could not call — low depth, a contig edge, a mixed allele fraction — blocks the susceptible call for every marker on that locus, which is the difference between "*mecA* is absent" and "*mecA* was not successfully looked for". And rule-out eligibility is a per-drug property established by measurement, not a default: the engine reports S only where the very-major-error rate of doing so has been quantified.

## The error framework, and why it is asymmetric

Discordance is counted in a way that reflects consequence. A **very major error** is a false-susceptible result: the reference says resistant, the test says susceptible, and the patient receives a drug that will not work. A **major error** is a false-resistant result: the reference says susceptible, the test says resistant, and the patient receives an unnecessary alternative, usually broader, more toxic or more expensive. A **minor error** involves the intermediate category on one side only. The denominators differ — very major errors over the reference-resistant isolates, major errors over the reference-susceptible — which makes the two rates incomparable to each other and to overall accuracy. Under the United States Food and Drug Administration's criteria for clearing an antimicrobial susceptibility test system, acceptance requires greater than 90% essential agreement, greater than 90% categorical agreement, under 1.5% very major errors and under 3% major errors. ISO 20776-2:2021 dropped categorical agreement and the discrepancy categories entirely — its introduction notes categorical agreement "has not been applied" because interpretive categories were removed from ISO 20776-1 — and substitutes essential agreement of at least 90% plus a bias requirement within ±30%. Comparisons of published evaluations therefore have to state which framework produced the numbers.

```python
"""Very major, major and minor error rates with exact binomial intervals."""
from math import lgamma, log, log1p, exp

CATEGORIES = ("S", "I", "R")


def _log_choose(n, k):
    return lgamma(n + 1.0) - lgamma(k + 1.0) - lgamma(n - k + 1.0)


def _binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p), summed exactly in log space."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    return sum(exp(_log_choose(n, i) + i * log(p) + (n - i) * log1p(-p))
               for i in range(k + 1))


def _solve(f, target, lo=0.0, hi=1.0, iters=200):
    """Bisect a monotone f on [lo, hi] for f(p) == target."""
    f_lo = f(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if (f(mid) - target) * (f_lo - target) > 0.0:
            lo, f_lo = mid, f(mid)
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k, n, alpha=0.05):
    """Exact (Clopper-Pearson) two-sided interval for a binomial proportion.

    The bounds invert the binomial test: the lower bound is the p for which
    P(X >= k) = alpha/2 and the upper bound the p for which P(X <= k) = alpha/2.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    lower = 0.0 if k == 0 else _solve(
        lambda p: 1.0 - _binom_cdf(k - 1, n, p), alpha / 2.0)
    upper = 1.0 if k == n else _solve(
        lambda p: _binom_cdf(k, n, p), alpha / 2.0)
    return (lower, upper)


def error_rates(reference, predicted, alpha=0.05):
    """Categorical agreement and the three error rates, each over the
    denominator the clinical convention requires.

    reference, predicted: sequences of 'S' | 'I' | 'R'.
    """
    pairs = list(zip(reference, predicted))
    for r, p in pairs:
        if r not in CATEGORIES or p not in CATEGORIES:
            raise ValueError(f"category must be one of {CATEGORIES}")
    n = len(pairs)

    n_ref_r = sum(1 for r, _ in pairs if r == "R")
    n_ref_s = sum(1 for r, _ in pairs if r == "S")

    vme = sum(1 for r, p in pairs if r == "R" and p == "S")
    me = sum(1 for r, p in pairs if r == "S" and p == "R")
    # Minor error: exactly one side is intermediate.
    mine = sum(1 for r, p in pairs if r != p and "I" in (r, p))
    agree = sum(1 for r, p in pairs if r == p)

    def rate(k, d):
        lo, hi = clopper_pearson(k, d, alpha)
        return {"count": k, "denominator": d,
                "rate": (k / d if d else float("nan")),
                "ci": (lo, hi)}

    return {
        "n": n,
        "resistance_prevalence": rate(n_ref_r, n),
        "categorical_agreement": rate(agree, n),
        # Denominator: reference-resistant isolates only.
        "very_major_error": rate(vme, n_ref_r),
        # Denominator: reference-susceptible isolates only.
        "major_error": rate(me, n_ref_s),
        "minor_error": rate(mine, n),
    }


def meets_fda_criteria(stats):
    """FDA thresholds: CA > 90%, VME < 1.5%, ME < 3%. The point estimate is
    the criterion; the interval says whether the panel could support it."""
    return {
        "categorical_agreement": stats["categorical_agreement"]["rate"] > 0.90,
        "very_major_error": stats["very_major_error"]["rate"] < 0.015,
        "major_error": stats["major_error"]["rate"] < 0.030,
    }


if __name__ == "__main__":
    # 400 isolates, 25% resistant; 4 false-susceptible, 9 false-resistant.
    ref = ["R"] * 100 + ["S"] * 290 + ["I"] * 10
    pred = (["R"] * 96 + ["S"] * 4           # 4 very major errors
            + ["S"] * 281 + ["R"] * 9        # 9 major errors
            + ["I"] * 6 + ["S"] * 4)         # 4 minor errors
    st = error_rates(ref, pred)
    for key in ("categorical_agreement", "very_major_error",
                "major_error", "minor_error"):
        d = st[key]
        print(f"{key:22s} {d['count']:4d}/{d['denominator']:<4d} "
              f"{100 * d['rate']:6.2f}%  "
              f"[{100 * d['ci'][0]:5.2f}, {100 * d['ci'][1]:5.2f}]")
    print(meets_fda_criteria(st))
```

Two properties of this arithmetic are routinely missed. The very-major-error rate is estimated on the resistant isolates alone, so a panel with few resistant isolates cannot establish it however many susceptible isolates it contains: at 20 resistant isolates, zero errors gives an exact upper bound of 16.8%, and the 1.5% threshold is unreachable. Gordon et al. (2014, *J. Clin. Microbiol.* 52:1182) hit this for gentamicin in *S. aureus*, reporting sensitivity 0.50 (95% CI 0.09-0.91) and noting that "the low frequency of resistance in this collection means the evaluation is underpowered". Nguyen et al. (2019, *J. Clin. Microbiol.* 57:e01260-18) hit it across eight of fifteen antibiotics in *Salmonella*, where the worst very-major-error rates sat on roughly seven resistant genomes each.

And because sensitivity and specificity are conditional on the true category while the quantity a clinician needs — the chance a reported susceptible result is wrong — is not, the predictive values move with resistance prevalence. An evaluation panel enriched for resistant isolates inflates positive predictive value and deflates negative predictive value relative to a clinical population, which is why Feldgarden et al. (2019, *Antimicrob. Agents Chemother.* 63:e00483-19) state explicitly that their enrichment means "the PPV may be overestimated and the NPV underestimated", and why the WHO catalogue's own predictive values carry the caveat that they derive from the sampling frame that built the catalogue (Ch. 102 for how surveillance sampling determines that frame).

## MIC regression, and what essential agreement hides

Predicting the MIC rather than the category keeps the quantitative information and defers the policy. The target is log<sub>2</sub> MIC, the natural scale of the dilution series; the evaluation is essential agreement within one doubling dilution; and the category follows by applying whichever breakpoint is current. Censoring is the detail that most implementations get wrong: a panel reporting "≤0.5" for its lowest dilution and ">32" for its highest is not reporting 0.5 and 32, and a prediction of 0.12 against an observation of "≤0.5" is in agreement, not three dilutions off.

```python
"""MIC-regression evaluation: essential agreement under interval censoring."""
import numpy as np

BREAKPOINT_LOG2 = {        # EUCAST-style: R if log2(MIC) > this value
    "ciprofloxacin_pae": np.log2(0.5),
    "meropenem_pae": np.log2(8.0),
}


def parse_mic(token):
    """'<=0.5' -> (-1.0, 'le'); '>32' -> (5.0, 'ge'); '4' -> (2.0, 'eq').

    Returns log2 of the reported concentration plus the censoring direction.
    """
    token = token.strip()
    if token.startswith("<="):
        return float(np.log2(float(token[2:]))), "le"
    if token.startswith(">"):
        return float(np.log2(float(token[1:].lstrip("=")))), "ge"
    return float(np.log2(float(token))), "eq"


def _discrepancy(obs_log2, censor, pred_log2):
    """Signed distance in doubling dilutions from the censoring interval.

    An observation '<=x' means the true value lies at or below x, so any
    prediction at or below x is consistent and the discrepancy is 0; a
    prediction above x is over by the amount it exceeds x. '>x' mirrors this.
    """
    if censor == "le":
        return max(0.0, pred_log2 - obs_log2)
    if censor == "ge":
        return min(0.0, pred_log2 - obs_log2)
    return pred_log2 - obs_log2


def categorise(log2_mic, breakpoint_log2, intermediate_width=0.0):
    """S / I / R from a log2 MIC. intermediate_width is in doubling
    dilutions below the resistance breakpoint; 0 gives an S/R split."""
    if log2_mic > breakpoint_log2:
        return "R"
    if log2_mic > breakpoint_log2 - intermediate_width:
        return "I"
    return "S"


def mic_agreement(observed_tokens, predicted_mics, breakpoint_log2,
                  intermediate_width=0.0):
    """Essential agreement, exact agreement, bias, and the categories
    needed to feed error_rates()."""
    obs = [parse_mic(t) for t in observed_tokens]
    pred = np.log2(np.asarray(predicted_mics, dtype=float))

    d = np.array([_discrepancy(o, c, p) for (o, c), p in zip(obs, pred)])
    # Predictions are reported on the dilution grid, so round before
    # declaring agreement: a model output of 2^3.4 is a reported MIC of 8.
    d_grid = np.array([_discrepancy(o, c, float(np.round(p)))
                       for (o, c), p in zip(obs, pred)])

    essential = np.abs(d_grid) <= 1.0
    exact = d_grid == 0.0

    obs_cat = [categorise(o, breakpoint_log2, intermediate_width)
               for o, _ in obs]
    pred_cat = [categorise(float(np.round(p)), breakpoint_log2,
                           intermediate_width) for p in pred]

    return {
        "n": len(obs),
        "essential_agreement": float(essential.mean()),
        "exact_agreement": float(exact.mean()),
        # ISO 20776-2 bias: net direction of the discrepancies.
        "bias": float(d.mean()),
        "rmse_log2": float(np.sqrt(np.mean(d ** 2))),
        "observed_categories": obs_cat,
        "predicted_categories": pred_cat,
    }


if __name__ == "__main__":
    observed = ["<=0.25", "0.5", "1", "2", "4", "8", ">32", "<=0.25", "16", "0.5"]
    predicted = [0.12, 0.5, 2.0, 2.0, 2.0, 8.0, 32.0, 0.5, 8.0, 1.0]
    res = mic_agreement(observed, predicted,
                        BREAKPOINT_LOG2["ciprofloxacin_pae"])
    print(f"EA {res['essential_agreement']:.0%}  "
          f"exact {res['exact_agreement']:.0%}  "
          f"bias {res['bias']:+.2f} dilutions  "
          f"RMSE {res['rmse_log2']:.2f}")
    print(error_rates(res["observed_categories"],
                      res["predicted_categories"])["very_major_error"])
```

Essential agreement flatters a model whenever the MIC distribution is concentrated, because predicting the mode wins a dilution band for free. Davies et al. report 97% essential agreement (691/715) for amoxicillin-clavulanate in *E. coli* against 78% exact agreement — and the categorical sensitivity for the same isolates was 82%, because the breakpoint sits inside the distribution where a one-dilution error flips the category. Nguyen et al. achieved roughly 95% accuracy within ±1 dilution across 5,278 NARMS *Salmonella* genomes and 15 antibiotics, with an average very-major-error rate of 2.7% (95% CI 2.4-3.0) and major error 0.1%, but only seven of the fifteen antibiotics met the FDA very-major-error criterion. Reporting essential agreement without the category-level errors at the relevant breakpoint describes the regression, not the clinical product.

## The accuracy gradient, by organism and drug

Read against the mechanism ordering, the published figures form one coherent picture rather than a table of unrelated numbers.

**Where one acquired gene is the mechanism, prediction is near-perfect.** Methicillin resistance in *Staphylococcus aureus* is *mecA* (or *mecC*) encoding PBP2a, and nothing else at clinically relevant frequency. Gordon et al. (2014), on a blind validation set of 491 isolates, report methicillin sensitivity 0.96 (95% CI 0.87-0.99) and specificity 1.00 (0.98-1.00), with two very major and two major errors attributed to laboratory error or culture heterogeneity. The same study, same isolates, reports penicillin specificity 0.77 (0.68-0.84) — a 5.1% major error rate traced to *blaZ* alleles carrying frameshift mutations. One organism, two drugs, and the difference is entirely that *blaZ* presence does not imply a functional β-lactamase while *mecA* presence does.

**Target-site mutations with a dominant allele are nearly as good.** Ciprofloxacin resistance in *Neisseria gonorrhoeae* is GyrA codon 91. UKHSA's GRASP analysis found S91F in 1,816 of 1,831 resistant isolates (99.1%) and 1 of 1,290 susceptible (0.1%), giving sensitivity 99.9% (99.6-100) and specificity 99.8% (99.3-99.9) on a 3,121-isolate test set and 97.6% and 100% on a 1,512-isolate validation set, and concludes the approach "could replace" phenotypic testing while noting that "phenotypic testing will, however, be required to confirm results for unusual amino acids" at codon 91. Holt et al. (AMRgen, bioRxiv 10.64898/2026.05.01.722195) reproduce this on 5,360 Euro-GASP isolates: 99.85% sensitivity, 96.55% specificity, major error 3.45%, no very major errors. In the same species and the same package, tetracycline gives 98.72% sensitivity but 28.09% specificity and a 71.91% major error rate, because RpsJ V57M is carried by 91.2% of isolates and raises the MIC without crossing the clinical breakpoint. The mechanism is detectable; the category is not.

**Food-chain Gram-negatives with mostly-acquired resistomes do well.** McDermott et al. (2016, *Antimicrob. Agents Chemother.* 60:5515) report 99.0% genotype-phenotype concordance over 8,960 tests on 640 non-typhoidal *Salmonella*, overall sensitivity 98.8% and specificity 99.1%, with 100% sensitivity for ciprofloxacin, ceftriaxone, azithromycin, chloramphenicol and tetracycline, and the exceptions falling on aminoglycosides (streptomycin specificity 90.8%, gentamicin sensitivity 94.3%), nalidixic acid (86.7%) and trimethoprim-sulfamethoxazole (86.4%). Feldgarden et al. (2019) extend this to 87,679 susceptibility tests, 98.4% consistent overall, 98.0% for *S. enterica*, 98.9% for *C. jejuni* and 96.7% for *C. coli*, with "gentamicin and streptomycin susceptibility calls in *Salmonella enterica*" the most common incorrect predictions — aminoglycoside resistance runs through a large family of modifying enzymes with overlapping and incompletely characterised substrate ranges, so the gene name does not pin the phenotype. In *Campylobacter*, Hodges et al. (2021, *Front. Microbiol.* 12:776967) find 23S rRNA A2075G and *gyrA* T86I associated 100% with macrolide and fluoroquinolone resistance across 271 isolates, while the same A2075G shows "a lower association" with clindamycin and telithromycin resistance — one genotype, three drugs, three accuracies.

**β-lactams in Enterobacterales are where it breaks.** The mechanism is expression and gene dosage superimposed on enzyme identity, as the *bla*<sub>TEM-1</sub> work above establishes. ResFinder 4.0's validation shows the shape: overall concordance of 97-98% for *E. coli* and 98.8% for *Salmonella*, with "≥95% for 46/51" Gram-negative antimicrobial/species combinations — and then 71.6% for cefepime in Danish *E. coli* and 54.6% for ertapenem in the German blind panel. Carbapenem phenotype in *Klebsiella pneumoniae* depends on carbapenemase and porin together: in 1,490 EuSCAPE isolates, carbapenemase genes were present in 579 and OmpK35/OmpK36 mutations in 579, with 386 carrying both, and only a subset of combinations reached a median meropenem MIC above the clinical breakpoint. Kleborate's authors therefore refuse to predict: it "reports only genotypes and does not provide predictions of clinical antibiotic resistance or virulence", because "accurate phenotypic predictions may not be possible given the complexities" (Lam et al., 2021, *Nat. Commun.* 12:4188).

**Pseudomonas aeruginosa is the far end.** Resistance is dominated by AmpC derepression, efflux up-regulation and porin loss — regulatory and loss-of-function changes whose quantitative consequence is not in the sequence. Khaledi et al. (2020, *EMBO Mol. Med.* 12:e10264) reached macro-F1 of 0.82-0.92 on 414 isolates only by adding transcriptome features for 6,026 genes, reporting that "for all drugs except for ciprofloxacin, gene expression information improved diagnostic performance" — data routine diagnostics cannot supply. Scheper et al. (medRxiv 10.64898/2026.09.10.26362730) sequenced 5,749 consecutive clinical isolates from two tertiary centres with paired results for ciprofloxacin, ceftazidime, meropenem and tobramycin, under lineage-blocked validation throughout, and obtained 43.4% sensitivity for ceftazidime against the 72.4% (54-85) reported from a 204-isolate curated-catalogue validation, attributing the gap to curated reference phenotypes and to a polymorphism filter that "by definition... removes determinants with incomplete penetrance". Their reframing is the important result: a genomic statement of *non-resistance* was possible for far more isolates than a statement of resistance — 43% of ciprofloxacin and 87% of meropenem isolates in the deduplicated analysis, against "only a few percent" called resistant — so they report a three-state output with an explicit blank, observing that "the asymmetry therefore concerns coverage and not confidence" and that the blank's isolates cluster around the breakpoint, making it "the genomic counterpart of a population the phenotype already recognizes".

The same paper isolates the breakpoint-versus-ECOFF effect cleanly. For meropenem, whose EUCAST resistance breakpoint sits two dilutions above the epidemiological cut-off, re-scoring the identical model against non-wild-type status rather than clinical resistance raised the Brier skill score from 0.145 (0.081-0.201) to 0.439 (0.356-0.530) and the 50-block panel's sensitivity and specificity from 56.5% and 83.2% to 73.8% and 89.1%. Nothing biological changed. The genome predicts the organism's state better than it predicts a committee's threshold on that state, and the 2025 EUCAST subcommittee review reaches the same conclusion from the literature as a whole, finding the evidence strongest where clinical breakpoint and ECOFF coincide (Samuelsen et al., 2026, *Clin. Microbiol. Infect.* 32(7S):S1-S34).

## Learned classifiers learn lineage

The case for machine learning here is that a classifier trained on genotype-phenotype pairs could capture mechanisms no one has curated. The case is sound in principle, and in practice it is dominated by leakage of exactly the kind developed in Ch. 14 — phylogeny-aware cross-validation for AMR classifiers is that chapter's argument applied directly.

Resistance is phylogenetically clustered. Determinants arise once and are inherited, successful resistant lineages expand clonally, and surveillance preferentially sequences the isolates that matter — so a resistance phenotype correlates strongly with clade membership, and every marker fixed in a resistant clade correlates with resistance whether or not it does anything. Any feature set rich enough to identify the lineage can therefore predict the phenotype without encoding a mechanism, and k-mer and unitig features identify lineage near-perfectly, lineage itself being defined as in Ch. 103. A random train/test split then puts near-clonal relatives on both sides, and the measured accuracy is the accuracy of recognising lineages already seen.

Regmi (2026, arXiv:2612.39329) quantifies the leakage over 4,775 MLST-typed isolates from five species: under random splitting an average of 86.8% of test isolates had a close relative in training, and sequence-type splitting only reduced this to 68.0% — single-locus-variant family splitting was needed to reach zero. The performance consequence tracks mechanism exactly as the preceding sections predict. Using acquired resistance genes alone, random-forest balanced accuracy fell from 85.5% to 70.0% for ciprofloxacin and only 91.3% to 88.2% for gentamicin, because gentamicin resistance really is carried by acquired aminoglycoside-modifying enzymes while fluoroquinolone resistance is not. The extreme case is ciprofloxacin in *S. enterica*: 93.1% balanced accuracy and 95.4% ROC AUC under random splitting, 49.8% and 49.9% under family splitting, with none of 63 resistant test isolates recovered — the model had been using acquired genes as lineage tags. Adding *gyrA*/*parC* point mutations, the actual mechanism, restored 81.8%, and point mutations carried 33.2-69.6% of feature importance for ciprofloxacin against 0.9-18.8% for gentamicin.

Yu, Wheeler and Barquist (2025, *PLoS Biol.* 23:e3003539) generalise over 24,000 genomes, five species, 27 antibiotics and 6,740 models, holding out whole clades. Models trained on clade-biased data "exhibited much lower area under the receiver operating characteristic curve (AUC) scores", precision and recall remained extremely biased even when further clades were added to training, and "increasing the training sample size fails to rescue performance" — read by the authors as evidence "that the ML models were conflating indicators of lineage with genuine indicators of AMR". Unitig features behaved like SNPs and accessory genes, supporting their conclusion that "feature engineering alone is unlikely to be sufficient to address the underlying problem of nonindependence of samples". A classifier that performs well under random cross-validation and poorly across lineages is the expected result, not an anomaly; reporting only the former measures memorisation.

The counter-evidence deserves its weight. Aselstyne et al. (2026, bioRxiv 10.64898/2026.06.28.734076), across nine species-antibiotic datasets and 12,741 genomes, confirm that "in all cases, evaluating with phylogeny-aware folds resulted in lower macro F1 scores than random splits" — but against an external clinical dataset the random splits came closer, and the paper states that "phylogeny-aware folds underestimated performance on clinical data". Both findings hold: phylogeny-aware evaluation estimates generalisation to unseen lineages, random evaluation estimates generalisation to a population resembling the training set, and a clinical population dominated by locally circulating lineages is closer to the second. Which estimate is relevant depends on whether the deployment will see novel clades, and in a reference laboratory receiving referrals it will. The same paper records that k-mer length alone "can increase classification F1 scores by over 20 points compared to commonly used k-values", which bounds how much of any reported difference between methods is attributable to the method rather than to a hyperparameter.

Three design responses are defensible. Constrain the hypothesis space so lineage cannot be encoded: Drouin et al. (2019, *Sci. Rep.* 9:4071) fit set covering machines and decision trees over 31-mers (`kover`) across 107 PATRIC datasets spanning 12 species and 56 antibiotics, matching regularised logistic regression and polynomial-kernel SVMs while using "strictly less k-mers than the other algorithms for all datasets" — about 4.6 and 7.0 k-mers for *E. coli* against roughly 3,727 for L1-logistic. A seven-k-mer model cannot memorise a phylogeny, and its rules are inspectable against known mechanisms. Correct for structure explicitly: Lees et al. (2020, *mBio* 11:e01344-20) fit elastic-net regressions over whole-pangenome unitigs in `pyseer` with sequence reweighting and leave-one-strain-out cross-validation, reaching 2-3% false-negative and 11-12% false-positive rates for TB drugs. Or exploit drug specificity: Scheper et al.'s specificity ratio — the odds ratio for one antibiotic over the geometric mean of the odds ratios for the other three, which requires all four tested on the same isolates — separates a lineage marker, which raises apparent resistance to everything, from a mechanism marker, which raises it to one thing. Without that filter, they report, "expanding the catalogue reduced rather than improved predictive performance".

## Running the tools

Presence detection on an assembly, three databases, three conventions:

```bash
# NCBI Reference Gene Catalog: organism flag enables curated point-mutation
# screening and suppresses that organism's intrinsic genes.
amrfinder --nucleotide assembly.fna --protein proteins.faa \
          --gff annotation.gff --annotation_format prokka \
          --organism Escherichia --plus --threads 8 \
          --mutation_all mutations.tsv --output amrfinder.tsv

# CARD via RGI: --include_loose off by default; Perfect and Strict only.
rgi main --input_sequence assembly.fna --output_file rgi_out \
         --input_type contig --clean --num_threads 8 \
         --alignment_tool DIAMOND

# ABRicate over several databases, for the nomenclature comparison.
for db in ncbi card resfinder megares plasmidfinder; do
  abricate --db "$db" --minid 90 --mincov 80 assembly.fna > "abricate.$db.tsv"
done
abricate --summary abricate.*.tsv > abricate.summary.tsv

# ResFinder 4.x: acquired genes plus PointFinder, species-specific.
# --point is a no-op for a species with no PointFinder database.
run_resfinder.py --inputfasta assembly.fna --outputPath resfinder_out \
       --species "escherichia coli" --acquired --point \
       --min_cov 0.60 --threshold 0.90
```

Assembly-free detection matters where a gene sits at a contig boundary or in a repeat that the assembler collapses (Ch. 29-33), and where allele fractions below 1 are informative:

```bash
# ARIBA: local targeted assembly per reference cluster, directly from reads.
ariba getref card card_db && ariba prepareref -f card_db.fa \
      -m card_db.tsv card_prepared
ariba run card_prepared reads_1.fq.gz reads_2.fq.gz ariba_out
ariba summary --preset all ariba_summary ariba_out/report.tsv
```

Organism-specific pipelines bind a curated catalogue to a variant caller (Ch. 38-41):

```bash
# M. tuberculosis against the WHO catalogue as packaged by TB-Profiler.
tb-profiler profile -1 reads_1.fastq.gz -2 reads_2.fastq.gz \
            -p SAMPLE -t 8 --txt --csv
tb-profiler collate --prefix cohort        # one row per sample

# Mykrobe: de Bruijn genotyping from reads, no alignment step.
mykrobe predict --sample SAMPLE --species tb --format json \
        --output SAMPLE.mykrobe.json -i reads_1.fastq.gz reads_2.fastq.gz

# Kleborate v3: KpSC preset, genotypes only, no phenotype prediction.
kleborate -a assemblies/*.fasta -o kleborate_results -p kpsc --trim_headers
```

Tool choice changes the answer. On 6,574 *M. tuberculosis* genomes, TB-Profiler and Mykrobe gave pyrazinamide sensitivities of 59.1% and 34.4%, amikacin specificities of 87.9% and 98.5%, and rifampicin sensitivities of 91.4% and 92.4%, with the authors concluding that "the discrepancies in R/S predictions made by both softwares may not only be due to differences in the catalogs of mutations they embed" but also their genotyping, and that "an important fraction of the catalog of mutations they embed is of limited predictive power" (Mahé et al., 2019, *PeerJ* 7:e6857).

## What a laboratory may report

The regulatory position is narrow and has moved only for tuberculosis. The 2017 EUCAST subcommittee report found the evidence for sequencing-inferred susceptibility "poor or non-existent" for most bacteria and stated that "available published evidence does not currently support use of WGS-inferred susceptibility to guide clinical decision making" in most or all cases, singling out *S. aureus* as best supported and *P. aeruginosa*, *A. baumannii*, *S. pneumoniae*, *N. gonorrhoeae* and *C. difficile* as inadequately evidenced (Ellington et al., 2017, *Clin. Microbiol. Infect.* 23:2). The 2025 update reports significant progress, especially for *M. tuberculosis*, and names the remaining barriers as complex resistance mechanisms, newer agents, the divergence between ECOFF and clinical breakpoints, representative datasets, harmonised bioinformatics, external quality assessment, turnaround time and cost (Samuelsen et al., 2026). No sequencing-based susceptibility test has been cleared as a general replacement for phenotypic testing.

Tuberculosis is the exception, and the exception is specified drug by drug. WHO's 2024 guidance conditionally recommends targeted next-generation sequencing on respiratory samples in place of culture-based phenotypic drug susceptibility testing — for rifampicin, isoniazid, fluoroquinolones, pyrazinamide and ethambutol in bacteriologically confirmed pulmonary disease, and additionally for bedaquiline, linezolid, clofazimine, amikacin and streptomycin in rifampicin-resistant disease. The accompanying pooled estimates show where the recommendation is load-bearing: in the rifampicin-resistant population, sensitivity at or above 95% for isoniazid, levofloxacin, moxifloxacin and ethambutol with specificity at or above 95%, then 90% for pyrazinamide, 87% for amikacin, and 70%, 69% and 68% for clofazimine, linezolid and bedaquiline; certainty of evidence is high for isoniazid, fluoroquinolones and pyrazinamide, low for bedaquiline, linezolid, clofazimine and streptomycin, very low for amikacin. A conditional recommendation at 68% sensitivity means a genotypic bedaquiline-susceptible result does not substitute for a phenotype; its value is that the resistant calls arrive in days rather than weeks.

The principle that falls out of every dataset above is that sequence rules resistance *in* better than it rules it *out*. A detected carbapenemase, an *rpoB* group 1 mutation, a *gyrA* S91F is a positive finding with a mechanism behind it. Absence of such a finding is a statement about the catalogue, the sequencing depth and the assembly, not about the organism. The EUCAST reports express this as sequencing being suited to ruling resistance in; Scheper et al. invert it for *P. aeruginosa* and make the ruling-out report quantitative — bounded against the conventional 3% very-major-error limit, met for meropenem at 1.9% (95% CI 1.4-2.5) among isolates below their 5% probability threshold, approached for ciprofloxacin at 3.6% (2.9-4.5) and missed for tobramycin at 4.2% (3.6-5.0) — and only where local prevalence has been measured, since "the model cannot be transferred between centers without recalibration".

## Failure modes

**Absence of evidence reported as susceptibility.** The most consequential error, because it is silent and because the drugs most likely to be affected are the ones a patient receives after the first-line agents have failed. Only a measured very-major-error rate on a representative population licenses an S report, organism-, drug- and site-specific.

**Assembly fragmentation.** A gene spanning a contig boundary is absent from a presence search and truncated in a function-scoring search, and the repeat structure that breaks the contig — IS elements flanking a resistance module, tandem amplification — is the structure most often carrying the determinant. AMRFinderPlus's authors note that draft assemblies "often will be unable to resolve multiple copies of duplicated genes or genomic regions", and Kleborate's that some reported truncations "may stem from contig breaks in draft assemblies". A reported truncation and a reported absence both need local coverage and contig context attached.

**Copy number and genetic context erased.** A draft assembly collapses tandem repeats and does not say whether a gene is chromosomal or plasmid-borne, or at what plasmid copy number — all of which set expression. Resolving them needs long reads and assembly graphs (Ch. 29-33), and even then the state is unstable under subculture.

**Silenced and non-functional genes.** AMRFinderPlus "would be unable to detect phenomena such as resistance gene silencing", and the *blaZ* frameshifts behind *S. aureus* penicillin major errors are the same phenomenon in reverse.

**Mixed and polyclonal cultures.** A consensus assembly from two strains is neither strain, and mixture is the usual explanation for a genotype carrying a determinant the phenotype does not show. Variant allele fractions carry that signal; collapsing them to a consensus discards it.

**The moving breakpoint.** A catalogue validated against one year's breakpoints is revalidated by a committee vote, not by new sequencing. Predicting MIC rather than category localises the damage to the final interpretive step and makes it recomputable.

**An imperfect reference standard.** Phenotypic testing is itself reproducible only to about a doubling dilution, so discordance is partly measurement error on the label side and measured sensitivity is bounded by it (Ch. 15). Where genotype and phenotype disagree and the genotype names a characterised mechanism, the phenotype is sometimes the error — Hodges et al. found genotypes "more accurate than those generated by phenotypic susceptibility testing" for some *Campylobacter* discordances — and resolving such cases requires repeat testing, not arbitration by the model.

**The gap between in-vitro resistance and clinical failure.** A breakpoint predicts response under an assumed dose at an assumed site in an assumed host. Source control, penetration into the infected compartment, inoculum effect, biofilm and immune status all sit between a correct susceptibility call and a cured patient, and no sequence predicts any of them. A genomic prediction's ceiling is the phenotype it reproduces, and that phenotype was never the outcome.
