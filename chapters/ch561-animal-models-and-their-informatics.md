# Chapter 561 - Animal Models and Their Informatics

- [What a model is for](#what-a-model-is-for)
- [Choosing a species](#choosing-a-species)
- [Humanized and transgenic models](#humanized-and-transgenic-models)
- [Systematic phenotyping at scale](#systematic-phenotyping-at-scale)
  - [Statistical practice in a phenotyping pipeline](#statistical-practice-in-a-phenotyping-pipeline)
- [Phenotype ontologies and cross-species matching](#phenotype-ontologies-and-cross-species-matching)
- [Reproducibility and reporting](#reproducibility-and-reporting)
- [Why translation fails](#why-translation-fails)
- [Using models in an engineering programme](#using-models-in-an-engineering-programme)

An animal model is an instrument for inference about a system that cannot be measured directly, usually a human one. Its value is entirely a function of how the inference is drawn, and the informatics around it — standardized phenotyping protocols, phenotype ontologies, cross-species similarity scoring, and reporting standards — exists to make that inference auditable rather than anecdotal. For a genetic engineering programme, models serve two distinct purposes that are frequently conflated: establishing what a gene does, and predicting what an intervention will do in another species. The first is well served by current practice; the second is where the field's failures are concentrated.

## What a model is for

Three kinds of validity are distinguished, and a model can have any one without the others.

**Construct validity.** The model reproduces the causal mechanism — the same gene, the same lesion, the same molecular pathology. A knock-in of a human pathogenic variant into its mouse ortholog has construct validity by design.

**Face validity.** The model reproduces the observable features of the condition. An induced-seizure model has face validity for epilepsy without sharing any mechanism with a genetic epilepsy.

**Predictive validity.** Interventions that work in the model work in the target, and those that fail, fail. This is the only form that licenses the inference most programmes actually want, it is the hardest to establish, and it can be assessed only retrospectively against interventions whose outcome in the target is already known.

A fourth consideration is specific to engineering: whether the model is informative about the *modification* rather than about the condition. A mouse carrying a human variant tells you what that variant does on a mouse genetic background with mouse physiology, which bears on mechanism directly and on human phenotype only through an inference whose strength varies by pathway.

## Choosing a species

Species choice is a joint optimization over biological similarity, experimental access, cost, time and ethics, and the first two trade off against each other systematically.

- **Mouse** dominates for genetic work: the deepest toolkit, inbred and recombinant inbred panels, embryonic stem cell and zygote editing, and a community-wide phenotyping infrastructure. Its limits are physiological — body size and surface-to-volume ratio, lifespan, immune repertoire, lipoprotein metabolism, cortical organization — and these limits are the reason specific disease areas translate badly.
- **Rat** is preferred where physiology or behaviour matters more than genetic manipulation: cardiovascular work, pharmacokinetics, surgical models, more complex learning tasks. Genetic tools are now adequate though still behind the mouse.
- **Zebrafish** offers scale: hundreds of embryos per clutch, optical transparency, and tractability for forward genetic screens and small-molecule screens at a throughput no mammal supports. Two whole-genome duplications in the teleost lineage mean many human genes have two paralogs with partitioned function, which complicates loss-of-function interpretation.
- ***Drosophila*** and ***C. elegans*** support whole-genome screens, rapid generation time and exhaustive genetic dissection, with the conserved core of cell biology and signalling intact and the organ systems absent.
- **Pig** matches human organ size, cardiovascular physiology, skin and gastrointestinal anatomy closely enough for device testing, surgical modelling and xenotransplantation, at high cost and with a long generation interval.
- **Non-human primate** is closest for neuroscience, reproductive biology and immunology, and carries the strongest ethical constraints, longest timelines and smallest achievable sample sizes.

The comparative-physiology constraints on transferring a quantitative model between species of different size are covered elsewhere (Ch. 555), as is the species-specific availability of genetic access for circuit work (Ch. 557).

## Humanized and transgenic models

"Humanized" covers several distinct constructions with different inferential properties.

**Gene replacement.** The mouse gene is replaced by its human ortholog, so the human protein is expressed under mouse regulation, or the human locus including regulatory sequence is inserted. The first tests the protein; the second tests protein and regulation together. Where the question concerns a human-specific drug binding site or a human-specific splice isoform, this is the appropriate construction, and it does not address differences in the pathway the protein acts in.

**Variant knock-in.** A specific human pathogenic variant is introduced into the mouse ortholog at the corresponding residue. This has the cleanest construct validity available and depends on the residue being conserved and on the surrounding protein context behaving equivalently.

**Tissue or system humanization.** Immunodeficient mice are reconstituted with human haematopoietic stem cells, or human hepatocytes repopulate a mouse liver. These support work on human-tropic pathogens and human drug metabolism that is otherwise impossible. The reconstituted system is incomplete: human immune reconstitution in mice yields deficient lymphoid architecture and impaired class switching, so conclusions about immune function must be bounded by what was actually reconstituted.

**Xenografts.** Human tumour or tissue is implanted. The graft is human; its vasculature, stroma and immune context are the host's, which is exactly where many therapeutic mechanisms act.

The common error is to treat humanization as removing a species difference rather than replacing one species difference with a smaller and differently shaped one. The useful discipline is to state which component has been humanized and which inference that licenses.

## Systematic phenotyping at scale

Hypothesis-driven phenotyping measures what the investigator expects to be affected, and therefore cannot discover what they did not expect, nor support comparison across genes. Systematic phenotyping applies the same broad battery to every line.

The International Mouse Phenotyping Consortium is the reference implementation: founded in 2011, spanning 21 institutes in 15 countries, knocking out and phenotyping protein-coding genes on a single inbred background, C57BL/6N, under standardized and harmonized protocols covering sixteen categories from anatomy through clinical chemistry to ageing. Its 2025 release holds more than 100 million data points from 9,277 genes across 9,994 independently established lines, with 113,803 significant phenotype calls — 51,190 at embryonic stages, 57,918 in early adults under sixteen weeks, and 4,695 in mid and late adults (Wilson et al., bioRxiv preprint 10.1101/2025.10.09.681205).

Four features of that design are what make the data usable, and all four are costly.

**One background.** A single inbred strain removes genetic background as a confounder between lines, at the cost of restricting every conclusion to that background. Modifier effects are real and large, and a phenotype absent on C57BL/6N can be present on another strain.

**One protocol.** Harmonized standard operating procedures make measurements comparable across centres and years. They also fix what is measurable: the consortium's own analysis of why mouse models fail to mimic human disease lists absence of assays for certain phenotypes first.

**Essentiality as a first-class result.** Gene essentiality is the primary factor determining whether a null allele can be generated at all, established over 3,313 new engineered lines (Elrick et al., *Sci. Rep.* 2024). Viability data across the programme support binning genes into cellular lethal, developmentally lethal, subviable, viable with phenotype, and viable with no phenotype, and these categories align with human disease-gene classifications (Cacheiro et al., *Nat. Commun.* 2020). For an engineering programme this is the directly actionable output: it predicts which genes can be knocked out in an animal at all.

**Sex as a factor throughout.** Sexual dimorphism is assessed for every phenotype rather than assumed absent, following the finding that dimorphism is prevalent across mammalian phenotypic traits (Karp et al., *Nat. Commun.* 2017). The skewed distribution of significant calls across life stages above is also informative in itself: late-adult phenotyping is expensive, so a phenotype that appears only with age is systematically under-ascertained.

### Statistical practice in a phenotyping pipeline

High-throughput phenotyping generates its own statistical problems: control animals accumulate continuously rather than being matched to each line, measurements are taken in batches with assay drift, and thousands of gene-by-parameter tests are performed.

```python
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


def phenotype_test(df: pd.DataFrame, parameter: str, min_mutants: int = 6):
    """Mixed model for one continuous parameter in a phenotyping pipeline.

    df columns: value, genotype ('control'/'mutant'), sex, batch (assay date),
    body_weight, age_days.

    Three design facts drive the model:
    - Controls are not matched per line but accumulated across the pipeline, so
      batch must be a random effect; treating it as fixed consumes a degree of
      freedom per assay date and treating it as absent inflates significance.
    - The genotype-by-sex interaction is fitted rather than assumed away,
      because sexual dimorphism is prevalent; where it is significant, the
      sex-specific effects are the result and the pooled effect is misleading.
    - Body weight is a covariate for most organ and physiology measures, and
      including it changes what is being asked: whether the organ is small, or
      small for the animal. Both are legitimate; only one can be reported as
      the finding.
    """
    d = df.dropna(subset=[ "value", "genotype", "sex", "batch"]).copy()
    if (d.genotype == "mutant").sum() < min_mutants:
        return {"parameter": parameter, "status": "insufficient_n"}
    full = smf.mixedlm("value ~ genotype * sex + body_weight + age_days",
                       d, groups=d["batch"]).fit(reml=False)
    additive = smf.mixedlm("value ~ genotype + sex + body_weight + age_days",
                           d, groups=d["batch"]).fit(reml=False)
    lr = 2.0 * (full.llf - additive.llf)
    from scipy.stats import chi2
    p_interaction = float(chi2.sf(lr, df=1))
    model = full if p_interaction < 0.05 else additive
    terms = [t for t in model.params.index if t.startswith("genotype")]
    return {
        "parameter": parameter,
        "sexually_dimorphic": p_interaction < 0.05,
        "effects": {t: float(model.params[t]) for t in terms},
        "p_values": {t: float(model.pvalues[t]) for t in terms},
        "n_mutant": int((d.genotype == "mutant").sum()),
        "n_control": int((d.genotype == "control").sum()),
    }


def pipeline_fdr(results, alpha: float = 0.0001):
    """Control the false discovery rate across a whole phenotyping pipeline.

    A broad battery performs thousands of tests per line and hundreds of
    thousands across a programme, so an uncorrected 0.05 threshold produces
    mostly false calls. Large consortia use a fixed stringent threshold instead
    of per-line correction, because per-line correction makes a line's
    significance depend on how many parameters happened to be run on it.
    """
    flat = [(r["parameter"], t, p)
            for r in results if "p_values" in r
            for t, p in r["p_values"].items()]
    if not flat:
        return []
    pvals = [p for *_, p in flat]
    reject, q, *_ = multipletests(pvals, alpha=alpha, method="fdr_bh")
    return [{"parameter": f, "term": t, "p": p, "q": float(qi), "called": bool(rj)}
            for (f, t, p), qi, rj in zip(flat, q, reject)]
```

## Phenotype ontologies and cross-species matching

Comparing a mouse phenotype to a human one requires that both be expressed in a controlled vocabulary. The Mammalian Phenotype ontology annotates mouse observations, the Human Phenotype Ontology annotates clinical features, and cross-species inference requires mappings between them, which the Monarch Initiative and the uPheno effort maintain.

The matching algorithm in production use scores every pairwise combination of mouse knockout and human single-gene disorder for phenotypic similarity (PhenoDigm; Smedley et al., *Database* 2013). The components are standard in ontology semantic similarity: a term's information content is derived from its frequency of annotation, so a specific term carries more evidence of a match than a general one, and two terms' similarity is the information content of their most informative common ancestor.

```python
import numpy as np
from collections import defaultdict


def information_content(annotations, ancestors):
    """Information content per ontology term from annotation frequency.

    annotations: dict entity -> set of directly annotated term ids.
    ancestors: dict term -> set of its ancestor terms, inclusive of itself.

    Propagating each annotation up the hierarchy before counting is what makes
    a general term frequent and therefore uninformative. Using raw direct counts
    instead gives a rare general term spuriously high information content.
    """
    counts = defaultdict(int)
    for terms in annotations.values():
        closure = set()
        for t in terms:
            closure |= ancestors.get(t, {t})
        for t in closure:
            counts[t] += 1
    n = max(len(annotations), 1)
    return {t: -np.log(c / n) for t, c in counts.items() if c > 0}


def pair_similarity(t1, t2, ic, ancestors):
    """Resnik similarity: information content of the most informative common ancestor.

    Two terms sharing only the ontology root score zero, which is the behaviour
    wanted: 'abnormal eye morphology' and 'abnormal cardiac output' should not
    be scored as similar because both are phenotypic abnormalities.
    """
    common = ancestors.get(t1, {t1}) & ancestors.get(t2, {t2})
    return max((ic.get(a, 0.0) for a in common), default=0.0)


def phenodigm_score(model_terms, disease_terms, ic, ancestors):
    """Best-match average similarity between a model and a disease profile.

    For each disease term, take its best match among the model's terms, and
    vice versa; average the two directions. The asymmetry matters: a model with
    a single matching phenotype scores well in one direction and badly in the
    other, and averaging penalizes partial models correctly.

    The returned score is unnormalized. Published scores are expressed relative
    to the self-comparison of the disease profile, so that a perfect match is
    100 regardless of how many terms the disease carries.
    """
    m, d = list(model_terms), list(disease_terms)
    if not m or not d:
        return 0.0
    sim = np.array([[pair_similarity(a, b, ic, ancestors) for b in d] for a in m])
    forward = sim.max(axis=1).mean()
    reverse = sim.max(axis=0).mean()
    self_sim = np.array([[pair_similarity(a, b, ic, ancestors) for b in d]
                         for a in d]).max(axis=1).mean()
    raw = 0.5 * (forward + reverse)
    return 100.0 * raw / self_sim if self_sim > 0 else 0.0
```

In the 2025 release, 2,938 mouse models corresponded to one-to-one orthologs of genes with known Mendelian disease associations; after restricting to cases with both mouse phenotype annotations and human phenotype terms, 2,581 genes were scored, and 1,435 models were identified as recapitulating some of the human disease phenotypes (Wilson et al., bioRxiv preprint 10.1101/2025.10.09.681205). Roughly half of the orthologous pairs that could be scored produced a match — which is the single most useful calibration figure available for how often a construct-valid mouse model reproduces the human phenotype. The consortium's own list of why the rest fail is: assays absent for certain phenotypes, disease pleiotropy and severity, physiological and gene-regulatory differences between the species, and differences in viability and zygosity between the mouse and human genotypes.

## Reproducibility and reporting

Two distinct problems are often merged under "reproducibility".

**Reporting.** Published animal experiments frequently omit the information needed to assess or repeat them: randomization, blinding, sample size determination, exclusion criteria, and the experimental unit. The ARRIVE guidelines, revised as ARRIVE 2.0 with a prioritized Essential 10, specify the minimum (Percie du Sert et al., *PLoS Biol.* 2020). The Essential 10 are a checklist of what to report, not of what to do, and compliance with them does not make a design sound.

**Generalizability.** The standard response to variability is standardization — one strain, one supplier, one age, one protocol — which reduces within-experiment variance and, by the same mechanism, produces results specific to those conditions. A standardized experiment can be highly reproducible within a laboratory and not replicate elsewhere, which is the standardization fallacy. The alternative, systematic heterogenization, deliberately varies nuisance factors within an experiment so that the estimated effect is an average over conditions rather than a point measurement at one.

```python
import numpy as np
import itertools


def heterogenized_design(n_per_group: int, nuisance_levels: dict,
                         groups=("control", "mutant"), seed: int = 0):
    """Allocate animals across blocks defined by deliberately varied factors.

    nuisance_levels: e.g. {"batch": [1, 2, 3], "cage_rack": ["A", "B"],
                           "time_of_day": ["am", "pm"]}

    Every treatment group appears in every block, so the treatment contrast is
    estimated within blocks and the nuisance variation enters the standard error
    rather than the estimate. The cost is lower power for the same n; the gain is
    that the estimate is an average over conditions, which is what the
    conclusion will be generalized to anyway.
    """
    rng = np.random.default_rng(seed)
    keys = list(nuisance_levels)
    blocks = list(itertools.product(*(nuisance_levels[k] for k in keys)))
    per_block = max(1, n_per_group // len(blocks))
    rows = []
    for block in blocks:
        for g in groups:
            for _ in range(per_block):
                rows.append({**dict(zip(keys, block)), "group": g,
                             "animal": int(rng.integers(1e9))})
    return rows, {"n_blocks": len(blocks), "per_group_per_block": per_block,
                  "total": len(rows)}


def experimental_unit_check(rows, unit_key="cage", treatment_key="group"):
    """Flag treatment assigned at a level above the animal.

    If every animal in a cage receives the same treatment, the cage is the
    experimental unit and analysing animals as independent replicates inflates
    the effective sample size - the most common and least reported source of
    false positives in animal work, because it is invisible in the results.
    """
    by_unit = {}
    for r in rows:
        by_unit.setdefault(r.get(unit_key), set()).add(r[treatment_key])
    confounded = [u for u, t in by_unit.items() if len(t) == 1]
    return {"n_units": len(by_unit), "single_treatment_units": len(confounded),
            "pseudoreplication_risk": len(confounded) == len(by_unit)}
```

Beyond design, three practices do most of the work: randomizing allocation to treatment, blinding outcome assessment, and pre-specifying the primary outcome and the exclusion rule. Their absence is associated with larger reported effect sizes across the published animal literature, which is the empirical reason to treat them as requirements rather than refinements.

## Why translation fails

Failure to translate from animal to human has several causes that call for different responses, and distinguishing them is the only way to improve the next programme.

**The model lacked predictive validity for that question.** The mechanism differed, the endpoint measured something else, or the species lacks the relevant physiology. This is a species-selection failure and is partly foreseeable.

**The experiment was underpowered or biased.** Small samples with flexible analysis produce inflated effect estimates that do not survive a larger trial, independent of whether the biology transfers. This is a design failure and is wholly foreseeable.

**The dose or exposure did not correspond.** An effect demonstrated at an exposure unachievable in humans is not evidence about humans. Allometric dose scaling by a fixed power of body mass is unreliable where elimination is enzymatic, and physiologically based pharmacokinetic modelling is the appropriate replacement (Ch. 555).

**Genetic and environmental uniformity.** An effect measured in one inbred strain, in a specific-pathogen-free facility, on one diet, is an effect under those conditions. Human populations are genetically and environmentally heterogeneous, and effects that depend on background or microbiota will not average to the inbred result.

**The human condition is not the modelled condition.** Many diseases are defined syndromically and comprise heterogeneous mechanisms, so a model with excellent construct validity for one mechanism predicts outcome only in the patient subset sharing it.

The retrospective literature on animal-to-human concordance is itself limited by publication bias and by inconsistent definitions of concordance, so broad numerical claims about what fraction of animal findings translate should be treated with the same scepticism as the findings they summarize. The defensible statements are the mechanistic ones above, and the IMPC figure for how often a construct-valid mouse model reproduces a human phenotype at all.

## Using models in an engineering programme

Four practices follow for work whose purpose is to design an intervention rather than to characterize a gene.

**State the inference before choosing the model.** "Does this edit disrupt the pathway" and "will this edit be safe in the target species" require different models, and the second frequently requires the target species itself.

**Use the essentiality catalogue first.** Whether a gene can be knocked out in a live animal, and at what stage loss becomes lethal, is already known for a large fraction of mouse protein-coding genes. Consulting that before designing a knockout programme is cheaper than discovering it.

**Phenotype broadly, not only where the effect is expected.** An edit intended to change one trait is tested against a battery, because the off-target phenotype is by definition the one not predicted. Systematic phenotyping infrastructure exists for exactly this and is under-used outside consortium work.

**Treat the model's own modification as a result.** A transgenic or humanized line differs from wild type in more than the intended way: integration site effects, passenger alleles from the donor strain flanking the targeted locus, and copy number. Characterizing those is part of characterizing the model, and the passenger-allele problem in particular has generated a long record of phenotypes attributed to a targeted gene that belonged to linked variants from the embryonic stem cell strain.
