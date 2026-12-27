# Chapter 493 - Genomic Data as Identifying Data

- [Uniqueness](#uniqueness)
- [Phenotype prediction and demographic narrowing](#phenotype-prediction-and-demographic-narrowing)
- [Surname inference](#surname-inference)
- [Relative matching](#relative-matching)
- [Genomic data is relational](#genomic-data-is-relational)
- [What follows](#what-follows)

Privacy regimes built for health records assume a separation between an identifier and the data attached to it: strip the name, the address and the record number, and the data becomes anonymous. A genome does not admit that separation. The sequence is the identifier. It is unique to the individual, stable for life, shared in predictable fractions with relatives, and predictive of phenotypes the individual may not know. Each of those properties has been turned into a working re-identification method.

## Uniqueness

The information-theoretic position is settled. A human genome carries on the order of 4–5 million variant sites relative to the reference, and common variants alone exceed the entropy needed to single out one person among 10 billion. Lin, Owen and Altman (*Science* 2004, 305:183) put the practical figure at roughly 75 independent SNPs for unique identification, and later work using common array markers lowered it further; a forensic 20-locus STR panel is sufficient for identity matching in operational practice. Any dataset that releases variant-level data releases an identifier, whatever its metadata says.

The forensic consequence is that genomic data can always be *matched* against another sample. The research consequence is that de-identification in the HIPAA Safe Harbor sense — removing eighteen enumerated identifier types — does nothing to genomic data, because the sequence itself is not one of the eighteen. HIPAA's alternative Expert Determination route can in principle reach the right conclusion, but the standard it sets ("very small" risk) has no agreed quantitative threshold for genomes.

## Phenotype prediction and demographic narrowing

Variants predict visible traits. Sex is read directly, biogeographic ancestry from a few thousand markers at high confidence, and eye, hair and skin pigmentation with usable accuracy from small panels — the basis of forensic DNA phenotyping systems in operational use. Height and facial morphology prediction are weak at the individual level, and the claim that a face can be reconstructed from a genome does not survive scrutiny; the useful attack is narrowing rather than reconstruction.

Narrowing composes multiplicatively, and that composition is where re-identification actually happens. A genome yields ancestry, sex and relatedness; a leaked or inferred phenotype yields age bracket or a disease; a public record yields geography. Each attribute divides the candidate set, and three or four attributes are typically enough to reach a single person in a population of millions. Re-identification by phenotypic prediction has been evaluated directly against anonymized genomes using polygenic predictors, with the result that the attack works when the adversary already holds a plausible candidate's traits — that is, as a verification attack rather than a search attack (bioRxiv 10.64898/2026.06.10.731306).

## Surname inference

Y-chromosome haplotypes and patrilineal surnames are correlated in populations where surnames descend through the male line, and recreational genetic genealogy databases publish exactly that correlation. Gymrek et al. (*Science* 2013, 339:321–324) profiled Y-STRs from public genomes, queried Ysearch and SMGF — together about 135,000 records covering about 39,000 unique surnames — and recovered surnames for about 12% of U.S. Caucasian males (SD 2%), rising to about 18% if a higher false-recovery rate is tolerated. Combined with age and state of residence, this fully identified five CEU individuals across three pedigrees and, by the authors' count, breached the privacy of nearly 50 individuals in total, because identifying one member of a pedigree identifies the relatives whose genomes were deposited alongside.

The structural lesson is that the attack used no non-public resource. The genomes were released for research under consent that promised de-identification; the genealogy databases were built by hobbyists; the demographic metadata came from the research dataset's own public description. The vulnerability was created by the conjunction, and no party to it could have seen it alone.

## Relative matching

The strongest practical attack does not require the target to have been sequenced at all. Direct-to-consumer databases support identity-by-descent matching, which detects shared genomic segments with relatives out to third and fourth cousins. Because an individual has very many distant cousins, a database covering a small fraction of a population provides a match for almost everyone in it.

Erlich et al. (*Science* 2018, 362:690–694) quantified this. Against a database of 1.28 million direct-to-consumer-tested individuals, 15% of searches returned a top match sharing at least 300 cM, roughly second-cousin level, and the model projects that about 60% of searches for individuals of European descent return a third-cousin-or-closer match. A database covering about 2% of a target population suffices to give nearly anyone a third-cousin match; at roughly 3 million U.S. individuals of European descent, over 99% would have at least one third-cousin match and over 65% at least one second-cousin match.

A third-cousin match is not an identification — it leaves a candidate set averaging about 850 people — but demographic filtering closes it fast. Restricting to within 160 km removes 57% of candidates on average; an age window of ±5 years removes 91% of the remainder; inferring sex halves what is left, reaching about 16–17 individuals. A single-year birth year with geography and sex reduces the pool to one or two. This is the method used in long-range forensic genealogy since 2018, and it is the clearest demonstration that genomic privacy is not an individual property: a person who never took a test is exposed by the testing decisions of relatives they may never have met.

```python
import numpy as np

def expected_relatives_in_database(coverage, population, relation="third_cousin"):
    """Expected number of matchable relatives given database coverage.
    Counts are the standard pedigree expectations for a Western demography;
    they vary strongly with family size and should be set per population."""
    counts = {"first_cousin": 5, "second_cousin": 28, "third_cousin": 175,
              "fourth_cousin": 1_200}
    n_rel = counts[relation]
    p_any = 1.0 - (1.0 - coverage) ** n_rel
    return {"expected_matches": n_rel * coverage, "p_at_least_one": p_any}

def candidates_after_filtering(initial, radius_km_removes=0.57,
                               age_window_removes=0.91, sex_removes=0.5):
    """Sequential demographic narrowing of an IBD candidate set.
    Each factor is the fraction of the *current* set eliminated."""
    n = initial
    for frac in (radius_km_removes, age_window_removes, sex_removes):
        n *= (1.0 - frac)
    return n

def ibd_total_shared_cM(segments_cM, min_segment=7.0):
    """Total shared cM over segments above the detection floor. The 7 cM floor
    is the usual threshold at which false IBD from population background
    becomes comparable to true recent sharing; raising it loses true distant
    relatives, lowering it fills the match list with noise."""
    seg = np.asarray(segments_cM, dtype=float)
    kept = seg[seg >= min_segment]
    return float(kept.sum()), int(kept.size)
```

## Genomic data is relational

Three properties distinguish genomic data from other sensitive data and defeat the standard consent model.

**It implicates relatives who did not consent.** A pathogenic variant disclosed by one sibling is disclosed for the other with probability one half; a mitochondrial or Y haplotype is disclosed for an entire lineage. Consent is obtained from individuals and the data is not individual.

**It does not expire.** A genome released in 2010 under a privacy analysis valid in 2010 is still the same genome, and every subsequent advance in prediction, every new reference panel and every growth in a consumer database retroactively increases what that release discloses. The Gymrek and Erlich attacks both worked on data released years earlier under de-identification promises that were accurate when made. Any risk assessment for a genomic release is a statement about today's adversary only.

**It predicts what the subject does not know.** A release can disclose a disease risk, a non-paternity, or an ancestry the subject was unaware of, which makes informed consent partly incoherent: the subject cannot be informed of what the data will later be shown to reveal about them.

## What follows

Since the data cannot be de-identified, protection has to come from controlling computation rather than from sanitizing data. Four strategies follow, and the next five chapters cover them: restrict what aggregate statistics are released and measure what those still leak (Ch. 494); add calibrated noise with a formal guarantee (Ch. 495); compute on data nobody can read (Ch. 496); or move the computation to the data and never release the individual records at all (Ch. 497). Synthetic data (Ch. 498) is a fifth strategy whose guarantees must be measured rather than assumed, since generative models trained on genomes memorize them.

Access control remains the dominant practical mechanism — dbGaP, the European Genome-phenome Archive and UK Biobank all operate on data access committees and binding use agreements — and it is better described as a legal control than a technical one. It constrains authorized users and does nothing against an adversary who obtains the data, which is the correct division of labour only if the legal deterrent holds. The technical measures in the following chapters are what remains when it does not.
