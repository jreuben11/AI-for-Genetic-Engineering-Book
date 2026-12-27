# Chapter 86 - MAG Quality and the Recovered Genome

- [Why single-copy genes estimate completeness](#why-single-copy-genes-estimate-completeness)
- [What the proxy cannot see](#what-the-proxy-cannot-see)
- [CheckM2: learning the estimator instead of selecting a marker set](#checkm2-learning-the-estimator-instead-of-selecting-a-marker-set)
- [Strain heterogeneity, and the chimera that no metric sees](#strain-heterogeneity-and-the-chimera-that-no-metric-sees)
- [An orthogonal estimator: taxonomic consistency across contigs](#an-orthogonal-estimator-taxonomic-consistency-across-contigs)
- [MIMAG, and the requirement short reads cannot meet](#mimag-and-the-requirement-short-reads-cannot-meet)
- [Long reads, circular contigs, and what circularity proves](#long-reads-circular-contigs-and-what-circularity-proves)
- [Hi-C as physical evidence of co-genomicity](#hi-c-as-physical-evidence-of-co-genomicity)
- [What a MAG cannot support](#what-a-mag-cannot-support)
- [Reporting](#reporting)

A metagenome-assembled genome is a set of contigs that a binner grouped together (Ch. 85), annotated with two numbers: completeness and contamination. Neither number is measured. Both are estimated from a few hundred marker genes standing proxy for a genome of several thousand, and the estimator has a determinate failure mode for every category of genome that matters most: reduced symbiont genomes, lineages with no cultured relative, and populations containing more than one strain. The object is a hypothesis about a genome, assembled from a population, and the quality metrics are hypotheses about the hypothesis.

## Why single-copy genes estimate completeness

A gene that occurs exactly once in essentially every member of a clade is a usable ruler. If the ruler has 104 graduations and 83 of them are present in a bin, the bin plausibly holds 80% of that genome; if 12 of them appear twice, something foreign is plausibly mixed in. The argument needs two assumptions: that the gene set is universally single-copy within the lineage, and that marker loss is representative of genome-wide loss. The first is empirically checkable. The second is false in a specific direction, and that direction is the main reason MAG quality figures are read wrongly.

CheckM makes the first assumption operational (Parks et al., *Genome Res.* 2015, 25:1043). It places a bin in a reference tree built from 5,656 trusted genomes using 43 phylogenetically informative marker genes concatenated into a 6,988-column alignment, then selects the marker set computed for the most specific internal node that contains the bin. A gene qualifies as a lineage-specific marker if it occurs exactly once in more than 97% of the genomes within that lineage. The domain-level sets are small: 104 markers for Bacteria, 150 for Archaea.

The second refinement is collocation. Two markers are treated as collocated if they occur within 5 kbp of each other in more than 95% of genomes in the lineage, and collocated pairs sharing a gene are merged transitively into one set — if A-B and B-C are collocated, the set is {A,B,C}. The 104 bacterial markers condense into 58 sets, the 150 archaeal markers into 108. Collocation matters because contig-level assembly loss is spatially correlated: a missing contig removes a run of adjacent genes, not a random sample of genes. Scoring by set rather than by gene stops one lost contig from counting as several independent losses.

With `M` the marker sets, `s` a set, and `G` the marker genes observed in the bin:

```text
completeness   = (1/|M|) * sum_{s in M} |s ∩ G| / |s|
contamination  = (1/|M|) * sum_{s in M} (sum_{g in s} C_g) / |s|,   C_g = max(N_g - 1, 0)
```

where `N_g` counts the copies of gene `g` in the bin. Contamination counts surplus copies, so a bin holding two complete genomes of the same lineage scores roughly 100% complete and 100% contaminated, while a bin holding one genome plus a 10% fragment of another scores about 10% contaminated. The metric is a duplication rate, not a foreign-DNA fraction, and the two diverge whenever the contaminant is a near-relative with diverged markers or a lineage whose markers are not in the selected set at all.

## What the proxy cannot see

The markers are, by construction, the most conserved and most universally retained genes in the lineage: ribosomal proteins, tRNA synthetases, core replication and transcription machinery. These are precisely the genes least likely to be missing from an assembly, because they are highly expressed, high-coverage and compositionally typical. The accessory genome — mobile elements, prophages, biosynthetic clusters, secretion systems, plasmid-borne cargo, recently acquired islands — contains no markers. A MAG that recovered the entire core and none of the accessory genome scores 100% complete. The number answers "did the ruler survive", not "did the genome survive", and the two questions come apart exactly where biological interest usually lies.

The corollary for engineering is direct: a 99%-complete MAG is not evidence that a given biosynthetic cluster, resistance determinant or defence system is absent from the organism. Absence of a gene from a MAG is close to uninformative unless the MAG is circularised.

## CheckM2: learning the estimator instead of selecting a marker set

The lineage-specific design fails where lineages have no references. Candidate Phyla Radiation (Patescibacteria) and DPANN archaea have genomes often under 1 Mb that have lost large parts of what the reference tree treats as core. Selecting a marker set for them means selecting a set calibrated on relatives that retain genes they never had, so completeness is systematically underestimated, and the error is not small: for Iainarchaeota, Nanohaloarchaeota, Dependentiae, Bipolaricaulota and Patescibacteria, mean absolute completeness error on high-quality RefSeq r202 simulations was 26.3 ± 10.7% for CheckM against 3.7 ± 3.1% for CheckM2, with only a single reference genome per lineage present in CheckM2's training set (Chklovski et al., 2022, bioRxiv 2022.07.11.499243; published in *Nat. Methods* 2023). On circular novel MAGs from Patescibacteria, Dependentiae and Iainarchaeota the corresponding figures were 19.7 ± 12.1% against 6.4 ± 4.5%.

CheckM2 abandons marker-set selection for supervised regression on annotation features. Each genome is described by its length, CDS count, total amino-acid length, per-amino-acid counts, and KEGG KO annotations obtained by searching Prodigal-predicted proteins against UniRef100 with DIAMOND blastp, filtered at 80% query and subject coverage, E-value 1e-05 and 30% identity, top hit retained. The general model adds KEGG pathway, module and category completeness fractions.

Training labels come from simulation rather than from ground truth, which is the structural point. RefSeq r89 complete and chromosome-level genomes were dereplicated at 99% ANI to 4,978 bacterial and 322 archaeal genomes; predicted proteins were randomly sampled to construct roughly 700,000 synthetic MAGs spanning 5-100% completeness and 0-35% self-contamination, split 75/25 into training and validation. Eleven learning methods were compared; gradient-boosted trees (LightGBM regression, 450 iterations) and a neural network (three 1D convolutional layers, batch normalisation, a dense layer, sigmoid output for completeness and linear for contamination) performed best. Contamination is predicted by the gradient-boosted model alone. Two completeness models are kept: a general model for novel and more complete genomes, a specific model for genomes closer to the reference set and for less complete genomes, with the choice made from a cosine similarity on the neural network's input vector and a novelty ratio defined as general-model completeness divided by the squared cosine similarity. Genomes whose mean predicted completeness falls below 50% always go to the specific model.

Random protein subsampling is not how genomes lose DNA. Real incompleteness is contiguous and coverage-correlated; simulated incompleteness is uniform over the proteome. That mismatch is why CheckM2's accuracy on reduced-genome lineages is better read as "the model learned that short genomes with few KOs can still be complete" than as "the model learned assembly loss". The inherited risk is the familiar one: training genomes and evaluation genomes are drawn from the same public assemblies, and completeness regression on KO-annotation features can be partly memorisation of which annotation profiles belong to which clades (Ch. 14). Both estimators are also conditional on gene calling succeeding; a bin of highly fragmented contigs loses markers to truncation rather than to absence (Ch. 87).

```python
import numpy as np

# CheckM-style estimator over a marker-gene copy-number table.
# marker_sets: collocated sets of marker gene ids (CheckM merges collocated pairs transitively).
marker_sets = [
    ("rpsJ", "rplC", "rplD", "rplW"),   # S10-spc-alpha operon fragment
    ("rplB", "rpsS", "rplV", "rpsC"),
    ("gyrA",),
    ("recA",),
    ("tsf", "rpsB"),
]
# copies[gene] = number of hits for that marker in the bin
copies = {"rpsJ": 1, "rplC": 1, "rplD": 2, "rplW": 1,
          "rplB": 2, "rpsS": 2, "rplV": 1, "rpsC": 0,
          "gyrA": 1, "recA": 2, "tsf": 1, "rpsB": 0}


def completeness_contamination(marker_sets, copies):
    comp = np.zeros(len(marker_sets))
    cont = np.zeros(len(marker_sets))
    for i, s in enumerate(marker_sets):
        present = sum(1 for g in s if copies.get(g, 0) >= 1)
        surplus = sum(max(copies.get(g, 0) - 1, 0) for g in s)
        comp[i] = present / len(s)
        cont[i] = surplus / len(s)
    return 100.0 * comp.mean(), 100.0 * cont.mean()


def strain_heterogeneity(aai_by_gene, t=0.9):
    """Fraction of multi-copy marker pairs whose amino-acid identity exceeds t.

    aai_by_gene maps a marker gene to the pairwise AAI of its duplicate hits.
    CheckM's default threshold is 0.9; pairs above it are read as two strains of
    one species rather than two species.
    """
    above = total = 0
    for pairs in aai_by_gene.values():
        for aai in pairs:
            total += 1
            above += int(aai > t)
    return 100.0 * above / total if total else 0.0


aai_by_gene = {"rplD": [0.985], "rplB": [0.991], "rpsS": [0.978], "recA": [0.624]}

comp, cont = completeness_contamination(marker_sets, copies)
het = strain_heterogeneity(aai_by_gene)
print(f"completeness {comp:.1f}%  contamination {cont:.1f}%  strain heterogeneity {het:.1f}%")
# completeness 85.0%  contamination 35.0%  strain heterogeneity 75.0%
```

The example is the interesting case rather than the clean one: 35% contamination with 75% strain heterogeneity. Three of the four duplicated markers are near-identical between copies and one is not. A pipeline that discards bins above a contamination threshold throws this bin away; a pipeline that reads the heterogeneity index keeps it and reports a population, not a genome.

## Strain heterogeneity, and the chimera that no metric sees

Duplicated markers have two explanations. Two species were binned together, or one species was sequenced from a population containing two strains, each contributing its own copy of every gene. CheckM separates them with the strain heterogeneity index: the fraction of multi-copy marker gene pairs whose amino-acid identity exceeds a threshold, default 0.9. High heterogeneity means the duplicates are near-identical, so the extra copies are conspecific, and the bin is better described as a species-level population bin than as contaminated.

The index resolves the visible half of the problem and leaves the dangerous half untouched. Consider a population of two strains at 70:30 abundance differing by a few percent nucleotide identity and by presence/absence of several accessory regions. The assembler will usually collapse the shared backbone into a single consensus contig set following the majority haplotype, break at the divergent regions, and bin the strain-specific accessory contigs by coverage into whichever bin their abundance matches. The output is one bin with no duplicated markers at all: a clean, high-completeness, low-contamination MAG whose backbone is a majority-rule consensus of two genomes and whose accessory content is a coverage-sorted mixture. Marker metrics report this as excellent, because there is nothing duplicated to count. Strain heterogeneity is zero because there are no multi-copy pairs.

This is the quiet error in large MAG catalogues. The marker-based metrics detect binning errors that leave duplicated core genes and are blind to assembly-level haplotype collapse, which leaves none. Detecting it requires read-level evidence — variant density and allele-frequency structure within the bin, strain-resolved profiling against the MAG, or long reads spanning the divergent regions — none of which appears in a CheckM or CheckM2 report. "Clean MAG" and "single genome" are not the same claim.

## An orthogonal estimator: taxonomic consistency across contigs

Marker duplication detects redundant contamination — a second copy of something the bin already had. Non-redundant contamination leaves no duplicate: a contig from a second organism contributing genes the primary genome lacks adds no surplus marker copies, so CheckM scores the bin clean. The signal it does leave is taxonomic inconsistency between contigs, and GUNC measures that directly (Orakov et al., *Genome Biol.* 2021, 22:178, doi:10.1186/s13059-021-02393-0).

Genes are called with Prodigal and mapped with DIAMOND against a reference derived from proGenomes 2.1 (annotated plasmids excluded), and each gene inherits taxonomic labels at seven ranks from its best hit, with labels recruiting under 2% of mapped genes dropped. The clade separation score asks how far taxonomic labels follow contig boundaries:

```text
CSS = 1 - H(T|C) / H(T|R)
```

with `H(T|C)` the entropy of taxonomic labels conditioned on contig and `H(T|R)` its expectation under a null that preserves contig sizes but breaks the contig-label relationship. A genome in which every contig mirrors the genome-wide label distribution scores 0; a genome in which every contig is taxonomically pure scores 1. A single organism's genes disagree about taxonomy randomly across contigs, because the disagreement comes from reference-database noise; a chimera's genes disagree *by contig*, because each contig has a different source. The score is clamped to 0 where `H(T|C)` exceeds the null and at ranks retaining under 40% of genes, and a genome is flagged as putatively chimeric when the adjusted score exceeds 0.45 at any rank. GUNC contamination is reported as the fraction of genes carrying minority clade labels scaled by genome size, and the effective number of surplus clades as the inverse Simpson index of clade proportions minus one. The reference representation score — the product of the fraction of genes mapped, the fraction retained after filtering, and the mean hit identity — flags genomes whose low score means novelty rather than purity, which is the failure mode the method shares with every reference-dependent estimator.

The disagreement with CheckM is the point. Across 278,629 GMGC MAGs, CheckM's contamination criterion flagged 10.3%; of the genomes that passed it, GUNC flagged 20.5%, while 7.0% of genomes passing GUNC were flagged by CheckM. The two filters agreed on 76% of genomes, and the Pearson correlation between their contamination estimates was 0.2. Two numbers both called "contamination" are nearly uncorrelated because they measure different things. GUNC flagged 23.4% of the unfiltered GMGC set, 14.5% of its MIMAG medium-quality subset and 9.4% of its MIMAG high-quality subset — so roughly one in ten genomes carrying the standard's top label is putatively chimeric. In GTDB the flagged fractions were 8.0% for MAGs, 6.7% for single-cell genomes and 4.6% for isolates; in pre-filtered human gut MAG catalogues, 17.2% (Pasolli), 15.1% (Almeida) and 29.9% (Nayfach) at genus level or above.

GUNC does not solve the haplotype-collapse problem described above. Collapsed strains of one species carry consistent taxonomy at every rank GUNC uses, because they are the same species; clade separation is zero and the bin passes. The two estimators between them cover inter-clade chimerism and redundant contamination, and neither covers within-species consensus assembly, which remains a read-level question.

## MIMAG, and the requirement short reads cannot meet

The MIMAG standard fixes the reporting tiers (Bowers et al., *Nat. Biotechnol.* 2017, doi:10.1038/nbt.3893):

| Tier | Requirement |
| --- | --- |
| Finished | A single validated contiguous sequence per replicon, no gaps or ambiguities, consensus error rate at or below Q50 |
| High-quality draft | >90% complete, <5% contamination, **and** the 23S, 16S and 5S rRNA genes present, **and** tRNAs for at least 18 of the 20 amino acids |
| Medium-quality draft | ≥50% complete, <10% contamination |
| Low-quality draft | <50% complete, <10% contamination |

The rRNA and tRNA clauses are the operative part, because they are structural requirements on the assembly rather than statistical estimates. They are also the clauses short-read MAGs almost never satisfy, for a mechanical reason: the rRNA operon is a conserved multi-copy repeat. Bacterial genomes carry one to around fifteen near-identical copies of the 16S-23S-5S operon. A de Bruijn assembler collapses near-identical repeats into a single tangled node, and the resulting short rRNA contig has coverage equal to the copy number times the genome coverage, so its tetranucleotide composition is typical of the lineage while its abundance is several-fold off the bin's — the two features binners use (Ch. 85) point in opposite directions, and the contig is either left unbinned or assigned wrongly.

The consequence is measurable in catalogue statistics. Of more than 270,000 qualified MAGs examined by Hiseni et al., only 7% yielded 16S rRNA sequences, against 93% of more than 106,000 non-MAG genome types (*Front. Microbiol.* 2022, doi:10.3389/fmicb.2021.822301). Where 16S was recovered, its quality was doubtful: clusters composed purely of MAGs shared about 93% average 16S identity, against 99.8% in clusters of complete RefSeq genomes, despite a 97.5% dereplication threshold that should have forced higher similarity. The 16S sequences in MAG catalogues are partly assembly artefacts, which matters because these are the catalogues against which amplicon surveys are cross-referenced (Ch. 83, Ch. 84).

The practical effect is that most published "high-quality MAGs" are MIMAG high-quality only on the completeness and contamination clauses, with the rRNA requirement quietly dropped or satisfied by a partial 16S fragment. Reporting that distinguishes the two is worth the extra column.

## Long reads, circular contigs, and what circularity proves

Long reads dissolve the repeat problem by spanning it. A HiFi read of 15-20 kb or a nanopore read of 50 kb traverses an entire rRNA operon with unique flanking sequence on both sides, so the repeat resolves rather than collapses. Combined nanopore and Illumina sequencing of activated sludge from 23 Danish wastewater treatment plants yielded 1,083 high-quality MAGs, all of which encode full-length 16S, 23S and 5S rRNA and more than 18 tRNA genes (Singleton et al., 2020, bioRxiv 2020.05.12.088096) — a set in which the MIMAG rRNA clause is satisfied by construction rather than ignored. HiFi metagenome assembly of five human faecal samples produced 102 complete, circularised MAGs, filtered from 3,354 circular contigs across three assemblers, about 88% of the final set coming from hifiasm-meta; the largest was 6.77 Mbp against a previous nanopore record of 3.83 Mbp, and 39 of the 102 belonged to uncultured taxa (Kim, Ma & Lee, *Nat. Commun.* 2022, 13:6367). The same work found that regions containing rRNA genes had significantly lower retrieval rates in short-read genome catalogues, as did genomic islands, which the authors identify as the larger source of gaps on length grounds. metaFlye (Kolmogorov et al., *Nat. Methods* 2020) and hifiasm-meta are the standard assemblers for these data.

A circular contig is a far stronger claim than a bin, and still not a proof of a genome. What it establishes is that the assembly graph contains a cycle consistent with the read evidence, so the sequence has no free ends and probably corresponds to a complete replicon. What it does not establish:

- **That the circle is one organism's replicon rather than a consensus.** Circularisation is as achievable for a majority-haplotype consensus of a strain mixture as for a clonal population; the cycle closes either way.
- **That a circle is a chromosome.** Large plasmids and megaplasmids circularise identically. Assigning a circle to a replicon class requires replication-origin and partitioning-system content, not topology.
- **Which cell a circle came from.** Two circles from the same sample are not thereby from the same cell.

Feng & Li's reanalysis makes the complementary point that circles and bins disagree: of 193 near-complete rescued circles, 79 were not within 5% Mash distance of any near-complete MetaBAT2 bin from the same data, and of 381 near-complete MAGs recovered across eight individuals and two pooled libraries, 92 (24%) were absent from the reference gut catalogue of Almeida et al. and 29 (8%) from RefSeq (*Genome Biol.* 2024, 25:92). Circles find genomes that binning misses, which is also to say that binning-derived catalogues are missing them.

## Hi-C as physical evidence of co-genomicity

Composition and co-abundance are statistical arguments that two contigs belong together. Proximity ligation is a physical one. Crosslinking before lysis fixes DNA-DNA contacts that existed inside intact cells, so a read pair joining two contigs is direct evidence that both were in the same cell at the moment of fixation — the only binning signal that is not an inference from sequence statistics.

bin3C builds the contact map over contigs of at least 1,000 bp with at least five non-self observations, divides each raw contig-pair count by the product of the two contigs' restriction cut-site counts, applies Knight-Ruiz bistochastic balancing, and clusters the resulting weighted graph with Infomap, reporting bins of at least 50 kbp (DeMaere & Darling, *Genome Biol.* 2019, doi:10.1186/s13059-019-1643-1). On a human gut microbiome it recovered 55 nearly, 29 substantially and 12 moderately complete MAGs; by MIMAG tier, 17 high and 78 medium quality, against 10 high and 65 medium for the ProxiMeta service and 5 high and 44 medium for MaxBin on the same data. Median contamination among bins over 1 Mbp was 0.8% for bin3C, 3.5% for ProxiMeta and 9.5% for MaxBin.

The cut-site normalisation is where the assumption sits. Contact frequency depends on restriction enzyme recognition site density, which varies with GC content and with the organism; a bin whose genome is poor in the chosen enzyme's sites is under-sampled, and the per-site normalisation corrects first-order bias without correcting for crosslinking efficiency differences between cell envelopes. Gram-positive cells, spores and cells with thick capsules crosslink differently from Gram-negatives, so Hi-C coverage across a community is not uniform in a way the normalisation knows about. Hi-C also requires the sample to be crosslinked at collection, which excludes every archived library.

## What a MAG cannot support

The claims most often made from MAGs are the ones the data least supports, and they share a cause: all of them depend on exactly the sequences that assemble and bin worst.

**Horizontal gene transfer.** Asserting that a gene was transferred into an organism requires the gene to be in that organism's genome. In a MAG the gene is in a bin, and the binning features that placed it there — tetranucleotide composition and co-abundance — are the same features that a recently acquired region systematically violates. A horizontally acquired element has donor-like composition, so composition-based binning assigns it to the donor's bin or to none; if the acquisition is old enough to have ameliorated to the recipient's composition it is no longer evidence of recent transfer. The method's sensitivity and the claim's interest are inversely related. Published HGT inferences from MAG catalogues are measuring, in unknown proportion, biology and binning error.

**Plasmid-host association.** Plasmid copy number is not chromosomal copy number, so a plasmid contig's coverage does not match its host's bin, and co-abundance binning rejects it. Plasmid composition is frequently unlike its host's, so composition binning rejects it too. Plasmids are additionally mobile across hosts in the same sample, so even correct statistical association does not identify a unique host. Hi-C is the one route to a host assignment supported by physical evidence rather than inference; without it, "this MAG carries this plasmid" is a coverage coincidence.

**Mobile element and prophage content.** Insertion sequences are high-copy repeats that collapse in assembly, exactly as rRNA operons do, and prophages have phage-like composition and abundance that tracks induction rather than host abundance. Quantitative statements about mobilome content per genome from short-read MAGs are measuring assembly behaviour.

**Gene absence.** Absence from a MAG is the composition of three absences: the gene may not be in the organism, may not have assembled, or may not have binned. Only a circularised genome from long reads separates the first from the other two.

The usable rule is that MAG-based claims are sound in proportion to how core the sequence is, and the sequences worth engineering — effectors, clusters, defence systems, cargo — are accessory. Mining metagenomes for those sequences directly (Ch. 89) avoids the problem by not requiring the genome.

## Reporting

A MAG report that supports downstream reasoning carries more than two numbers.

```bash
# Quality estimation and the structural clauses MIMAG actually requires.
checkm2 predict --threads 32 --input bins/ --output-directory checkm2_out \
    --extension fa --allmodels          # keep both model predictions, not just the arbitrated one

# rRNA and tRNA are assembly facts, not estimates; they need their own tools.
for b in bins/*.fa; do
  barrnap --kingdom bac --quiet "$b" > "rrna/$(basename "$b" .fa).gff"
  tRNAscan-SE -B -Q -o "trna/$(basename "$b" .fa).txt" "$b"
done

# Chimerism is a different question from marker duplication; run both.
gunc run --input_dir bins/ --file_suffix .fa --out_dir gunc_out --threads 32 \
    --detailed_output          # keeps per-rank CSS, not just the pass/fail verdict
```

```python
import csv
import re
from pathlib import Path


def mimag_tier(completeness, contamination, rrna_present, n_trna_types):
    """MIMAG tier from CheckM2 output plus barrnap/tRNAscan evidence.

    rrna_present is a set drawn from {"5S", "16S", "23S"}.
    Returns the tier and, for the high-quality case, which clause failed.
    """
    if completeness <= 90 or contamination >= 5:
        if completeness >= 50 and contamination < 10:
            return "medium-quality draft", None
        if contamination < 10:
            return "low-quality draft", None
        return "fails MIMAG (contamination >= 10%)", None
    missing = {"5S", "16S", "23S"} - rrna_present
    if missing or n_trna_types < 18:
        reason = []
        if missing:
            reason.append("rRNA missing: " + ",".join(sorted(missing)))
        if n_trna_types < 18:
            reason.append(f"tRNA types {n_trna_types} < 18")
        return "medium-quality draft", "; ".join(reason)
    return "high-quality draft", None


def rrna_from_gff(path):
    found = set()
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            continue
        m = re.search(r"Name=(\d+S)", line)
        if m:
            found.add(m.group(1))
    return found


def trna_types(path):
    types = set()
    for line in Path(path).read_text().splitlines()[3:]:
        fields = line.split()
        if len(fields) > 4 and fields[4] not in {"Undet", "Pseudo"}:
            types.add(fields[4])
    return len(types)


with open("checkm2_out/quality_report.tsv") as fh:
    for row in csv.DictReader(fh, delimiter="\t"):
        name = row["Name"]
        tier, caveat = mimag_tier(
            float(row["Completeness"]),
            float(row["Contamination"]),
            rrna_from_gff(f"rrna/{name}.gff"),
            trna_types(f"trna/{name}.txt"),
        )
        note = f"  [{caveat}]" if caveat else ""
        print(f"{name}\t{tier}\t{row['Completeness_Model_Used']}{note}")
```

Five fields carry information that the headline pair does not. Which CheckM2 model was arbitrated in tells whether the bin was treated as reference-like or novel, and a specific-model call on a lineage of interest is a flag. Strain heterogeneity distinguishes a mixed bin from a mixed population. GUNC's clade separation score and reference representation score catch the non-redundant chimerism that marker duplication cannot see, and distinguish a novel lineage from a dirty one. The rRNA and tRNA clauses separate genuine MIMAG high quality from the completeness-and-contamination-only version. Assembly topology — circular, linear, or binned-from-fragments — bounds every absence claim downstream. Recording all five costs nothing at report time and is unrecoverable afterwards.
