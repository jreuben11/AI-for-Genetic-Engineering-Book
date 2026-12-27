# Chapter 35 - Pangenome References in Practice

- [The HPRC draft human pangenome reference](#the-hprc-draft-human-pangenome-reference)
- [HPRC2](#hprc2)
- [Population-specific graphs](#population-specific-graphs)
  - [Twenty near-complete Japanese haplotypes](#twenty-near-complete-japanese-haplotypes)
  - [The Emirati T2T-level graph of 58 genomes](#the-emirati-t2t-level-graph-of-58-genomes)
  - [T2T-YAO and single-genome population references](#t2t-yao-and-single-genome-population-references)
- [What a graph reference changes](#what-a-graph-reference-changes)
  - [Coordinates](#coordinates)
  - [Annotation](#annotation)
  - [Reproducibility](#reproducibility)
- [Haplotype count against haplotype completeness](#haplotype-count-against-haplotype-completeness)
- [Obtaining and citing the resources](#obtaining-and-citing-the-resources)
- [Choosing a reference](#choosing-a-reference)

Graph construction (Ch. 34) produces a file. A *reference* is something else: a versioned, citable, annotated artefact that a community agrees to compute against, with coordinates that other people's results can be expressed in. Between 2023 and 2026 several such artefacts appeared, at human population scale and for specific populations, and the differences between them determine what a given study can and cannot conclude.

## The HPRC draft human pangenome reference

The Human Pangenome Reference Consortium released the first draft in Liao et al. (*Nature* 617:312-324, 11 May 2023). Its contents:

- **47 individuals**, each with a phased diploid assembly, giving **94 haplotype assemblies**. Samples were drawn predominantly from 1000 Genomes Project cohorts with parental data available for trio phasing, chosen to broaden ancestry representation relative to GRCh38, whose primary sequence is a mosaic dominated by a single donor.
- Three graphs over the same inputs, built with minigraph, Minigraph-Cactus and PGGB, published in parallel rather than as a single blessed object.
- **119 Mb of euchromatic polymorphic sequence** relative to GRCh38, of which roughly **90 Mb derives from structural variation**. The Minigraph-Cactus graph's structural variant sites contain about 90 Mb of non-reference sequence, and its euchromatic autosomal non-reference sequence totals about 175 Mb, against about 190 Mb in PGGB.
- An average of about **16,800 structural variants per haplotype** in the Minigraph-Cactus graph and about **17,400** in PGGB.

The headline downstream results, measured by mapping short reads to the graph with Giraffe and calling with DeepVariant against the standard GRCh38 linear pipeline: **small-variant discovery errors reduced by 34%**, and the **number of structural variants detected per haplotype increased by 104%**.

Both figures need their conditions attached. The 34% is a reduction in errors against Genome in a Bottle truth sets, which are themselves defined on GRCh38 confident regions; the improvement comes substantially from reads that previously mismapped to the one locus GRCh38 represents at sites where the sample carries a divergent haplotype. The 104% is the increase in SVs *detected*, not in SVs detected correctly, and SV benchmarking remains unsettled (Ch. 42). The graph used for these experiments was the allele-frequency-filtered Minigraph-Cactus graph, not the full one (Ch. 34).

## HPRC2

The second-phase release followed in two steps. HPRC Data Release 2 (pre-publication, 12 May 2025) distributed data and assemblies for **232 individuals**, with PacBio HiFi, Oxford Nanopore ultralong, Hi-C, Illumina whole-genome sequencing and PacBio Kinnex long-read RNA, plus a deep-learning polishing step applied to the assemblies (Ch. 33). The accompanying reference, HPRC2 (Lucas et al., bioRxiv, July 2026), is roughly five times the size of the first release by genome count and reports:

- **460 haplotypes** selected to prioritise common variation, covering over **99% of common variation in the All of Us v8 cohort**.
- Thousands of telomere-to-telomere chromosomes among the assemblies.
- Roughly halved structurally unreliable regions and roughly halved per-haplotype base error relative to HPRC1.
- Whole-genome alignments, gene annotations, and coordinate systems for off-reference sequence distributed alongside the graph.
- A claim that individual genomes carry **over 100,000 variants** that existing references do not describe succinctly, meaning variants for which no compact reference-relative representation exists.
- A long-read pantranscriptome, a panepigenome, and per-genome local-ancestry estimates.

The sample-selection criterion is the methodological shift. HPRC1 sampled for ancestry breadth; HPRC2 sampled to saturate common variation in a specific target cohort. These produce different graphs and suit different purposes: a graph that covers 99% of common variation in All of Us is calibrated for association studies in US-recruited cohorts and says nothing in particular about rare or population-private structural alleles elsewhere.

## Population-specific graphs

### Twenty near-complete Japanese haplotypes

Suzuki, Morishita and colleagues (*Nature Communications*, 27 May 2026) built a pangenome graph from **20 near-complete haplotypes from 10 Japanese males**, targeting disease- and immune-related regions that are structurally complex and poorly resolved in existing graphs. Against the HPRC Year-1 pangenome, the **complete reconstruction rate for these regions rose from 46.8% to 91.2%**. Worked examples include the KIR cluster on chromosome 19 and the *SMN* region implicated in spinal muscular atrophy, where about 13% of inferred *SMN* gene conversions were found to be potentially biased.

This is the clearest published demonstration of the haplotype-depth argument: a small number of genuinely near-complete haplotypes from one population outperforms a larger but less complete multi-population graph at the specific loci where assembly contiguity, rather than sample count, is the limiting factor. The earlier Japanese reference effort, JG1 (Takayama et al., *Nature Communications*, 2021), integrated three de novo Japanese assemblies into a population-specific linear reference and illustrates the alternative strategy that graphs replaced.

### The Emirati T2T-level graph of 58 genomes

The Emirati Genome Program, which has collected over 700,000 samples, produced a graph over **58 genomes**: a T2T-level diploid reference, T2T-ERG_XX, plus 57 HiFi-based assemblies (27 from parent-offspring trios, 30 from unrelated individuals), contributing **116 haplotypes** to the graph (bioRxiv 2024.12.16.628631).

Assembly and graph parameters, which are unusually fully reported:

| Component | Detail |
|---|---|
| Reference assembly | T2T-ERG_XX, 3.03 Gb diploid, 94.4% of CHM13 covered; 8 maternal chromosomes (4, 6, 12, 14, 15, 18, 21, 22) gapless telomere to telomere |
| Reference data | Illumina NovaSeq 6000 short reads, ONT PromethION ultralong at about 111.8x |
| Population assemblies | PacBio Revio HiFi, about 31.8x median coverage; median contig N50 about 150 Mb; median QV 59.31; median switch error 0.33% |
| Assembly tools | Verkko, hifiasm, ntLink, RagTag (CHM13-guided), quarTeT, Inspector |
| Graph | Minigraph-Cactus over a CHM13v2 or GRCh38 backbone; final graph retained vertices covered by more than 12 haplotypes |
| Graph QC and use | Panacus for graph structure; vg Giraffe for alignment |

Findings: about **222.69 Mb absent from both CHM13 and GRCh38**, of which only **566,159 bases were shared by at least 55 of the 58 individuals**, so the non-reference content is overwhelmingly private rather than population-common. Graph-based SNV counts (median 3.66 million on the CHM13 backbone) were lower than read-mapping counts (4.08 to 5.68 million), consistent with the graph absorbing variation into path choice rather than emitting it as variant records. At HLA, an HLA-Y insertion appeared in about 14% of haplotypes and a multi-gene deletion in about 10%; a roughly 44 kb HLA-H path appeared in a single individual and the authors could not distinguish an ultra-rare allele from an assembly artefact. Mapping to the graph and to CHM13 yielded about 2% more small variants than GRCh38 and reduced spurious large indels by about 96%, while SNV calling was near-saturated across all references and GRCh38 with long reads gave the most precise indel calls.

Two lessons generalise. First, the private fraction of non-reference sequence dominates: a graph built from $n$ genomes does not converge, because most added sequence is carried by one or two haplotypes. Second, the "better reference improves everything" claim is false in detail; which reference wins depends on variant class and read technology, and this graph lost on indel precision to the linear reference it was built to replace.

### T2T-YAO and single-genome population references

T2T-YAO (He et al., *Genomics, Proteomics & Bioinformatics* 21(6):1085-1100, online 16 August 2023) is a telomere-to-telomere diploid assembly of a Han Chinese male from Hongtong County, Shanxi, sequenced as a trio. Haplotype lengths are 3.02 Gb (maternal, 22+X) and 2.92 Gb (paternal, 22+Y), with zero remaining gaps after closing the 90 gaps left by the initial Verkko draft, rDNA arrays finalised separately. Each haplotype carries about **330 Mb that does not align to CHM13** and about **3,100 genes not found in CHM13**; the largest single structural difference is a roughly 4 Mb inversion at 8p23.

The paper reports quality values of Q70.49 (maternal), Q72.28 (paternal), and Q74.69 for the merged haploid T2T-YAO-hp, stated as fewer than one error per 29.5 Mb and compared against Q73.94 for T2T-CHM13v1.1. These figures are far above the Q55-class values reported for automated diploid assemblies (Ch. 30), and QV is strongly method-dependent (Ch. 32): the comparison is interpretable only against CHM13 computed the same way, and not against Merqury $k$-mer QVs from other papers. Companion assemblies in the same programme (T2T-SHUN, CN1) extend the same approach.

A single T2T genome is not a pangenome and cannot be genotyped against as one. Its role is as a high-quality input to a graph and as a coordinate system for a population whose common structural alleles GRCh38 misrepresents.

## What a graph reference changes

### Coordinates

A linear reference supplies a total order on each chromosome, so a locus is `(chrom, pos)`, intervals are comparable, and `bedtools intersect` is meaningful. A graph supplies no such order. Vertex identifiers are construction artefacts (Ch. 34), and the same biological base in two graph builds, even two builds from the same inputs with different parameters, generally has different vertex identifiers. Three mitigations are in use:

1. **Reference-anchored coordinates.** rGFA stable coordinates and vg reference paths let a graph position be reported as an offset on a named backbone sequence plus an off-reference excursion. Works for everything that aligns to the backbone, which is most of the genome, and fails exactly where the graph was needed.
2. **Off-reference coordinate systems.** HPRC2 ships coordinate systems for off-reference sequence specifically to address this.
3. **Projection.** Map to the graph, then project the alignment back to the linear reference (Ch. 36 is canonical for surjection and its failure modes).

The practical consequence is that there is no interchange format in which a graph-native locus can be cited across graph versions. A variant discovered on HPRC v1.1 and reported by vertex identifier cannot be located on HPRC2 without recomputation.

### Annotation

GENCODE, Ensembl, RefSeq, ENCODE cCREs, GWAS catalogue hits and every clinical interpretation resource are defined on GRCh38 intervals, with CHM13 annotation now also available and generally produced by liftover (CAT, liftoff; Ch. 37) rather than de novo. None of this transfers to a graph automatically. A gene model on a reference path is a gene model on *that path only*; for the 94 or 460 other haplotypes it is an assertion that must be re-derived, and the HPRC1 analysis of gene-level variation required manual annotation of each haplotype, which is what motivated gene-content graphs (Ch. 37).

For a practitioner this means: a graph reference is currently a mapping and genotyping substrate, not an annotation substrate. Functional interpretation happens after projection to a linear coordinate, with the known loss at loci where no linear coordinate exists.

### Reproducibility

Graph references version faster and more consequentially than linear ones. GRCh38 has had patch releases that do not change primary coordinates; between HPRC v1.0 and v1.1 the graphs changed, and between HPRC1 and HPRC2 the sample set, construction parameters and filtering changed together. Results computed against different graph releases are not comparable, and the following are each sufficient to change a call set:

- construction tool and version (minigraph, Minigraph-Cactus, PGGB)
- backbone (GRCh38 against CHM13)
- allele-frequency filter threshold
- clipping threshold
- whether the full or filtered graph was used
- haplotype sampling, if a personalised graph was derived per sample (Ch. 36)
- vg/Giraffe version, because index formats and mapping heuristics both changed across releases

A methods section that says "we mapped to the HPRC pangenome" specifies none of these. The minimum pinning discipline:

```bash
# Pin the graph by release path and verify the bytes.
GRAPH_URL=https://s3-us-west-2.amazonaws.com/human-pangenomics/pangenomes/freeze/freeze1/minigraph-cactus/hprc-v1.1-mc-grch38/hprc-v1.1-mc-grch38.gbz
curl -LO "$GRAPH_URL"
sha256sum hprc-v1.1-mc-grch38.gbz | tee hprc-v1.1-mc-grch38.gbz.sha256

# Record the exact toolchain alongside it.
vg version                      # record the exact version string verbatim
vg stats --node-count --edge-count hprc-v1.1-mc-grch38.gbz

# Record which paths the graph actually contains, including whether
# reference paths are GRCh38 or CHM13 and how samples are named.
vg paths --list --xg hprc-v1.1-mc-grch38.gbz | head
vg paths --list --xg hprc-v1.1-mc-grch38.gbz | wc -l
```

The `vg paths` listing is the cheapest check that catches the most common error, which is analysing the GRCh38-backboned graph while reporting CHM13 coordinates, or the reverse.

## Haplotype count against haplotype completeness

Pangenome quality has two independent axes, and most discussion conflates them.

**Haplotype count** determines allele coverage: how much of the species' common variation is present as a path somewhere in the graph. HPRC2's criterion, 460 haplotypes covering over 99% of common variation in All of Us v8, is a statement on this axis alone.

**Per-haplotype completeness** determines which loci can be represented at all. A graph can only contain an allele that some input assembly resolved. Satellite arrays, segmental duplications and the structurally divergent immune loci are where assemblies are least complete (Ch. 29), which is why the Japanese 20-haplotype graph, built from near-complete haplotypes, raised complete reconstruction of complex disease- and immune-related regions from 46.8% to 91.2% against a pangenome with more than four times as many haplotypes.

The two axes interact badly through the construction pipeline. Minigraph-Cactus clips unaligned stretches of 10 kb or more (Ch. 34), and the sequence that fails to align across haplotypes is predominantly satellite and other repeat-structured sequence: exactly what a near-complete assembly contributed. Feeding telomere-to-telomere haplotypes into an aggressively clipping builder discards most of what made them telomere to telomere. The Emirati graph's choice to retain only vertices covered by more than 12 of 116 haplotypes is the same trade in the frequency dimension.

Neither axis buys convergence. With 222.69 Mb of Emirati sequence absent from both CHM13 and GRCh38 but only 566,159 bases shared by at least 55 of 58 individuals, the per-genome yield of *new common* sequence falls off rapidly while the per-genome yield of new *private* sequence does not. A pangenome saturates for common variation at a few hundred haplotypes and does not saturate at all for rare structural variation, which is a statement about human demography and not about any tool.

## Obtaining and citing the resources

| Resource | Distribution | Access |
|---|---|---|
| HPRC v1.0 / v1.1 graphs (minigraph, Minigraph-Cactus, PGGB), with GBZ, distance and minimizer indexes | `human-pangenomics` S3 bucket, `pangenomes/freeze/freeze1/` | open |
| HPRC Data Release 2 reads and assemblies (232 individuals) | IGSR HPRC2 data collection, with an S3 file index | open |
| Emirati T2T-level pangenome, 58 genomes | European Genome-phenome Archive, study `EGAS50000001232`, dataset `EGAD50000001756` | controlled, requires data access committee approval |
| T2T-YAO assemblies | China National Center for Bioinformation / NGDC | open |
| pangene prebuilt gene-content graphs (Ch. 37) | Zenodo record 8118576, browsable at `pangene.bioinweb.org` | open |

The access column is a reproducibility axis in its own right. A result computed against the Emirati graph cannot be independently checked without an access approval, which is a legitimate consent arrangement for a national genome programme and simultaneously a limit on verification. Where a study's conclusions depend on a controlled-access graph, the minimum obligation is to publish the construction parameters and the derived graph statistics (vertex, edge and path counts, coverage per input assembly) so that a reviewer can at least check that the graph is the one described.

## Choosing a reference

| Study goal | Appropriate reference | Reason |
|---|---|---|
| Clinical short-read small-variant calling with existing interpretation pipelines | GRCh38, or graph with projection to GRCh38 | annotation and clinical databases are GRCh38-native |
| Maximising small-variant accuracy, research setting | HPRC graph with haplotype sampling, DeepVariant | 34% error reduction (HPRC1); further gains from personalisation (Ch. 36) |
| Structural variant genotyping of known SVs | Minigraph-Cactus or minigraph graph | SVs are encoded as graph paths with consistent breakpoints |
| Novel SV discovery | assembly-based, not graph genotyping | a graph genotypes only alleles it contains |
| Complex immune loci (HLA, KIR, *SMN*, *CYP2D6*) in one population | population-specific near-complete graph | 46.8% to 91.2% reconstruction (Japanese 20-haplotype graph) |
| Reference-free comparative analysis, non-human | PGGB | no backbone required, base-level throughout |
| Population allele-frequency estimation on non-reference sequence | none of the above alone | private sequence dominates; 566,159 of 222.69 Mb shared by $\ge 55$ of 58 Emirati individuals |

The last row is the recurring trap. A pangenome graph makes non-reference sequence *visible*, which is often mistaken for making it *frequency-calibrated*. Allele frequencies read off a 47- or 232-individual graph have confidence intervals set by that sample size, and for structural alleles the ascertainment is additionally conditioned on whether the construction pipeline could align through the locus at all.
