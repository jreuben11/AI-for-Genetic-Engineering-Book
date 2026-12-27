# Appendix D - Datasets and Benchmarks Index

- [Reference assemblies and annotation](#reference-assemblies-and-annotation)
- [Sequence archives and pretraining corpora](#sequence-archives-and-pretraining-corpora)
- [Human variation and phenotype](#human-variation-and-phenotype)
- [Functional genomics](#functional-genomics)
- [Protein sequence, structure and function](#protein-sequence-structure-and-function)
- [Single-cell and perturbation](#single-cell-and-perturbation)
- [Spatial](#spatial)
- [Mass spectrometry and metabolomics](#mass-spectrometry-and-metabolomics)
- [Chemical, bioactivity and reaction data](#chemical-bioactivity-and-reaction-data)
- [Pathways, networks and model repositories](#pathways-networks-and-model-repositories)
- [Immunology and antibody data](#immunology-and-antibody-data)
- [Pathogen surveillance, typing and resistance](#pathogen-surveillance-typing-and-resistance)
- [Benchmark suites](#benchmark-suites)
- [Split protocols by task](#split-protocols-by-task)
- [The provenance record](#the-provenance-record)

An index of the data resources the book draws on, keyed by the identifier you actually use to retrieve them. Each entry gives the accession grammar or portal, the access tier, the split protocol appropriate to the task, and the chapter where the resource is discussed. Scale figures appear only where a chapter states and sources one; a resource whose scale is not sourced in the book carries no figure here rather than an estimated one.

Licences are named where the resource publishes one and the statement was read rather than recalled. Where it does not, the entry gives the access tier, which is the operational fact: it determines whether a derived model can be released. Licences change between releases and several resources carry different terms for the database, the website and the software, so the licence must be read at the release in use. Ch. 13 covers the access model and the provenance record; Ch. 14 covers why the split column reads as it does.

Access tiers used below, following Ch. 13:

| Tier | Meaning |
|---|---|
| Open | Download and redistribute, subject to attribution |
| Registered | Free account or organisational email; terms may restrict redistribution |
| Academic | Free for not-for-profit research; commercial use requires a separate licence |
| Controlled | Application naming an approved research use; derived data usually not redistributable |
| TRE | Trusted research environment; compute goes to the data, only aggregates leave |
| Commercial | Paid licence, no free tier for the data |

## Reference assemblies and annotation

A quantification is defined by its annotation release as much as by its reads, and coordinates differ between assemblies, so both belong in every dataset record (Ch. 13).

| Resource | Identifier | Access | Split relevance | Chapter |
|---|---|---|---|---|
| GRCh38 / hg38 | `GCA_000001405.29`, `GCF_000001405.40` plus patch suffix | Open | Chromosome holdout is defined on this coordinate system | Ch. 2, Ch. 35 |
| T2T-CHM13v2.0 | `GCA_009914755.4` | Open | Adds previously unassembled satellite and acrocentric sequence, which no chromosome-holdout protocol designed on GRCh38 accounts for | Ch. 29, Ch. 31, Ch. 35 |
| HPRC release assemblies | Per-sample `GCA_` accessions; graph releases by version | Open | Sample is the grouping variable for pangenome models | Ch. 25, Ch. 34, Ch. 35 |
| GENCODE | Release number (`v47`-style); GTF/GFF3 | Open | Gene is the grouping variable for variant-effect and expression tasks | Ch. 13, Ch. 27, Ch. 57 |
| RefSeq | `NM_`/`NR_` curated transcripts, `XM_`/`XR_` predicted, `NP_` proteins, `NC_` genomic | Open | The predicted prefixes are model-derived annotation, not measurement | Ch. 13, Ch. 35 |
| Ensembl | `ENSG`/`ENST`/`ENSP` plus version suffix, release-numbered | Open | Identifier versions retire; an unversioned identifier is not a stable key | Ch. 13, Ch. 27 |
| Model organism assemblies | SGD, FlyBase, WormBase, MGI release identifiers | Open | Cross-species transfer splits by clade, not by gene | Ch. 37, Ch. 95 |

## Sequence archives and pretraining corpora

| Resource | Identifier | Access | Split | Chapter |
|---|---|---|---|---|
| INSDC (GenBank / ENA / DDBJ) | Accession per record; mirrored daily across all three | Open | Redundant and contradictory submissions; deduplicate before any split | Ch. 13 |
| SRA / ENA read archive | `PRJNA…` → `SAMN…` → `SRX…` → `SRR…`; the run accession is the download unit | Open; `dbGaP` subsets Controlled | BioProject is the grouping variable, not the run | Ch. 13, Ch. 14 |
| Assembly database | `GCA_` (GenBank) / `GCF_` (RefSeq) plus version | Open | The `GCA`/`GCF` distinction and the version are both load-bearing | Ch. 13 |
| OpenGenome2 | Corpus release accompanying Evo 2 (Brixi et al., 2025, bioRxiv 2025.02.18.638918) | Open | Deduplicated and taxonomically balanced at construction; a downstream split must still check overlap against the corpus, not only against the labelled set | Ch. 10, Ch. 13, Ch. 119 |
| UniRef | `UniRef100_`/`UniRef90_`/`UniRef50_` cluster identifiers | CC BY 4.0 | The clustering levels exist to build homology-reduced training sets; UniRef50 is the standard protein pretraining corpus | Ch. 13, Ch. 14, Ch. 128 |
| UniProtKB | `P0DTC2`-style accessions; Swiss-Prot reviewed, TrEMBL automatic | CC BY 4.0 | Swiss-Prot for labels, TrEMBL for pretraining; automatic annotation is model-derived | Ch. 13, Ch. 134 |
| UniParc | `UPI` identifiers | CC BY 4.0 | Non-redundant archive, useful for detecting a sequence seen under another accession | Ch. 13 |
| MGnify | Study and analysis accessions (`MGYS`, `MGYA`); protein catalogues by biome | Open | Sample and genome cluster are both grouping variables | Ch. 13, Ch. 87, Ch. 88 |
| GTDB | `GB_`/`RS_` genome accessions; release-numbered taxonomy | Open | Taxonomic rank is the natural split boundary for cross-taxon claims | Ch. 84, Ch. 85 |

UniProt applies CC BY 4.0 to all copyrightable parts of its databases, with the requirement that the copyright statement travel with each copy.

## Human variation and phenotype

| Resource | Identifier | Scale | Access | Split | Chapter |
|---|---|---|---|---|---|
| gnomAD | Release version (`v4.1`); variants by `chr-pos-ref-alt` on the stated build | 807,162 samples at v4.1 (Ch. 13) | Open for summary data; individual data not released | Frequency filters leak into any benchmark built from clinical labels | Ch. 13, Ch. 43, Ch. 48 |
| ClinVar | `VCV`/`RCV` accessions, release-dated; review status in stars | | Open | Hold out by gene *and* submission date; check the assertion criteria for computational support | Ch. 13, Ch. 14, Ch. 121, Ch. 489 |
| 1000 Genomes | Sample identifiers (`NA12878`-style), phase and release version | | Open | Population is a grouping variable; the panel is also a reference panel, so imputation evaluation on it is circular | Ch. 38, Ch. 46, Ch. 96 |
| HGDP, Simons Genome Diversity Project | Sample identifiers per release | | Open | Population and region | Ch. 26, Ch. 29, Ch. 46 |
| UK Biobank | Application identifier; fields by numeric field ID | ~500,000 participants (Ch. 13) | TRE (Research Analysis Platform) | Relatedness is pervasive; kinship-aware splitting is mandatory, and cross-biobank combination is restricted to summary statistics | Ch. 13, Ch. 100, Ch. 111 |
| *All of Us* | Workbench workspace; tiered data access | | TRE (Researcher Workbench) | Same constraints; ancestry composition differs from UK Biobank by design | Ch. 13, Ch. 497 |
| FinnGen, Biobank Japan, Million Veteran Program, Estonian Biobank | Per-cohort application | | Controlled or TRE | Fill ancestry and phenotype gaps; founder-population structure changes the effective sample size | Ch. 13, Ch. 100 |
| GWAS Catalog | Study accessions (`GCST`) | | Open | Published associations, so a predictor evaluated against them inherits publication ascertainment | Ch. 100 |
| COSMIC | Release-versioned; `COSV` variant identifiers | | Academic; commercial licence required | Curated from literature, so gene ascertainment follows research attention | Ch. 49, Ch. 50 |
| TCGA, ICGC / PCAWG | Project and case barcodes; controlled tiers via dbGaP and EGA | | Open summary, Controlled individual | Project is the grouping variable; batch effects track submitting centre | Ch. 45, Ch. 49, Ch. 52 |
| dbGaP, EGA | `phs`/`EGAS`/`EGAD` accessions | | Controlled | Model weights may count as derived data; check the data-access agreement before releasing them | Ch. 13 |
| GIAB | Sample (`HG001`-`HG007`) plus benchmark version and the stratification BED set | | Open | The benchmark regions are the split; performance outside them is unmeasured, not good | Ch. 44, Ch. 47, Ch. 472 |

COSMIC is free for research and development inside a not-for-profit organisation and requires a commercial licence for products, services, clinical reporting and for-profit research; registration with an organisational email is required in both cases.

## Functional genomics

| Resource | Identifier | Access | Split | Chapter |
|---|---|---|---|---|
| ENCODE | `ENCSR` experiments, `ENCFF` files, `ENCBS` biosamples; the cCRE registry is release-versioned | Open | Chromosome holdout plus a repeat-aware overlap check; the blacklist is a required filter before any peak-based split | Ch. 8, Ch. 13, Ch. 124 |
| Roadmap Epigenomics, IHEC | `E###` epigenome identifiers (Roadmap) | Open | Primary tissue rather than cell line, so donor is a grouping variable | Ch. 13, Ch. 51 |
| GTEx | Release version (`v8`); sample and donor identifiers; controlled genotypes via dbGaP | Open summary, Controlled genotypes | Donor is the grouping variable; tissue is the generalization axis | Ch. 13, Ch. 120, Ch. 367 |
| Recount3, ARCHS4 | Study accession inherited from SRA/GEO | Open | Uniform reprocessing makes matrices comparable; the underlying study is still the grouping variable | Ch. 13 |
| GEO, ArrayExpress / BioStudies | `GSE`/`GSM`, `E-MTAB-` | Open | Author-submitted processing is heterogeneous by construction; a series is a hypothesis source, not a comparable matrix | Ch. 13 |

## Protein sequence, structure and function

| Resource | Identifier | Scale | Access | Split | Chapter |
|---|---|---|---|---|---|
| PDB | 4-character codes and extended `pdb_0000xxxx` identifiers; wwPDB mirrors at RCSB, PDBe, PDBj, BMRB | ~230,000 entries (Ch. 13) | CC0 1.0 | Entries are not independent; cluster by sequence and by fold before splitting, and prefer a release-date cutoff for prospective claims | Ch. 13, Ch. 14, Ch. 81 |
| AlphaFold DB | UniProt accession plus model version | over 214 million sequences (Ch. 13; Varadi et al., *Nucleic Acids Res.* 2024) | CC BY 4.0 | Predictions, not measurements; using them as labels creates leakage that is hard to detect downstream. Filter on pLDDT | Ch. 13, Ch. 81, Ch. 209 |
| ESM Atlas | MGnify-derived sequence identifiers | | Open | Same caveat as AlphaFold DB, over metagenomic sequence | Ch. 13, Ch. 81 |
| Pfam, InterPro | `PF`/`IPR` accessions, release-numbered | Open | Family and clan are the grouping variables for remote-homology tasks | Ch. 21, Ch. 134 |
| CATH, SCOPe | Hierarchical classification codes | Academic or Open per resource | Superfamily holdout is the strictly stronger protein split and the right one when the task depends on structure | Ch. 14, Ch. 81, Ch. 132 |
| Foldseek-clustered databases | Cluster representatives over AFDB and PDB | Open | The practical structural-clustering path at scale, since all-against-all structural alignment is otherwise infeasible | Ch. 81 |
| mdCATH | Per-domain trajectory sets keyed on CATH domains | Open | Domain, then CATH superfamily, for any emulator trained on it | Ch. 209 |

PDB archive files and the data returned by RCSB programmatic APIs are released under CC0 1.0; RCSB's own software is MIT or Apache 2.0, which is a separate grant.

## Single-cell and perturbation

| Resource | Identifier | Scale | Access | Split | Chapter |
|---|---|---|---|---|---|
| CELLxGENE Discover | `dataset_id`, `collection_id`; Census by version string | tens of millions of cells (Ch. 13) | Open | Filter `is_primary_data == True` before splitting, or the same cells appear on both sides | Ch. 13, Ch. 62, Ch. 71 |
| Human Cell Atlas | Project UUID in the Data Portal | | Open | Donor and project | Ch. 13, Ch. 71 |
| Tahoe-100M | Released split names; Virtual Cell Atlas entry | 95,624,334 profiles in the released train split, 1,100 small molecules, 50 cancer cell lines (Ch. 13) | CC0 | Cell line and compound are both grouping variables; transfer to primary cells and to genetic perturbation is an open question | Ch. 6, Ch. 13, Ch. 14 |
| Genome-wide Perturb-seq atlases | GEO series per study (Replogle, Norman and successors) | | Open | Hold out perturbations, not cells; unseen-perturbation and unseen-combination are different tasks with different baselines | Ch. 436, Ch. 438 |
| scPerturb | Harmonized per-study releases | | Open | Study is the grouping variable after harmonization | Ch. 439, Ch. 440 |
| LINCS L1000 | `sig_id`, `pert_id`, cell line | about a million profiles over 978 landmark genes with the remainder inferred (Ch. 13) | Open | The inference step is baked into the data; treat non-landmark genes as model-derived | Ch. 13 |
| DepMap | Release quarter (`24Q4`-style); `ACH-` cell line and gene identifiers | approximately a thousand cell lines (Ch. 13) | Open | Lineage is the grouping variable; cell-line dependency does not transfer to primary tissue | Ch. 13, Ch. 366 |
| JUMP Cell Painting | Plate, well and perturbation identifiers | | Open | Plate and batch dominate; a well-level random split measures plate effects | Ch. 73, Ch. 205 |

## Spatial

| Resource | Identifier | Access | Split | Chapter |
|---|---|---|---|---|
| HEST-1k | Per-sample identifiers pairing H&E with spatial transcriptomics | Open | Patient, then tissue; adjacent spots are not independent | Ch. 72 |
| Platform repositories (Visium, Xenium, CosMx, MERFISH, seqFISH, Slide-seq, Stereo-seq) | Vendor or study-specific sample identifiers | Open, per study | Section and donor are grouping variables; spatial autocorrelation means neighbouring spots leak | Ch. 67, Ch. 69, Ch. 70 |
| SpatialData | Format rather than corpus; Zarr-backed | Open (format) | Supplies the common representation that makes cross-platform splits expressible | Ch. 13 |

## Mass spectrometry and metabolomics

| Resource | Identifier | Access | Split | Chapter |
|---|---|---|---|---|
| ProteomeXchange | `PXD` accessions, federating PRIDE and MassIVE | Open | Submitted identifications depend on the search engine, database and FDR procedure, which differ across submissions; reanalyse before pooling, by the procedure of Ch. 75 | Ch. 13, Ch. 75 |
| PRIDE | `PXD` accessions | Open | As above | Ch. 13, Ch. 77 |
| MassIVE, MassIVE-KB | `MSV` datasets; reprocessed spectral libraries | Open | Library-derived peptides leak into library-free benchmarks | Ch. 76, Ch. 91 |
| GNPS | Library spectrum identifiers (`CCMSLIB`); networking jobs | Open | Spectral library membership is the leakage channel for annotation tasks | Ch. 80, Ch. 91 |
| MassSpecGym | Released splits per task | Open | Ships a split designed against structural similarity rather than random partition | Ch. 80, Ch. 513 |
| MetaboLights, Metabolomics Workbench | `MTBLS`, `ST`/`AN` accessions | Open | Study and platform | Ch. 13, Ch. 91 |
| Human Protein Atlas | Ensembl gene identifier per entry | Open | Antibody-based localization depends on antibody specificity | Ch. 13, Ch. 367 |

## Chemical, bioactivity and reaction data

| Resource | Identifier | Access | Split | Chapter |
|---|---|---|---|---|
| PubChem | `CID` compounds, `SID` substances, `AID` bioassays | Open | Assay quality is highly variable; pool only within an AID | Ch. 13, Ch. 158 |
| ChEMBL | `CHEMBL` identifiers, release-numbered; `assay_id`, `standard_type`, `standard_relation` | CC BY-SA 3.0 Unported | Scaffold split as the floor, time split for prospective claims; never pool activity values across assay types | Ch. 13, Ch. 15, Ch. 167 |
| BindingDB | Monomer and target identifiers | Open | Target holdout, since congeneric series cluster on target | Ch. 13, Ch. 167 |
| ZINC | `ZINC` identifiers; tranches by property and availability | Open | Purchasability is a filter, not a label; decoys drawn from it inherit property bias | Ch. 156, Ch. 173 |
| Enamine REAL and make-on-demand spaces | Reaction-plus-reagent identifiers rather than enumerated catalogues | Registered | Billions of enumerable molecules mean a random sample is not a representative sample | Ch. 156, Ch. 377 |
| DrugBank | `DB` identifiers | Academic | Approved-drug sets are small and heavily reused across benchmarks | Ch. 13, Ch. 365 |
| ChEBI, ChEMBL-adjacent ontologies | `CHEBI` identifiers | Open | Ontology terms, not measurements | Ch. 13 |
| PDBbind | PDB code plus affinity annotation; core, refined and general sets | Academic, registration | The core set is widely leaked into training; use a release-date or protein-clustered split instead (Ch. 14) | Ch. 164, Ch. 165, Ch. 167 |
| CrossDocked | Pocket-based splits shipped with the release | Open | Pocket similarity, not PDB code, is the leakage unit | Ch. 175, Ch. 176 |
| DUD-E, LIT-PCBA | Target directories with actives and decoys | Open | DUD-E decoys are property-matched and separable by property alone; LIT-PCBA is the less biased alternative and still small | Ch. 14, Ch. 164, Ch. 165 |
| PoseBusters | Released test set plus the validity checks | Open | A release-date set; the checks are the point, not the split | Ch. 162, Ch. 165, Ch. 178 |
| MoleculeNet | Task-specific releases with recommended splits | Open | The recommended random splits are the reason many reported gains do not reproduce; use scaffold and time splits and report both | Ch. 158, Ch. 160, Ch. 162 |
| Therapeutics Data Commons | Task names with shipped splits and harmonized loaders | Open | Ships scaffold and cold-start splits per task | Ch. 161, Ch. 162 |
| QM9, SPICE, ANI-1x, MD17/rMD17, OC20 | Per-release archive identifiers | Open | Conformer-level random splits leak molecules; split by molecule, and by composition for transferability claims. Each set fixes a level of theory, so values are not interchangeable across sets | Ch. 192, Ch. 194 |
| USPTO reaction sets | Derived extractions (50k, MIT, full) from patent text | Open | Time split by patent date; template leakage otherwise dominates | Ch. 182, Ch. 184 |
| Pistachio, Reaxys | Vendor identifiers | Commercial | Not redistributable, which is why published retrosynthesis results are rarely comparable | Ch. 182, Ch. 184 |
| Open Reaction Database | Dataset and reaction identifiers under the ORD schema | Open; read the per-dataset terms, which the project sets per contribution | Reaction class and author are both grouping variables | Ch. 159, Ch. 182, Ch. 183 |

## Pathways, networks and model repositories

| Resource | Identifier | Access | Notes | Chapter |
|---|---|---|---|---|
| BioModels | `BIOMD` curated, `MODEL` non-curated | Open | Curation status is the first filter; a non-curated entry may not reproduce its own figures (Ch. 268) | Ch. 253, Ch. 268 |
| BiGG Models | Model identifiers per organism and strain | Open | Genome-scale metabolic reconstructions, strain-specific | Ch. 445 |
| Reactome, KEGG, WikiPathways, SIGNOR | Pathway and reaction identifiers; KEGG requires a licence for bulk download | Open to Commercial by resource | Pathway membership is curated and incomplete; absence is not evidence | Ch. 256, Ch. 259, Ch. 407 |
| STRING, IntAct, BioGRID, CORUM, HuRI | Interaction identifiers; STRING scores mix evidence channels | Open | A predicted interaction channel in a training label is model-derived | Ch. 254, Ch. 260, Ch. 480 |
| Rhea, BRENDA, MetaCyc | Reaction and EC identifiers; BRENDA kinetics carry assay conditions | Open or Academic | Kinetic parameters are condition-dependent; organism and assay must travel with the value (Ch. 247) | Ch. 188, Ch. 202, Ch. 247 |
| eQuilibrator | Compound and reaction identifiers | Open | Component-contribution thermodynamic estimates, not measurements, and they carry a covariance matrix that users discard | Ch. 249 |
| Open Targets | Target, disease and evidence identifiers; release-versioned | Open | Evidence is aggregated from sources with different ascertainment; a target score is not a measurement | Ch. 363, Ch. 364, Ch. 367 |
| OMIM, HPO, MONDO, Orphanet | `MIM`, `HP`, `MONDO`, `ORPHA` identifiers | Open to Academic by resource | Phenotype ontologies; annotation depth follows research attention | Ch. 48, Ch. 257, Ch. 364 |

## Immunology and antibody data

| Resource | Identifier | Access | Split | Chapter |
|---|---|---|---|---|
| IEDB | Epitope and assay identifiers | Open | Hold out by source antigen; epitopes from one protein are not independent | Ch. 398, Ch. 399 |
| Observed Antibody Space | Study and unit identifiers per repertoire | Open | Donor and study; clonal lineages within a donor are the leakage unit | Ch. 384 |
| SAbDab, CoV-AbDab, Thera-SAbDab | PDB code or antibody name per entry | Open | Structural antibody sets are small and target-clustered | Ch. 399 |
| VDJdb, McPAS-TCR | Database-specific record identifiers | Open | Hold out by epitope for unseen-epitope claims, which is the task that matters and the one most models fail | Ch. 398 |
| NetMHCpan and MHCflurry training sets | Allele plus measurement source | Academic (tool licences differ from data) | Allele holdout for pan-allele claims | Ch. 56, Ch. 398, Ch. 435 |
| GISAID | `EPI_ISL` accessions | Registered, with redistribution prohibited to non-authorized users | Sampling is biased toward high-surveillance countries and outbreak clusters, so conservation must be computed over the period and geography of intended use rather than over all deposited sequences (Ch. 399). The terms bar redistribution of a derived corpus | Ch. 102, Ch. 388, Ch. 399 |

GISAID's agreement states that data may not be distributed to third parties other than authorized users, and bars making the data available through a separate portal or database. This is the reason sequence corpora for pathogen models are assembled from INSDC rather than from GISAID where both hold the same isolates.

## Pathogen surveillance, typing and resistance

Surveillance corpora are assembled from a sampling frame, and the frame determines what the corpus can support. Outbreak-driven oversampling, laboratory batching and selection on viral load all shape which sequences exist (Ch. 102), so a frequency or conservation figure computed over a surveillance archive describes the sampled population rather than the circulating one.

| Resource | Identifier | Access | Split or caveat | Chapter |
|---|---|---|---|---|
| INSDC pathogen holdings (ENA, GenBank) | Standard INSDC accessions | Open | The redistributable option where the same isolates are also in a restricted archive | Ch. 102 |
| Pathoplexus | Per-submission accessions | Open | Established to hold pathogen sequence under open terms, which is the constraint GISAID imposes | Ch. 102 |
| MIxS and PHA4GE metadata standards | Checklist and package names | Open (standard) | Metadata completeness, not sequence volume, is what limits most surveillance analyses | Ch. 102 |
| Pango designations | Lineage names plus the designation release | Open | Nomenclature and label are the same object, so a model trained on lineage labels inherits the designation rules and their revisions | Ch. 103 |
| Nextclade reference trees and datasets | Dataset name plus version tag | Open | Assignment tools disagree; report the tool and version with any assignment | Ch. 103 |
| PubMLST and BIGSdb, BIGSdb-Pasteur, EnteroBase | Scheme identifier plus allele and profile identifiers | Open | Allele definitions are curated and versioned; a cgMLST profile is only comparable within a scheme version | Ch. 103 |
| CARD | Version-numbered ontology plus model identifiers | Academic, registration | Spans acquired genes and target-site mutations in one model set, so detection and interpretation are not separable | Ch. 107 |
| ResFinder and PointFinder | Database release plus gene or mutation identifier | Open | Split deliberately between acquired genes and chromosomal mutations; evaluate at the stated release | Ch. 107 |
| AMRFinderPlus | Database version plus hierarchy node | Open | Where a hit lands in the gene hierarchy decides whether the report names an allele, a family or nothing | Ch. 107 |
| WHO mutation catalogue | Catalogue edition | Open | Ships grading rules alongside the variant list; its predictive values derive from the sampling frame that built it | Ch. 107 |
| Phenotypic resistance reference sets | Per-study isolate collections with MICs | Open or Academic | The reference standard is imperfect and the clinical breakpoint moves, so genotype-to-phenotype accuracy is quoted against a named breakpoint version | Ch. 107 |
| Wastewater lineage-deconvolution references | Lineage definition set plus the reference barcode release | Open | Deconvolution is identifiable only up to the lineages in the barcode set; unrepresented lineages are absorbed by their nearest relative | Ch. 108 |

## Benchmark suites

Ch. 472 treats what each major benchmark measures and when one should be retired; Ch. 473 treats the baselines any of them must be read against. The index below gives the task and the split each ships with, which is the part that determines whether a reported number means anything.

| Benchmark | Task | Shipped split | Chapter |
|---|---|---|---|
| CASP, CAPRI | Prospective structure and complex prediction | Blind rounds against structures solved but unpublished at prediction time, which is why CASP and PDB-holdout numbers differ | Ch. 130, Ch. 233 (nucleic-acid track), Ch. 472 |
| CAMEO | Continuous weekly structure assessment | Rolling prospective over pre-release PDB targets; it measures routine performance rather than hard-target performance | Ch. 81, Ch. 365 |
| ProteinGym | Variant effect over deep mutational scans | Per-assay, with a contact-based and a random scheme; the assay is the grouping variable | Ch. 135, Ch. 472, Ch. 513 |
| FLIP | Protein fitness landscape generalization | Ships deliberately hard splits (one-versus-rest, low-versus-high) rather than random | Ch. 135 |
| CAFA | Protein function prediction | Time-split on GO annotation growth | Ch. 134 |
| Genomic Benchmarks | DNA sequence classification | Mostly random; the leakage audit of these tasks is in Ch. 14 | Ch. 14, Ch. 118, Ch. 471 |
| Nucleotide Transformer tasks, GUE | DNA model fine-tuning suites | Random or chromosome, task-dependent; see the leakage findings in Ch. 14 | Ch. 14, Ch. 117 |
| BEND | DNA model evaluation on annotation tasks | Chromosome holdout | Ch. 121, Ch. 122 |
| DART-Eval | Regulatory DNA model evaluation against sequence baselines | Includes the negative controls, which is its contribution | Ch. 124, Ch. 125, Ch. 444 |
| GIAB | Small-variant and SV calling accuracy | Benchmark regions plus stratification BEDs; outside them, accuracy is unmeasured | Ch. 47, Ch. 472 |
| CAMI | Metagenome assembly, binning and profiling | Simulated communities with known composition | Ch. 85, Ch. 472 |
| PertEval-scFM | Perturbation response prediction | Unseen perturbation, read against a mean-expression baseline | Ch. 472 |
| MoleculeNet | Molecular property prediction | Random by default; scaffold available and preferred | Ch. 158, Ch. 162 |
| Therapeutics Data Commons | Therapeutic ML tasks across ADMET, affinity and generation | Scaffold and cold-start per task | Ch. 161, Ch. 162 |
| PoseBusters | Docking and co-folding pose validity | Release-date test set with physical validity checks | Ch. 162, Ch. 165 |
| LIT-PCBA | Virtual screening with experimentally confirmed inactives | Target-wise, unbalanced as the assay found it | Ch. 164, Ch. 165 |
| MassSpecGym | Spectrum-to-structure annotation | Structural-similarity-aware | Ch. 80 |
| NovoBench | De novo peptide sequencing | Species and instrument holdout | Ch. 77, Ch. 472 |
| VCBench | Virtual cell model evaluation | Perturbation holdout | Ch. 439, Ch. 472 |
| DREAM challenges | Community prediction challenges across many tasks | Prospective, with a held-back test phase | Ch. 472 |
| OmicsBench | Multi-omics analysis agents | Task suite over curated datasets; the task and subtask counts differ from some secondary descriptions, so read the paper's own table | Ch. 467 |

## Split protocols by task

The protocols are developed in Ch. 14; this table is the lookup. Each row also names the control that detects leakage, because a split is only credible when the control has been run and reported (Ch. 473).

| Task | Split | Control to report |
|---|---|---|
| Protein function or property from sequence | Cluster at 30% identity with MMseqs2 or CD-HIT, split clusters | Nearest-neighbour-in-embedding baseline |
| Structure prediction, structure-derived function | CATH or SCOP superfamily, or Foldseek clustering | Template-copying baseline; release-date holdout |
| Remote homology detection | Family and clan holdout | Profile-method baseline |
| DNA sequence-to-function | Chromosome holdout plus a repeat-aware or k-mer-overlap check across the boundary | k-mer frequency features |
| Variant effect, clinical classification | Gene holdout; for clinical labels, gene plus submission date | Conservation-only and allele-frequency-only baselines |
| Single-cell cell-type transfer | Cell type and donor holdout, not cell holdout | Batch-mixing versus biology-conservation decomposition |
| Perturbation response | Unseen perturbation, and separately unseen combination | Mean post-perturbation expression across the training perturbations |
| Spatial expression prediction | Section and donor holdout | Spatial-autocorrelation baseline from neighbouring spots |
| Molecular property, affinity | Scaffold split as the floor, time split for prospective claims; report more than one | Nearest-neighbour by fingerprint similarity |
| Docking and pose prediction | Protein-clustered or release-date; never random over PDB codes | Pose-copying from the nearest holo structure |
| Retrosynthesis | Patent date | Template-frequency baseline |
| Metagenomic classification | Sample and genome cluster together | Composition-only baseline |
| Peptide identification, de novo sequencing | Species and instrument holdout; exclude library-derived peptides | Database-search baseline at matched FDR |
| Kinetic or mechanistic model fitting | Condition and dataset holdout | Profile likelihood over the fitted parameters (Ch. 253) |

## The provenance record

Every dataset entering a model needs the record Ch. 13 specifies: accession, release version, download date, checksum, reference assembly, annotation release, and the processing pipeline with its version. The index below is not that record and cannot substitute for it, because the identifier grammar is stable while the release contents are not.

Two checks belong in the record and are routinely omitted. The first is whether a label is measured or predicted, since predicted structures, imputed genotypes, inferred transcripts and automatic annotations all circulate in the same file formats as measurements (Ch. 13). The second is whether the pretraining corpus cutoff precedes the label cutoff, since a temporal split on labels alone leaves the sequence already seen (Ch. 14).

```python
import hashlib, json, datetime
from pathlib import Path

def dataset_record(path: str, accession: str, release: str,
                   assembly: str | None = None,
                   annotation: str | None = None,
                   label_origin: str = "measured") -> dict:
    """The minimum provenance record for a dataset entering a model.

    label_origin is 'measured' or 'predicted'; a predicted label that enters
    training and also appears in evaluation is leakage (Ch. 13, Ch. 14).
    """
    if label_origin not in {"measured", "predicted", "mixed"}:
        raise ValueError("label_origin must be measured, predicted or mixed")
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return {
        "accession": accession,
        "release": release,
        "retrieved": datetime.date.today().isoformat(),
        "sha256": h.hexdigest(),
        "bytes": Path(path).stat().st_size,
        "assembly": assembly,
        "annotation": annotation,
        "label_origin": label_origin,
    }

rec = dataset_record(__file__, accession="EXAMPLE", release="v1",
                     assembly="GRCh38", annotation="GENCODE v47")
print(json.dumps(rec, indent=2)[:200])
```
