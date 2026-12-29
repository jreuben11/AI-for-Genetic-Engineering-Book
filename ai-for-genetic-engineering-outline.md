# AI, Bioinformatics, and Cheminformatics for Genetic Engineering — Chapter Outline

A graduate / practitioner-level textbook spanning the full computational stack of genetic engineering: the bioinformatics that reads genomes, transcriptomes, proteomes and communities; the cheminformatics that handles the small molecules which control, supply and deliver engineered systems; the machine learning that models and writes biology; the closed loops that test designs in automated labs; and the governance that constrains the result.

**Prerequisites assumed:** linear algebra, probability, deep learning fundamentals (transformers, diffusion, flow matching, VAEs, RL), Python, comfort at a Unix shell. No prior molecular biology, organic chemistry or statistical mechanics assumed; Parts I, XV and XIX supply what is needed.

**Code convention:** every chapter carrying a method ships runnable code. Python/JAX for models and training; PyTorch where the reference implementation demands it; RDKit and ASE for chemistry; Rust for sequence indexing, k-mer and alignment kernels, graph traversal, and anything in the inner loop of genome- or library-scale search. Pipelines expressed in Nextflow. Datasets pinned by accession; all notebooks reproducible from a lockfile.

**Structure:** Parts I–II are shared foundations. Track A (III–XIII) reads biology. Track B (XIV–XVII) models and writes it. Track C (XVIII–XXIII) covers the chemical layer. Track D (XXIV–XXVIII) covers mechanism and energetics. Track E (XXIX–XXXVI) scales to networks, cells and organisms. Track F (XXXVII–XLIV) builds: parts, genomes, circuits and cells. Track G (XLV–LII) covers drug discovery end to end. Track H (LIII–LXIV) applies all of it to engineering, evaluation, translation, privacy and governance. Track I (LXV–LXVIII) is the anatomy track: shape, registration, anatomical genetics and form as a design target. Track J (LXX–LXXII) is the animals track: observing animals, organism function, and engineering with animals. Track K (LXXIII–LXXVI) is the developmental track: measuring development, models of fate and form, engineered development, and inference and design. Track L (LXXVII–LXXX) is the biophysics and biomechanics track: continuum and statistical mechanics, cells and tissues as mechanical systems, organ-scale mechanics, and learned physics. Each concept has one canonical chapter; other chapters cite it by number rather than restating it.

---
## Part I — Molecular Foundations for the Computational Reader

1. **The Central Dogma as an Information System** — DNA → RNA → protein as encoding, transcription, and translation; where the abstraction leaks (reverse transcription, ribozymes, prions, epigenetic inheritance).
2. **Genome Architecture** — chromosomes, genes, exons/introns, UTRs, repeats, transposable elements, pseudogenes, telomeres and centromeres; why 98% of the human genome is non-coding and what lives there.
3. **Transcriptional Regulation** — promoters, enhancers, silencers, insulators, transcription factors, the cis-regulatory code, chromatin accessibility, 3D genome organization (TADs, loops).
4. **RNA Biology** — splicing and alternative splicing, polyadenylation, RNA structure and stability, miRNA/siRNA, lncRNA, RNA modification.
5. **Protein Structure and Function** — primary through quaternary structure, folding thermodynamics, domains, allostery, catalysis and transition-state stabilization, post-translational modification.
6. **Cellular Systems** — signaling cascades, metabolism, cell cycle, differentiation and developmental programmes, cell types as attractor states.
7. **Classical Genetic Engineering** — restriction cloning, PCR, Gibson and Golden Gate assembly, plasmids and vectors, model organisms, selection markers, directed evolution.
8. **Measurement Technologies** — Sanger, short- and long-read sequencing, RNA-seq, ATAC-seq, ChIP-seq, Hi-C, Perturb-seq, mass spectrometry, cryo-EM; what each measurement is and what noise it carries.
9. **The Design–Build–Test–Learn Cycle** — the organizing loop of the field; where each cycle stage is time-bound, cost-bound, or data-bound, and which bottleneck each later Part attacks.

## Part II — Representation, Data, and Infrastructure

10. **Encoding Biological Sequence** — one-hot, k-mer, BPE and nucleotide tokenization, codon-aware schemes, reverse-complement equivariance, the tokenizer's effect on what a model can learn.
11. **Representing Structure** — coordinates, distance and contact maps, dihedrals, frames and SE(3) representations, pairwise representations, voxel and point-cloud encodings, graph representations of molecules.
12. **Representing Expression and Multi-omics** — count matrices, normalization and batch effects, pseudobulk vs single-cell, modality alignment, the compositional nature of sequencing counts.
13. **Public Data Resources** — GenBank/ENA/SRA, UniProt, PDB, AlphaFold DB, ENCODE, GTEx, gnomAD, ClinVar, UK Biobank and All of Us, Human Cell Atlas, CELLxGENE, PRIDE/MassIVE, MGnify, Tahoe-100M, OpenGenome2; licensing, access, and provenance.
14. **Data Quality, Leakage, and Splits** — homology-aware splitting (sequence identity clustering, structure-based splits), chromosome holdouts, temporal splits, cell-line vs primary-cell generalization; why random splits inflate every benchmark in this field.
15. **Label Noise and Assay Heterogeneity** — merging assays with different dynamic ranges, batch covariates, hierarchical and multi-task formulations, calibration across data sources.
16. **Compute Infrastructure for Genomic ML** — long-context memory budgets, sharding and sequence parallelism, mixed precision, activation checkpointing, FlashAttention-class kernels, streaming genome-scale datasets.
17. **Rust Tooling for Sequence Pipelines** — suffix arrays and FM-index, minimizers, SIMD alignment, zero-copy readers for FASTA/FASTQ/BAM/CRAM, graph data structures, Python bindings via PyO3.
18. **Reproducibility and Experiment Management** — pinned environments, workflow engines (Nextflow, Snakemake, WDL), nf-core conventions, containers, model and dataset cards, tracking wet-lab metadata alongside model runs.
19. **Hardware for Biological Computing** — GPU, FPGA and ASIC acceleration of alignment and assembly, processing-in-memory for raw signal analysis, pre-alignment filtering, specialized inference hardware, and the algorithm-architecture co-design literature.

---

# TRACK A — BIOINFORMATICS: READING BIOLOGY

## Part III — Sequence Analysis Foundations

20. **Pairwise Sequence Alignment** — Needleman–Wunsch and Smith–Waterman, affine and convex gap models, scoring matrices (PAM, BLOSUM), banded alignment, the wavefront algorithm, SIMD and GPU implementations.
21. **Database Search and Heuristic Alignment** — BLAST's seed-and-extend, DIAMOND and MMseqs2 at protein scale, sensitivity–speed trade-offs, profile methods (HMMER, HH-suite), iterative search.
22. **Multiple Sequence Alignment** — progressive and consistency-based methods, MAFFT/MUSCLE/Clustal, scaling to millions of sequences, structure-informed alignment (Foldmason), MSA quality and its downstream effect on every evolutionary model.
23. **Full-Text Indexes and Read Mapping** — suffix arrays, Burrows–Wheeler transform, FM-index, minimizers and syncmers, BWA-MEM2 and Bowtie2 for short reads, minimap2 for long reads, graph-aware mappers (vg giraffe, GraphAligner).
24. **Assembly Algorithms** — de Bruijn graphs, overlap–layout–consensus, string graphs, multiplex de Bruijn graphs for long accurate reads, repeat resolution, bubbles and superbubbles, linear-time superbubble identification.
25. **Raw Signal and Neural Basecalling** — nanopore signal physics, end-to-end neural basecalling from Chiron onward, Dorado model tiers (fast/HAC/SUP) and their measured effect on downstream genotyping accuracy, modified-base calling (5mC, 5hmC, 6mA), open GPU decoding (Openfish/Slorado), raw-signal mapping (RawHash2, Sigmoni), adaptive sampling.
26. **Quality Control and Preprocessing** — read-level QC metrics, adapter and quality trimming, duplicate marking, UMI handling, contamination screening, coverage uniformity, the failure modes QC is designed to catch.
27. **File Formats and Interchange** — FASTA/FASTQ, SAM/BAM/CRAM, VCF/BCF, GFA, BED/GFF3, AnnData/Zarr/HDF5; htslib and noodles; format-level performance and the cost of poor choices.
28. **Compression, Sketching, and Storage at Scale** — reference-based compression, CRAM internals, succinct data structures, MinHash and FracMinHash sketching (Mash, sourmash), k-mer databases, tiered storage and cost models for petabyte archives.

## Part IV — Genome Assembly and Reference Representation

29. **The Telomere-to-Telomere Era** — T2T-CHM13, the regions a linear reference omitted (segmental duplications, satellite arrays, rDNA, acrocentric short arms), and the data requirements for automated T2T assembly: high-coverage HiFi plus ultralong ONT plus Hi-C or parental short reads.
30. **Haplotype-Resolved and Diploid Assembly** — hifiasm phased assembly graphs and ultralong mode, Verkko's HiFi-built graph resolved with ONT reads, trio binning on parental k-mers (Meryl), Hi-C phasing, hybrid strategies; reported outcomes such as 20 of 46 HG002 diploid chromosomes assembled gaplessly at Q55-class accuracy.
31. **Scaffolding, Gap Filling, and Curation** — ntLink and Hi-C scaffolding, reference-guided scaffolding (RagTag), gap closure (QuarTeT), manual curation, the practical pipeline behind published diploid references.
32. **Assembly Evaluation** — contiguity (NG50) versus correctness, Merqury k-mer completeness and consensus QV, BUSCO, reference-free validation, error taxonomies, what a stated accuracy figure actually measures.
33. **Polishing and Neural Consensus** — Medaka, DeepConsensus, Dorado polish, bacterial and atypical-modification polishing models, when polishing introduces error.
34. **Pangenome Graph Construction** — minigraph, minigraph-cactus, PGGB; sequence graphs versus variation graphs, GBZ and GBWT indexes, node and path semantics, graph complexity control.
35. **Pangenome References in Practice** — the HPRC draft human pangenome reference, population-scale graphs (20 near-complete Japanese haplotypes, the Emirati T2T-level graph of 58 genomes, T2T-YAO), what a graph reference changes about coordinates, annotation, and reproducibility.
36. **Working with Graph References** — graph read mapping and genotyping, variant definition in a sequence graph, projection to linear coordinates, GPU-accelerated graph layout, visualization (ODGI, Bandage), tooling maturity gaps.
37. **Annotation and Non-Human Genomes** — structural annotation pipelines, protein-to-genome alignment (miniprot), pangene graphs for gene content, annotation liftover across assemblies; polyploid and highly heterozygous assembly, Earth BioGenome and Vertebrate Genomes Project pipelines, crop pangenomes.

## Part V — Variant Discovery and Interpretation

38. **The Variant Calling Problem** — germline calling as statistical inference, GATK HaplotypeCaller and local reassembly, joint calling and GVCFs, the transition from hand-built likelihood models to learned ones.
39. **Deep Learning Variant Callers** — DeepVariant's reframing of calling as image recognition over read pileups, its reported generalization across genome builds and mammalian species, Clair3, and the architectural lineage since.
40. **Long-Read Variant Calling** — PEPPER-Margin-DeepVariant, Dorado smallvar, chemistry-specific error profiles, phasing-aware calling, simplex versus duplex data.
41. **Hybrid and Multi-Technology Calling** — joint processing of long and short reads with a single network, shallow hybrid designs reported to match or surpass single-technology accuracy, cost–accuracy frontiers for clinical sequencing.
42. **Structural Variants** — deletions, duplications, inversions, translocations, mobile element insertions; caller landscape (Sniffles2, cuteSV, SVIM, Severus), assembly-based and graph-based SV discovery, why SV benchmarking remains unsettled.
43. **Somatic Variant Calling** — tumour–normal design, Mutect2 and Strelka2 as baselines, DeepSomatic's pileup-tensor CNN spanning Illumina, PacBio HiFi and ONT with reported gains over existing callers, ClairS, SomatiX, the CASTLE and CASTLE-panel benchmark resources, and the open problem of robust low-VAF detection.
44. **Tandem Repeats and Repeat Expansions** — STR and VNTR genotyping, repeat-expansion disorders, long-read repeat callers, basecalling-model dependence in homopolymers, short tandem repeats and low-complexity regions.
45. **Copy Number, Mosaicism, and Clonality** — CNV from coverage and allele balance, clonal haematopoiesis, single-cell CNV, detecting mosaic editing outcomes in engineered cell populations.
46. **Phasing, Imputation, and Reference Panels** — read-backed phasing (WhatsHap, HapCUT2), statistical phasing (SHAPEIT, Eagle), imputation (Beagle, Minimac, GLIMPSE), low-coverage designs, pangenome-aware imputation.
47. **Benchmarking Variant Calls** — GIAB truth sets and region stratifications, hap.py and truvari, difficult regions (MHC, segmental duplications, centromeres), reference bias and the reduction a pangenome graph provides.
48. **From Variant to Interpretation** — annotation (VEP, SnpEff), population filtering with gnomAD, ClinVar and the ACMG/AMP criteria, rare-disease prioritization, phenotype-driven ranking (HPO, Exomiser), diagnostic yield and the reanalysis problem.

## Part VI — Cancer Genomics and Tumour Evolution

49. **The Cancer Genome** — somatic mutation classes, driver versus passenger, tumour mutational burden, and the catalogues (COSMIC, TCGA, PCAWG, GENIE) with what each cohort can and cannot support.
50. **Mutational Signatures** — SBS, DBS and indel signature extraction by non-negative matrix factorization, reference versus de novo signatures, single-sample assignment and its instability, aetiology attribution, and HRD and mismatch-repair deficiency scores as clinical readouts.
51. **Driver Discovery** — background mutation rate models and the covariate problem, recurrence and hotspot methods, selection-based approaches applying dN/dS to somatic tissue, non-coding driver detection and its false-positive history, and cancer gene census curation.
52. **Clonal Architecture** — variant allele frequency and copy-number-aware clustering, subclonal reconstruction, purity and ploidy estimation, and the identifiability limits of deconvolution from bulk data.
53. **Tumour Phylogenetics** — reconstruction from multi-region and single-cell data, migration and seeding patterns, timing of mutational events relative to whole-genome doubling, and parallel evolution within a single tumour.
54. **Complex Structural Events** — chromothripsis, chromoplexy, breakage-fusion-bridge cycles, extrachromosomal DNA and its oncogene amplification, whole-genome doubling, and the reconstruction algorithms each requires.
55. **Liquid Biopsy and Residual Disease** — ctDNA fragmentomics and methylation-based detection, tumour-informed versus tumour-naive MRD assays, limit-of-detection modelling, clonal haematopoiesis as the dominant confounder, and the statistics of early-detection screening.
56. **Tumour Immunogenomics and Clinical Interpretation** — neoantigen calling pipelines, HLA typing and loss of heterozygosity, immune escape signatures, microenvironment deconvolution, and the evidence tiers that guide molecular tumour boards.

## Part VII — Transcriptomics and Single-Cell Bioinformatics

57. **Bulk RNA-seq** — splice-aware alignment (STAR) versus selective alignment and pseudoalignment (salmon, kallisto), transcript-level quantification, normalization (TPM, TMM, median-of-ratios), and the inferential consequences of each choice.
58. **Differential Expression** — negative-binomial models (DESeq2, edgeR), limma-voom, dispersion estimation, multiple testing, design matrices, power and replicate count.
59. **Transcript Assembly and Isoform Analysis** — StringTie, long-read isoform discovery (IsoQuant, FLAIR, Bambu), splicing quantification (rMATS, LeafCutter), full-length isoform annotation, novel-isoform validation.
60. **Single-Cell RNA-seq Preprocessing** — droplet and plate protocols, Cell Ranger and alevin-fry, empty-droplet calling, ambient RNA correction (CellBender, SoupX), doublet detection, QC thresholds and their effect on downstream conclusions.
61. **Normalization, Dimensionality Reduction, and Clustering** — scran pooling and sctransform, PCA, kNN graph construction, Leiden clustering and resolution selection, UMAP and t-SNE with the critiques of their geometry.
62. **Batch Correction and Atlas Integration** — Harmony, scVI/scANVI, scArches reference mapping, scIB benchmarking, constructing and querying atlas-scale references.
63. **Cell-Type Annotation** — marker-based and reference-based annotation (SingleR, Azimuth), LLM-assisted annotation and its error modes, cell ontologies, annotation validation.
64. **Single-Cell Multi-Omics** — scATAC-seq processing and peak calling, multiome and CITE-seq, modality integration (MOFA+, totalVI, MultiVI), cross-modality imputation, single-cell methylation and Hi-C.
65. **Trajectories and Dynamics** — pseudotime (Monocle3, PAGA, Palantir), RNA velocity and the published critiques of its assumptions, heritable barcode lineage tracing, metabolic labelling.
66. **Cell–Cell Communication and Niche Inference** — ligand–receptor databases and inference (CellPhoneDB, CellChat, NicheNet), confounding by abundance and expression depth, what an inferred interaction does and does not support.

## Part VIII — Spatial and Image-Based Omics

67. **Spatial Technologies** — image-based platforms (MERFISH, seqFISH, Xenium, CosMx) at single-cell or subcellular resolution with panels of hundreds of genes, versus sequencing-based platforms (Visium, Slide-seq, Stereo-seq) with whole-transcriptome coverage at spot resolution; the trade-off that drives every downstream method.
68. **Cell Segmentation** — Cellpose, StarDist and Mesmer; foundation-model encoders (SAM, VISTA2D/VISTA3D, CellViT++); Mask2Former-style decoupling of class prediction from mask generation; RNA2Seg combining staining and point-cloud transcript signals; segmentation as the dominant error source in spatially resolved transcriptomics.
69. **Deconvolution and Resolution Enhancement** — RCTD, cell2location, CARD, Tangram, SPOTlight, SPACEL, scResolve; Redeconve at single-cell rather than cell-type resolution; UniCell Deconvolve as a deconvolution foundation model; the benchmark of 18 methods across 50 datasets in which CARD, cell2location, Tangram and RCTD ranked consistently highest.
70. **Spatial Domains and Spatially Variable Genes** — SpaGCN, STAGATE, SEDR, BayesSpace; tissue-region segmentation; SVG detection; spatial statistics and autocorrelation.
71. **Spatial Foundation Models** — Nicheformer and CellPLM; SToFM's SE(2) transformer using the intercellular distance matrix as attention bias over SToCorpus-88M; tissue embedding fields (Laminar); multi-scale representation from cell to niche to tissue.
72. **Histology and Expression** — predicting spatial expression from H&E (sCellST, HEST-1k), visual-omics foundation models bridging histopathology and spatial transcriptomics, efficient large-panel inference, general-purpose computational pathology foundation models.
73. **Imaging and Microscopy Pipelines** — high-content screening, image-based morphological profiling (Cell Painting) as a perturbation readout, cryo-EM and cryo-ET processing, light-sheet and lattice data at scale, agentic microscopy tooling.

## Part IX — Proteomics, Metabolomics, and Structural Bioinformatics

74. **Mass Spectrometry Fundamentals** — the bottom-up workflow from digestion through LC-MS/MS, DDA versus DIA acquisition, precursor and fragment ion series, instrument classes and ion mobility.
75. **Database Search and Rescoring** — MaxQuant, Comet, MSFragger; target–decoy FDR; Percolator and deep-learning rescoring; end-to-end trained DDA models.
76. **Predicted Spectral Libraries and DIA** — Prosit and AlphaPeptDeep fragment-intensity prediction, retention-time and collision-cross-section prediction, DIA-NN and library-free DIA, timsTOF workflows.
77. **De Novo Peptide Sequencing** — from DeepNovo to transformer sequence-to-sequence models (Casanovo), graph formulations for missing fragmentation (GraphNovo), non-autoregressive decoding (π-PrimeNovo, π-HelixNovo), diffusion with explicit mass control (InstaNovo, DiffuNovo), retrieval-based decoding (ReNovo), semi-supervised training beyond search-identified spectra (SemiNovo), and XuanjiNovo trained on 100 million spectra from the billion-scale MassNet corpus; NovoBench as the comparison harness.
78. **Quantification and Statistics** — label-free and isobaric quantification, missing-value mechanisms and imputation, normalization, statistical testing, batch effects in large plasma-proteomics cohorts and the biomarker reproducibility literature.
79. **Post-Translational Modifications and Proteoforms** — open and modification-tolerant search, site localization scoring, crosslinking MS for structural constraints, top-down proteomics, immunopeptidomics and MHC ligand discovery.
80. **Metabolomics and Lipidomics** — untargeted LC-MS processing (XCMS, MZmine), feature detection and alignment, spectral library matching, machine-learning compound identification and structure elucidation from MS/MS, isotope tracing for flux.
81. **Structural Bioinformatics at Scale** — PDB curation and validation, structural alignment and search (TM-align, DALI, Foldseek), structure-based function transfer, mining AlphaFold DB and ESM Atlas, quality assessment of predicted models, structure-aware clustering of sequence space.
82. **Glycoinformatics and Glycoengineering** — glycan nomenclature and databases, glycosylation site and glycan structure prediction, glycopeptide identification from MS/MS, glycan-protein interaction modelling, and glycoengineering for antibody effector function and half-life.

## Part X — Metagenomics and Microbiome

83. **Metagenomic Study Design** — shotgun versus amplicon (16S, ITS), sequencing depth, host depletion, negative controls, contamination in low-biomass samples, longitudinal designs.
84. **Taxonomic Profiling** — k-mer classification (Kraken2, Bracken), marker-gene profiling (MetaPhlAn), joint amino-acid and DNA classification (Metabuli), post-hoc refinement (Taxometer), benchmark behaviour of classifiers across community types.
85. **Metagenome Assembly and Binning** — assemblers for complex communities; composition (tetranucleotide frequency) and co-abundance features; deep binners from VAMB through SemiBin2, CLMB, GenomeFace, graph-embedding and contrastive methods; TaxVAMB's semi-supervised bimodal VAE integrating taxonomy with intrinsic features; DNA-language-model features (DCVBin); CAMI2 benchmarking and the modest average accuracy gains that rigorous evaluation reports.
86. **MAG Quality and the Recovered Genome** — CheckM and CheckM2, completeness and contamination, single-copy genes, strain heterogeneity, MIMAG standards, long-read MAGs and circularized genomes.
87. **Functional Annotation of Communities** — gene calling, KEGG/eggNOG/CAZy annotation, pathway reconstruction, the persistently large unannotated fraction, metatranscriptomics and metaproteomics.
88. **Metagenomic Foundation Models** — gLM2 and mixed-modality pretraining; Nammu's bidirectional Mamba integrating protein and nucleotide sequence in a 20,000-token context over the OpenMetaGenome corpus, trained by curriculum and reported to beat a transformer baseline on taxonomic classification at every rank with ~37% fewer tokens; TaxDistill's distillation of genomic foundation models for annotation.
89. **Mining Metagenomes for Engineering Parts** — discovery of novel Cas effectors, thermostable enzymes, phage and anti-phage systems; biosynthetic gene cluster detection (antiSMASH, DeepBGC); structure-based mining at metagenome scale.
90. **Microbiome–Host Modeling** — compositional data analysis, disease-signature classification and its reproducibility problems, causal inference in microbiome studies, community-scale metabolic modelling, engineered consortia and biocontainment.
91. **Natural Product Discovery** — MS/MS molecular networking and dereplication, spectral libraries, biosynthetic gene cluster to structure prediction, strain prioritization, and linking metagenomic clusters to detected metabolites.
92. **Phage Biology and Therapy Design** — phage-host range prediction, receptor and defence system modelling, cocktail composition against resistance, phage genome annotation and engineering, and predictive design platforms.

## Part XI — Evolutionary and Population Genomics

93. **Phylogenetic Inference** — parsimony, distance and maximum likelihood (RAxML-NG, IQ-TREE), Bayesian inference (BEAST, MrBayes), substitution and partition models, model selection, bootstrap and concordance factors.
94. **Phylogenomics at Scale** — gene trees versus species trees, summary coalescent methods (ASTRAL), incomplete lineage sorting, pandemic-scale placement (UShER), neural approximations that accelerate tree and model inference under defined conditions.
95. **Comparative Genomics** — whole-genome alignment (Cactus), synteny and rearrangement analysis, conserved-element detection and Zoonomia-scale constraint estimates, ortholog inference (OrthoFinder), constraint as a prior for variant interpretation.
96. **Molecular Evolution and Selection** — dN/dS and codon models, selective sweeps, balancing selection, neutrality tests, deep-learning sweep and introgression detection.
97. **Coalescent Theory and Demographic Inference** — SMC-based methods (PSMC, MSMC, SMC++), site-frequency-spectrum methods, ancestral recombination graphs (tsinfer/tsdate, Relate, ARG-Needle) and ARG-derived summaries.
98. **Simulation-Based Inference in Population Genetics** — msprime, SLiM and stdpopsim as training-data generators; neural posterior, likelihood and ratio estimation; amortized inference; sequence-model formulations that reframe coalescence-time inference as translation; the GHIST tournament results and the standing question of robustness under model misspecification.
99. **Ancient DNA and Admixture** — damage patterns and authentication, low-coverage pseudohaploid calling, f-statistics and admixture graphs, qpAdm, archaic introgression mapping.
100. **Genome-Wide Association and Downstream Genetics** — GWAS methodology, mixed models (BOLT-LMM, REGENIE), fine-mapping (SuSiE, FINEMAP), colocalization with molecular QTLs, Mendelian randomization, polygenic scores and their portability across ancestries, biobank-scale pipeline engineering.
101. **Environmental DNA and Biodiversity Monitoring** — eDNA assay design and primer bias, reference database gaps, occupancy modelling from detection data, biodiversity metrics at scale, and conservation genomics applications.

## Part XII — Pathogen Genomics and Outbreak Response

102. **Genomic Surveillance Systems** — sampling design and its biases, sequencing in public health laboratories, turnaround constraints, metadata standards, and what a surveillance system can detect in principle.
103. **Lineage Definition and Nomenclature** — phylogenetic nomenclature systems and their curation, assignment tools and their disagreements, and pangenome-aware bacterial typing (MLST, cgMLST, wgMLST).
104. **Phylodynamics** — coalescent and birth-death models, molecular clock estimation and clock misspecification, effective reproduction number inferred from sequences, and BEAST-class inference with its convergence diagnostics.
105. **Transmission Reconstruction** — who-infected-whom inference, joint genomic and epidemiological models, within-host diversity and transmission bottlenecks, and the resolution limit of sequence-only reconstruction.
106. **Variant Risk Assessment** — antigenic cartography and escape prediction, deep mutational scanning of surface proteins, fitness inference from frequency trajectories, and the track record of real-time risk calls.
107. **Antimicrobial Resistance Prediction** — resistance gene and mutation catalogues, genotype-to-phenotype accuracy by drug and organism, rules-based versus learned classifiers, and clinical reporting standards.
108. **Environmental and Wastewater Monitoring** — wastewater quantification and lineage deconvolution, metagenomic biosurveillance, agnostic pathogen detection, and designing detection systems for the unknown.

## Part XIII — Genomic Prediction and Quantitative Genetics

109. **Quantitative Genetics Foundations** — additive and non-additive variance, narrow- and broad-sense heritability, breeding values, and relationship matrices built from pedigree versus from markers.
110. **Genomic Prediction Models** — ridge regression BLUP and GBLUP, single-step GBLUP, the Bayesian alphabet of priors, kernel and Gaussian process formulations, and why accuracy is bounded by trait architecture rather than by algorithm.
111. **Machine Learning for Complex Traits** — deep learning on genotypes, the repeated finding that penalized linear models match or exceed it for most traits, the conditions under which non-linearity demonstrably helps, and how to design that comparison honestly.
112. **Genotype-by-Environment Interaction** — reaction norms, multi-environment trials, envirotyping, and predicting performance in environments never sampled.
113. **Phenomics** — high-throughput sensor and UAV phenotyping, image-derived traits, temporal trait curves, and the measurement error that caps attainable prediction accuracy.
114. **Breeding Programme Design** — selection indices, optimal contribution selection, cycle time against accuracy, stochastic simulation of programmes, and genomic selection practice in livestock and aquaculture.
115. **Beyond Additive Prediction** — haplotype- and pangenome-based prediction, structural variants as predictors, causal-variant-informed models, and cross-population and cross-species transfer with its failure modes.

# TRACK B — MACHINE LEARNING: MODELING AND WRITING BIOLOGY

## Part XIV — Sequence Foundation Models: DNA and RNA

116. **Why Genomic Language Models** — self-supervision over evolutionary sequence as a substitute for scarce labels; the analogy to NLP and where it breaks.
117. **First-Generation Encoders** — DNABERT, Nucleotide Transformer trained across 850+ species, species-aware embeddings with manifold instance mixup (DNABERT-S); masked-LM objectives on genomic text; what multi-species pretraining buys.
118. **Long-Context Architectures** — the quadratic barrier; state-space and long-convolution alternatives (Hyena, StripedHyena-2, Mamba, Caduceus); hybrid attention/SSM stacks; retrieval-augmented genomic modeling (RAGenome); why functional elements and regulatory interactions spanning long distances force the context length up.
119. **Evo and Evo 2** — autoregressive modeling at single-nucleotide resolution to 1 Mb context, trained on OpenGenome2 across all domains of life at 7B and 40B scale with a faster 20B checkpoint at 40B-level performance; zero-shot variant effect prediction including BRCA1 pathogenicity; mechanistic interpretability analyses recovering exon–intron boundaries and other biological features.
120. **Supervised Genomic Track Prediction** — the Basenji/Enformer/Borzoi lineage; AlphaGenome's U-Net encoder → transformer → decoder predicting 5,930 human tracks across 11 output types at single-base resolution from 1 Mb of input, with a 2D pairwise splicing representation explicitly paralleling AlphaFold's pairwise residue track.
121. **Variant Effect Prediction** — coding versus non-coding variants, zero-shot likelihood scoring, supervised classifiers, lightweight probes on foundation-model embeddings (EVEE), integration with clinical interpretation frameworks.
122. **The Audit Literature** — reported blind spots of frontier gLMs: weakness on short-range signals such as codon-usage bias and a counter-intuitive drop on the most severe variants, enough for its authors to challenge zero-shot pathogenicity claims; benchmark leakage; deliberately trivial baselines that match or beat large models on perturbation and attention-interpretation tasks; how to read a capability claim.
123. **RNA Models** — RNA language models, secondary and tertiary structure prediction, splice-site prediction (SpliceAI and successors), translation efficiency, mRNA and UTR optimization for therapeutics.
124. **Epigenome Prediction** — chromatin accessibility, histone marks, methylation, TF binding; sequence-to-epigenome models and their use as oracles for downstream design; DART-Eval-style evaluation of regulatory representation.
125. **Scaling Laws and Data Regimes in Biology** — what scaling curves look like when the data are evolutionary rather than human-generated; redundancy, phylogenetic bias, compute-optimal protein and genomic model training, and the effective dataset size.
126. **Epitranscriptomics** — direct detection of RNA modifications from nanopore signal, antibody- and chemistry-based maps, m6A and pseudouridine prediction from sequence, and the functional consequences models attempt to capture.

## Part XV — Protein Foundation Models and Structure Prediction

127. **Protein Language Models** — ESM lineage, ProtTrans, ProGen; what masked and autoregressive objectives recover about structure and function; embeddings as transfer substrate and their measured limits.
128. **Evolutionary Couplings and MSAs** — direct coupling analysis, covariation as a structural signal, MSA-based versus single-sequence models, the shift away from alignments and what it costs.
129. **AlphaFold2 and the Structure Prediction Revolution** — Evoformer, structure module, recycling, pLDDT and PAE as uncertainty; what "solved" does and does not mean.
130. **All-Atom and Complex Prediction** — AlphaFold3, Boltz, Chai: proteins with nucleic acids, ligands, ions and modifications; diffusion-based structure heads; implications for engineering protein–DNA interfaces.
131. **Multimodal Protein Models** — ESM3 and the joint modeling of sequence, structure and functional annotation; generative sampling across modalities; function conditioning; enzyme-specific fine-tunes.
132. **Inverse Folding** — ProteinMPNN, LigandMPNN, ESM-IF; sequence design given a backbone; incorporating ligand and nucleic-acid context; recovery metrics versus experimental success.
133. **Stability, Solubility, and Expression Prediction** — ΔΔG prediction, aggregation propensity, codon optimization for expression, host-specific manufacturability, developability scoring.
134. **Function Prediction and Annotation** — EC number and GO term prediction, remote homology detection, annotating the unannotated fraction of sequence space, structure-aware annotation transfer.
135. **Fitness Landscapes** — deep mutational scanning, epistasis, landscape ruggedness, zero-shot versus few-shot fitness prediction, ProteinGym-style evaluation.

## Part XVI — Generative Design I: Proteins, Binders, and Enzymes

136. **The Generative Design Problem** — specifying a functional objective, the design-then-filter paradigm, in-silico success rate versus wet-lab success rate, the filtering stack and its circularity risks.
137. **Diffusion for Protein Backbones** — RFdiffusion: denoising over structure, motif scaffolding, symmetric oligomer design, unconditional and conditional generation.
138. **Atom-Level Generative Design** — RFdiffusion2's matching of unindexed catalytic residues to backbone positions over the diffusion trajectory, scaffolding all 41 active sites in a benchmark where prior deep-learning methods succeeded on 16; RFdiffusion3's free-atom diffusion generating structures in the context of ligands, nucleic acids and arbitrary non-protein atom constellations, with experimentally active designed enzymes.
139. **Flow Matching and Alternative Formulations** — FoldFlow, Dirichlet and discrete flow matching, score-entropy discrete diffusion, Riemannian formulations on SE(3), programmable generative models of protein space.
140. **Language-Model Generation of Proteins** — ProtGPT2, ProGen, conditional generation from family and function tokens, sampling strategies, diversity–quality trade-offs.
141. **De Novo Enzyme Design** — theozymes from quantum chemistry and chemical reasoning, catalytic pocket specification, RFdiffusion2 + LigandMPNN pipelines, pocket inpainting and enzyme inverse folding with ESM3, GENzyme and EnzymeFlow reaction-conditioned design, Riff-Diff; measured catalytic efficiency of designed enzymes and the remaining gap to natural ones.
142. **Binder Design** — targeting PD-L1, IL-2Rα, IL-7Rα, Tie2, InsulinR and similar; hotspot specification, BoltzGen-class universal binder design, in-silico affinity maturation, nanomolar binders from closed-loop campaigns.
143. **Steering and Alignment of Generative Protein Models** — classifier guidance, RL from oracle feedback, constrained decoding, preference optimization over design objectives, reward hacking of structural oracles.
144. **Protein–Nucleic Acid Interface Design** — designing DNA-binding proteins, zinc fingers and TALE-like modules, compact DNA-binding domains under 65 residues, programmable transcription factors and targeted effectors.
145. **From Design to Wet Lab** — gene synthesis, codon optimization, expression host choice, purification, the assays that actually falsify a design; reported attrition at each stage of the funnel.
146. **Protein Materials and Self-Assembly** — designed nanocages, filaments and two-component assemblies, symmetry-constrained design, nucleating and templating materials, and designed proteins as structural materials rather than catalysts or binders.

## Part XVII — Generative Design II: Regulatory DNA and Genome-Scale Writing

147. **The Design Space of Regulatory DNA** — promoters, enhancers, terminators, RBS and Kozak context, insulation; combinatorics and the sparsity of functional sequence.
148. **Predictive Oracles for Regulatory Activity** — MPRA-trained models, deciphering regulatory logic from 100 million random promoters, scATAC-trained accessibility models, cell-type-specific activity prediction, the multi-scale quantitative cis-regulatory code.
149. **Machine-Guided Cis-Regulatory Element Design** — machine-guided design of cell-type-targeting CREs, iterative deep-learning enhancer design exploiting condensed sequence grammar to exceed natural controls' specificity, cell-type-directed synthetic enhancers, CREsted for end-to-end enhancer modeling, explanation and design across tissues and species, and fine-tuned Borzoi applied to rare cell states.
150. **Generative Models of Regulatory DNA** — DNA-Diffusion, autoregressive generation of realistic regulatory DNA, Ctrl-DNA and constrained RL for cell-type-specific design, tunable-activity design via score-entropy discrete diffusion, RL for regulatory sequence design.
151. **Synthetic Promoter Engineering** — DeepSEED-style deep flanking-sequence engineering combining expert knowledge with learned models, prokaryotic versus eukaryotic design, dynamic range and leakiness, host portability.
152. **Genetic Circuit Design** — logic gates, toggle switches, oscillators, feedback controllers; part characterization, retroactivity and context effects, ML for part selection and composition.
153. **Genome-Scale Generation** — Evo 2 generating sequence at the scale of simple bacterial genomes, generative design of novel bacteriophages with genome language models, minimal genomes and whole-genome synthesis.
154. **Evaluating Generated DNA** — naturalness and likelihood metrics, motif-grammar checks, independent-oracle agreement, and the circularity problem when designer and evaluator share a model or a training set.

---

# TRACK C — CHEMINFORMATICS: THE CHEMICAL LAYER

## Part XVIII — Molecular Representation and Property Prediction

155. **Molecular Representation** — SMILES, SELFIES and InChI, molecular graphs, 2D and 3D descriptors, ECFP and other fingerprints, atom and bond featurization; what each representation makes learnable and what it hides.
156. **Chemical Space and Library Design** — enumerated versus make-on-demand space (ZINC-22, Enamine REAL Space), synthon-based enumeration, make-on-demand libraries now exceeding 10^12 compounds, diversity and coverage metrics, property and structural-alert filters.
157. **Classical QSAR and Molecular ML** — regression and classification on fingerprints, random forests and gradient boosting as persistent baselines, applicability domain, activity cliffs, and why scaffold splits are mandatory.
158. **Graph Neural Networks for Molecules** — message passing and directed MPNNs (Chemprop), equivariant GNNs, attention over molecular graphs, readout functions, and the conditions under which GNNs do and do not beat fingerprints.
159. **Chemical Language and Molecular Foundation Models** — SMILES transformers, ChemBERTa and MolFormer, pretraining objectives, multi-task fine-tuning, data-efficient fine-tuning via prototype-guided latent alignment, chemistry-adapted LLMs (Chemma fine-tuned on 1.28 million reaction question–answer pairs, SynAsk) and reaction foundation models (ReactionT5).
160. **Conformers and 3D Structure** — conformer generation (ETKDG, CREST), torsional diffusion, conformer ensembles as model input, and when 3D information actually improves a property model.
161. **ADMET and Safety Prediction** — solubility, permeability, metabolic stability, hERG and cardiotoxicity, hepatotoxicity, mutagenicity; multi-task QSPR and transfer learning, including adaptation to beyond-rule-of-five modalities such as degraders.
162. **Benchmarks and Evaluation in Molecular ML** — MoleculeNet and its critiques, Therapeutics Data Commons, Polaris, scaffold and time splits, and the gap between benchmark ranking and prospective performance.
163. **Uncertainty and Active Learning in Chemistry** — calibrated regression, conformal prediction on molecules, evidential models, active learning over chemical space, cost-aware compound selection.

## Part XIX — Structure-Based Design and Affinity Prediction

164. **Docking** — search algorithms and scoring functions (Glide, AutoDock Vina, DOCK, Rosetta), pose generation and rescoring, and the long-standing weakness of scoring functions at rank-ordering affinity.
165. **Machine-Learning Scoring and Pose Prediction** — learned scoring functions, geometric deep learning for binding structure (EquiBind, DiffDock), strategies for docking generalization, the dataset-bias and pose-memorization critiques, and PoseBusters-style physical validity checks.
166. **Co-Folding Models** — AlphaFold3, Boltz-1/1x/2, Chai-1 and Protenix; reciprocal protein and ligand conformational change rather than rigid docking; the Runs N' Poses benchmark; structural agreement across models as a proxy for prediction accuracy.
167. **The Affinity Prediction Problem** — Boltz-2's affinity regression and binary binding heads over an AlphaFold3-like backbone, reported to approach FEP-level accuracy orders of magnitude faster, against the counter-evidence: a BindingDB benchmark of 122 proteins and 277 ligands finding no measurable correlation and declining to establish state-of-the-art affinity prediction; an inter-protein scoring-noise benchmark concluding it predicts neither affinity nor binding probability correctly for selected actives; GPCR families unseen in training where backbones are accurate but ligand poses carry errors that limit reproduction of experimental affinity under FEP+; and a prospective Mac1 campaign over hundreds of complexes where affinity MAE beat a mean-IC50 baseline by roughly 0.2 kcal/mol while co-folding struggled to re-rank docking hit lists.
168. **Physics-Based Free Energy** — alchemical free energy, FEP+ and thermodynamic integration, MMPBSA and ESMACS, convergence and error estimation; the standard against which learned affinity models are measured.
169. **Ultra-Large Virtual Screening** — exhaustive docking at billion scale and its cost, ML-boosted and active-learning docking reporting thousand-fold cost reductions, synthon-based screening (V-SYNTHES) and Thompson sampling, evolutionary search in Rosetta (REvoLd), and hit rate as a function of library size.
170. **DNA-Encoded Libraries** — selection chemistry and sequencing readout, libraries in the 10^8–10^10 range, count denoising, generalizable binding models trained on DEL data (Hermes-class) and the open question of extrapolation beyond DEL chemistry, and DEL-initialized generative workflows against make-on-demand catalogs.
171. **Fragment-Based and Covalent Design** — fragment screening with growing and linking, crystallographic fragment campaigns, covalent warhead selection and reactivity prediction, residence time and kinetic selectivity.
172. **Selectivity and Polypharmacology** — off-target profiling, kinome-wide selectivity, proteome-scale prediction, safety panels, and designing for intentional polypharmacology.

## Part XX — Generative Chemistry

173. **The Generative Chemistry Problem** — unconditional versus target-conditioned generation, the inadequacy of validity/uniqueness/novelty metrics, and the shift toward synthesizability-aware and physically grounded evaluation.
174. **String and Graph Generative Models** — RNN and transformer SMILES generators, VAEs with latent-space optimization, autoregressive graph generation, GFlowNets for diverse candidate sampling.
175. **3D and Structure-Based Generation** — equivariant diffusion for pocket-conditioned design (TargetDiff, DiffSBDD, DecompDiff/DecompOpt, PILOT, DiffGui), flow-matching formulations (FlowMol3, FLOWR and FLOWR.root as a joint generation-and-affinity foundation model, perturbed flow matching for reduced sampling steps), Bayesian flow networks, scalable autoregressive 3D generation, and the four-paradigm taxonomy the survey literature has converged on.
176. **Flexible-Size and Trans-Dimensional Generation** — generative molecular morphing via unbalanced optimal transport, jump-diffusion and trans-dimensional flows, RL steering over those flows, learnable atom counts.
177. **Fragment, Linker, and Scaffold Operations** — fragment-based and autoregressive fragment diffusion, equivariant 3D-conditional linker design, scaffold hopping and scaffold-constrained generation, motif and geometry conditioning.
178. **The Physical Validity Problem** — PoseCheck's finding that 3D structure-based generative models produce unrealistic poses, steric clashes and strained torsions, physics-based refinement as a mandatory post-process, and RL that teaches diffusion models physics for valid docking.
179. **Synthesizability-Aware Generation** — retrosynthesis in the generation loop, synthon- and reaction-based generation, steerable and granular synthesizability control, and the measured trade-off against unconstrained generation.
180. **Multi-Objective Molecular Optimization** — potency, selectivity, ADMET and synthesizability simultaneously; Pareto methods, multi-objective guidance via importance sampling, exact energy-optimization alignment of target-aware diffusion models, RL and preference optimization over chemical objectives.
181. **Prospective Evaluation of Generative Chemistry** — what has actually been synthesized and assayed, hit rates reported from generative campaigns, clinical-stage AI-designed molecules, and how to read a "designed by AI" claim.

## Part XXI — Synthesis, Reactions, and Chemical Automation

182. **Reaction Representation and Data** — reaction SMILES and atom mapping, root-aligned SMILES, USPTO and ORDerly datasets, proprietary reaction corpora, and data quality as the field's binding constraint.
183. **Forward Reaction Prediction** — the Molecular Transformer and uncertainty-calibrated reaction prediction across pharma chemical space, template-based versus template-free approaches, regio- and stereoselectivity prediction.
184. **Single-Step Retrosynthesis** — template-based, template-free and semi-template methods; graph-to-graph and node-aligned approaches; iterative string editing; reasoning-driven models (RetroDFM-R); out-of-distribution generalization (RetroOOD); and the use of reaction precedents to extend prediction beyond training coverage.
185. **Multi-Step Synthesis Planning** — Retro* and neural-guided A*, Monte Carlo tree search, LLM-empowered AND-OR tree search (AOT*) and structured-memory agents (RetroAgent), double-ended goal-constrained bidirectional search, retro-fallback under uncertainty, synthesizability-aware planning (GuideRetro), and the "models matter" result that single-step quality dominates planner performance.
186. **Evaluating Synthesis Planning** — Syntheseus and the re-evaluation of published algorithms under common conditions, route quality versus solve rate, expert route assessment, and the gap between a solved search and a workable synthesis.
187. **Reaction Conditions and Yield** — condition recommendation, yield prediction and its reported ceilings, high-throughput experimentation datasets, reaction optimization as Bayesian optimization, self-optimizing flow chemistry.
188. **Enzymatic and Hybrid Routes** — biocatalytic retrosynthesis, planners that merge enzymatic and synthetic steps, enzyme–substrate compatibility prediction, cascade design.
189. **Automated Synthesis** — robotic platforms and flow systems, literature-to-protocol translation, multi-agent robotic chemistry, self-correcting laboratory control, and what chemistry-focused LLM platforms verifiably automate.

## Part XXII — Atomistic Simulation and Machine-Learned Potentials

190. **Classical Force Fields and Molecular Dynamics** — functional forms (AMBER, CHARMM, OPLS), parameterization, integrators and thermostats, solvation models, the accuracy–cost frontier.
191. **Enhanced Sampling and Free Energy** — umbrella sampling, metadynamics, replica exchange, alchemical transformations, Markov state models, ML-discovered collective variables.
192. **Quantum Chemistry Essentials** — DFT functionals and basis sets, coupled cluster as reference, what level of theory a dataset encodes, and why the reference method sets a learned potential's ceiling.
193. **Machine-Learned Interatomic Potentials** — descriptor-based potentials (GAP, ACE, moment tensor), equivariant message passing (SchNet, PaiNN, NequIP, MACE), higher-order features, and the design space of E(3)-equivariant atom-centred potentials.
194. **Universal and Foundation Potentials** — MACE-MP-0 and MACE-OFF, MACE foundations releases, graph atomic cluster expansion, UMA, PET-MAD, NEP89 across 89 elements, DPA4; fine-tuning and frozen transfer learning from pretrained embeddings; and property-specific foundation models for dipoles and anisotropic polarizabilities (MACE-MDP) and polarizable electrostatics.
195. **The Generalization Audit for Potentials** — cross-geometry and cross-functional transferability studies, surfaces, defects and nanowires as failure cases, whether uMLIP scaling laws are universal, evidential uncertainty and active rejection for reliable generalization, and lessons-from-the-trenches evaluation practice.
196. **Simulation in the Design Loop** — MD as a filter on designed proteins and ligands, stability and conformational-ensemble checks, ML potentials for reaction barriers and enzyme mechanism, and coupling simulation to generative models as a physics-grounded oracle.
197. **Quantum Computing for Chemistry and Biology** — mapping electronic structure to qubits, variational and phase-estimation algorithms, error correction requirements, published resource estimates for molecules of biological size, quantum machine learning claims, and a realistic assessment of the near term.

## Part XXIII — Chemistry at the Interface with Engineered Biology

198. **Small-Molecule Control of Genetic Systems** — inducible promoters and ligand-responsive regulators, chemically induced dimerization, degron and auxin systems, riboswitches; designing the chemistry and the genetic part together with the circuits of Part XVII.
199. **Engineered Receptors and Orthogonal Chemistry** — chemogenetics (DREADDs), engineered ligand–receptor pairs, bump-and-hole strategies, bioorthogonal chemistry and click labelling, unnatural amino acid incorporation.
200. **Targeted Protein Degradation** — PROTAC and molecular glue mechanism, ternary complex prediction and cooperativity, degradability prediction (DeepPROTACs, structure-informed ternary attention), linker-centric machine learning, target-conditioned generative degrader design (TACFormer, SynGlue, DeepDegradome), degrader ADMET; reported design hit-rate improvements from single digits to over a third and AI-designed preclinical candidates reaching sub-nanomolar DC50, set against the caveat that a predicted glue-induced structure establishes neither cooperativity nor selectivity nor degradation.
201. **Enzyme–Substrate and Biocatalysis Chemistry** — substrate scope and promiscuity prediction, transition-state modelling and theozyme construction, cofactor chemistry; the chemistry underpinning the enzyme design of Part XVI and the biocatalysis of Part LVI.
202. **Metabolite Chemistry and Pathway Feasibility** — reaction rule systems, retrobiosynthesis over metabolic space, thermodynamic feasibility and ΔG estimation, intermediate toxicity to the host, and metabolite identification linking back to the spectra of Part IX.
203. **Lipid and Polymer Chemistry for Delivery** — ionizable lipid structure–activity relationships, combinatorial lipid libraries, generative design of lipids and polymers, and formulation as the multi-objective chemical problem behind Part LIV.
204. **Oligonucleotide Chemistry** — backbone and sugar modifications, ASO and siRNA chemistry, conjugates such as GalNAc, mRNA cap and nucleoside modification, ML for modification-pattern optimization.
205. **Chemical Probes and Screening Biology** — probe quality criteria, target deconvolution from phenotypic screens, chemical genetics, proteomics-based target identification, and AI-driven antimicrobial discovery with its validation requirements.

---

---

# TRACK D — COMPUTATIONAL BIOCHEMISTRY: MECHANISM AND ENERGETICS

## Part XXIV — Protein Dynamics and Conformational Ensembles

206. **Beyond the Single Structure** — why one structure is insufficient when function arises from an ensemble; the post-AlphaFold dynamics problem; what experiments actually report (B-factors, NMR order parameters, HDX, room-temperature crystallography).
207. **Sampling Conformational Space with Physics** — adaptive sampling, Markov state models and metastable state decomposition, adaptive bandit MD, convergence diagnostics, and how much simulation is enough to claim a population.
208. **Generative Ensemble Prediction** — AlphaFlow's fine-tuning of AlphaFold2 with flow matching, ConfDiff over AlphaFold representations, eliciting alternative states by MSA subsampling and sequence clustering (AF-cluster, reduced-MSA AF2), AF2RAVE's physics-based sampling, state-specific protein–ligand complex prediction.
209. **Biomolecular Emulators** — BioEmu trained jointly on static structures, large volumes of MD and roughly 500,000 experimental stability measurements to approximately sample equilibrium distributions within a few GPU-hours, validated on domain motions, local unfolding and cryptic pocket formation; generative flow models (Gibbs) reported to reach MD-accurate ensembles and capture allosteric coupling and cryptic pocket opening without explicit supervision.
210. **Auditing Ensemble Predictors** — benchmarks reporting that BioEmu achieves Boltzmann-like distributions for small proteins and reproduces experimental observables, yet in some cases prefers higher-energy conformations over lower-energy ones and so does not reproduce a correct Boltzmann-weighted ensemble; limited improvement in ensemble docking; failure to capture side-chain-governed heterogeneity such as cryptic pocket opening in PlmII or transitions among metastable states in GlyT1; membrane-protein assessments where it samples rare states of six- and seven-pass proteins at a fraction of MD cost; and fold-switching proteins as the boundary case for the whole class.
211. **Hybrid Generative–Physics Workflows** — seeding MD from generated ensembles, BioEmu-augmented simulation combined with Markov state models to recover Boltzmann-weighted populations and statistically rigorous free energies, broader conformational coverage than reduced-MSA AF2 seeding, and test-time supervision of structure predictors on experimental density.
212. **Boltzmann Generators and Equilibrium Sampling** — invertible networks for many-body equilibrium sampling, equivariant flow matching, transferable models learned from backbone geometry, predicting equilibrium distributions for molecular systems, reweighting, and the distinction between sampling and likelihood.
213. **Cryptic Pockets and Allosteric Sites** — PocketMiner and AE-PocketMiner graph networks predicting cryptic pockets and their allosteric coupling, CryptoSite, P2Rank, DeepSite, BiteNet and TRAPP; protein-language-model allosteric site prediction (AlloPoc's dual-modality embeddings, AlloPED) and energy-landscape-guided explainable frameworks; CryptoBench and the difference between probing representational content and delivering a usable predictor.
214. **Dynamics as a Learned Representation** — dynamics-aware embeddings and conformational-ensemble alphabets (ENSEMBITS), world models for biomolecular dynamics (OriDynamics), learned coarse-grained dynamics, long-timescale surrogates, and causal inference of protein dynamics and kinetics.

## Part XXV — Energetics, Electrostatics, and Molecular Recognition

215. **The Thermodynamics of Binding** — enthalpy–entropy decomposition and compensation, solvation and the hydrophobic effect, structured water networks and displaceable waters, cooperativity and multivalency.
216. **Electrostatics and Protonation** — Poisson–Boltzmann and generalized Born, pKa prediction, protonation-state assignment as a silent error source in docking and MD, charge models, polarizable force fields.
217. **Binding Kinetics** — association and dissociation rates, residence time, transition-path sampling and milestoning, kinetic selectivity as an explicit design objective.
218. **Protein Stability and Folding** — folding thermodynamics, ΔG and ΔΔG measurement, megascale stability datasets, the relationship between predicted stability and measured function, cold and heat denaturation.
219. **Protein–Protein Interfaces** — hot spots and alanine scanning, interface energetics, coevolutionary signals of interaction, affinity maturation, and the tension between specificity and affinity.
220. **Protein–Nucleic Acid Recognition** — direct and indirect readout, DNA shape, specificity models, the energetics of transcription-factor binding and how they relate to the regulatory predictors of Part XIV.
221. **Membranes and Transport** — bilayer simulation, membrane protein insertion and orientation, permeation free energies, ion channels and transporters, coarse-grained membrane models.
222. **Free Energy Methods in Practice** — setup, convergence, error estimation and reproducibility; what a reported FEP ΔΔG does and does not establish; community blind challenges as the honest test.

## Part XXVI — Enzyme Mechanism and Catalysis

223. **Principles of Enzyme Catalysis** — transition-state stabilization, near-attack conformations, electrostatic preorganization, quantum tunnelling, and the standing controversy over dynamical contributions to catalysis.
224. **QM/MM Methods** — partitioning schemes, mechanical, electrostatic and polarizable embedding, QM region choice and its sensitivity, link atoms, levels of theory and their cost; the system-specific setup burden that motivates learned alternatives.
225. **Machine-Learned Reactive Potentials for Enzymes** — ML/MM with electrostatic embedding (EMLE) reproducing QM/MM free energy barriers to within about 0.5 kcal/mol and transferring across enzyme variants without retraining, including predicted barrier shifts on mutation; range-corrected Δ-machine-learning potentials and foundational models for enzyme classes, as in ΔNAzyme for nucleic acid enzymes trained with both Deep Potential and MACE architectures, where the equivariant many-body model showed the better transferability and supported fine-tuning to new systems with minimal data; multiscale frameworks learning the QM electrostatic response to the MM environment; pretrained universal potentials applied directly to enzyme reactions at 100k-atom scale; GPU infrastructure and continual learning for reactive potentials.
226. **Reaction Paths and Barriers** — minimum free energy paths, string and nudged-elastic-band methods, committor analysis, collective-variable selection including GNN-learned CVs, multidimensional free-energy surfaces, reactive datasets (Transition1x) and generalized reaction potentials.
227. **Interpreting Computed Barriers** — agreement and disagreement with experiment, sensitivity of barriers to level of theory and to conformational sampling, documented cases where a glycosylation barrier ranges across roughly 9 to 28 kcal/mol over 19 enzyme–substrate conformations and where a semiempirical method yields a barrier far below experimental estimates, and how to judge a published mechanism.
228. **Enzyme Kinetic Parameter Prediction** — kcat, Km and Ki from enzyme and reaction representations: CatPred's benchmarks of roughly 23k kcat, 41k Km and 12k Ki measurements with uncertainty quantification and markedly lower out-of-distribution accuracy for kcat and Ki than Km, UniKP, CataPro built on deliberately unbiased datasets after showing earlier models overfit, KcatNet's geometric learning for genome-wide prediction, MCKcat's cross-attention fusion of sequence and reaction fingerprints, DeepEnzyKat's adaptive expert ensembles; and the downstream use of predicted parameters in proteome allocation and genome-scale models.
229. **Mechanism-Informed Enzyme Engineering** — mutational effects on computed barriers, electrostatic preorganization as a design target, ancestral sequence reconstruction, mechanism-guided directed evolution, and reconciling computed mechanism with measured activity in the designs of Part XVI.
230. **Cofactors, Metals, and Radicals** — metalloenzyme modelling, spin states and multireference character, cofactor parameterization, radical and photoenzyme chemistry, excited-state methods.
231. **Enzymes for Sustainability** — plastic depolymerization and PETase engineering, carbon fixation and carbonic anhydrase, nitrogenase and its oxygen sensitivity, the computational campaigns mounted on each, and techno-economic coupling.

## Part XXVII — Nucleic Acid, Assembly, and Condensate Biophysics

232. **Nucleic Acid Structure and Mechanics** — duplex mechanics and persistence length, supercoiling, G-quadruplexes and non-canonical structures, nucleic acid force fields and their documented deficiencies.
233. **RNA Structure and Folding** — secondary structure thermodynamics, tertiary contacts, coarse-grained RNA models, the state of 3D RNA prediction, riboswitch conformational switching.
234. **Protein–RNA and Ribonucleoprotein Assemblies** — recognition modes, ribosome and spliceosome modelling, assembly pathways, and CRISPR effector conformational dynamics as the worked example feeding Part LIII.
235. **Chromatin Biophysics** — nucleosome structure and dynamics, DNA accessibility and mechanics, polymer models of chromatin, loop extrusion simulation, and how physical models relate to the accessibility predictors of Part XIV.
236. **Molecular Machines and Motors** — ATPases, helicases, polymerases and rotary motors, mechanochemical coupling, single-molecule observables and their simulation.
237. **Disordered Proteins** — conformational ensembles of IDPs and IDRs, residue-resolution coarse-grained models and the effect of tuning interaction range, ensemble generation restrained by SAXS and NMR, sequence–ensemble relationships.
238. **Condensates and Phase Separation** — polymer physics of liquid–liquid phase separation, direct-coexistence simulation, sequence-based propensity prediction combining coarse-grained simulation with active learning and applied proteome-wide, thermodynamic metrics that predict multicomponent phase diagrams in agreement with direct-coexistence simulation without training on free-energy or coexistence data, interpretable pLM-based classifiers separating self-separating from partner-dependent proteins and scoring disease variants, the thermodynamics–dynamics trade-off, and the design of synthetic condensates.
239. **Mechanobiology** — force transmission through the cytoskeleton, mechanosensitive channels and adhesions, force spectroscopy interpretation, mechanochemical coupling models, and simulation of force-dependent protein unfolding.

## Part XXVIII — Experimental Integration and Structure Determination

240. **Integrative Structural Biology** — combining crystallography, cryo-EM, SAXS, NMR, crosslinking and FRET restraints; Bayesian integrative modelling; uncertainty and resolution reporting standards.
241. **Crystallography and Density Interpretation** — refinement, multi-conformer and ensemble refinement, room-temperature and time-resolved crystallography, deep-learning model building.
242. **Cryo-EM Reconstruction** — particle picking and high-fidelity sorting (CryoSieve), ab initio reconstruction, resolution estimation, and deep de novo model building (ModelAngelo, DeepMainmast).
243. **Heterogeneity as Signal** — cryoDRGN's amortized variational autoencoder for continuous structural heterogeneity, 3D variability analysis and multi-body refinement as the statistical antecedents, cryoDRGN-AI's neural ab initio reconstruction of the assembling bacterial ribosome, the pre-catalytic spliceosome and the SARS-CoV-2 spike without prior pose estimation, cryoSTAR and CryoDyna deformation fields, Gaussian-mixture and deformable 3D-Gaussian parameterizations, DeepHEMNMA and MDSPACE normal-mode approaches, tomoDRGN and cryoDRGN-ET for tomography, and CryoBench as the evaluation harness.
244. **From Latent Space to Mechanism** — reading probabilistic conformational landscapes out of latent embeddings, extracting discrete states and continuous transitions, integrating cryo-EM densities with generated all-atom ensembles, and the inferential gap between a latent trajectory and a physical pathway.
245. **NMR, HDX, and Solution Methods** — chemical shift prediction, relaxation and order parameters, residual dipolar couplings, HDX-MS interpretation, SAXS/SANS, and ML-automated assignment and restraint generation.
246. **Fitting Models to Data** — maximum-entropy and Bayesian reweighting of ensembles against experiment, overfitting diagnostics, cross-validation of restraints, and reconciling experiments that disagree.

---

# TRACK E — SYSTEMS BIOLOGY: NETWORKS, CELLS, AND ORGANISMS

## Part XXIX — Quantitative Biochemistry and Kinetic Modelling

247. **Enzyme Kinetics Formalism** — Michaelis–Menten and its assumptions, cooperativity and Hill models, inhibition modes, allosteric models (MWC, KNF), and parameter identifiability from typical assay data.
248. **Kinetic Modelling of Pathways** — ODE models, rate law selection, ensemble modelling under parameter uncertainty, sensitivity and metabolic control analysis, and the interface with the constraint-based models of Part XXXI and the strain design of Part LVI.
249. **Thermodynamics of Metabolic Networks** — group and component contribution ΔG estimation, thermodynamic feasibility constraints, max-min driving force, concentration bounds, and infeasible pathways that look fine stoichiometrically.
250. **Stochastic and Spatial Biochemistry** — the chemical master equation, Gillespie simulation, noise in gene expression, reaction–diffusion models, molecular crowding and its effect on rates.
251. **Proteome Allocation and Resource Constraints** — enzyme-cost and proteome-constrained models, turnover numbers as inputs with their propagated uncertainty, growth laws, and the quantitative burden an engineered pathway imposes on a host.
252. **Signalling and Regulatory Dynamics** — feedback and feedforward motifs, bistability and oscillation, ultrasensitivity, parameter estimation from time-course data, model selection among competing topologies.
253. **Fitting, Identifiability, and Validation** — practical identifiability and profile likelihood, experimental design for parameter estimation, model discrimination, and the standard of evidence a published kinetic model should meet.


## Part XXX — Network Biology and Multi-Omics Integration

254. **Biological Networks as Objects** — protein–protein, metabolic, regulatory, signalling and genetic-interaction networks; topology measures and their routine overinterpretation; incompleteness and ascertainment bias in published interactomes.
255. **Network Inference from Data** — coexpression, information-theoretic and regression methods, causal structure learning, inference from interventional data, and the benchmark result that inferred networks rarely outperform simple baselines.
256. **Knowledge Graphs in Biology** — ontologies and pathway resources (GO, HPO, ChEBI, Reactome, KEGG), integrative graphs such as PrimeKG spanning twenty modalities, signed and directed representations that preserve activation versus inhibition, provenance and curation debt.
257. **Graph Representation Learning** — node and graph embeddings, heterogeneous and relational GNNs, signed heterogeneous architectures, and graph foundation models pretrained by self-supervision on biomedical knowledge graphs, as with SIGMA-KG and its FLASH signed heterogeneous network reported to match or beat nine unsigned, relational and signed baselines on mode-of-action, drug-induced clinical response and drug–drug interaction prediction without task-specific fine-tuning.
258. **Multi-Omics Integration** — early, intermediate and late integration; matrix factorization (MOFA+); intermediate graph integration carrying cross-omics regulatory signal with cross-omics attention (MultiGEOmics); explainable frameworks grounding integration in pathway and biodomain topology (GNNRAI, BioMGNN) and their patient-similarity branches.
259. **Pathway and Enrichment Analysis** — over-representation testing and GSEA, topology-aware methods, multiple testing and gene-set redundancy, and the statistical pitfalls that make enrichment the most misused instrument in the field.
260. **Module Detection and Network Medicine** — community detection, disease modules and network proximity, drug repurposing by network distance, multi-layer guilt-by-association and its failure modes.
261. **Agentic Multi-Omics Interpretation** — knowledge-grounded interpretation systems coupling a continuously updated graph to a modular toolchain and a multi-agent reasoner, as in BiOmics with a daily-updated graph of roughly 10.9 million nodes and 356 million relations; what grounding fixes and what it does not.

## Part XXXI — Logical, Constraint-Based, and Dynamical Modelling

262. **Boolean and Logical Models** — synchronous and asynchronous updating, attractors as phenotypes, model checking, continuous-time Boolean simulation via Gillespie-style methods (MaBoSS), and inferring logic from data.
263. **Rule-Based and Compositional Formalisms** — rule-based languages for combinatorial complexity (BioNetGen, Kappa), Petri net formalisms, process bigraphs and the architecture of compositional systems biology.
264. **Constraint-Based Modelling Revisited** — FBA variants, parsimonious and dynamic FBA, thermodynamic and enzyme-constrained formulations, community FBA, and the relationship to the strain design of Part LVI.
265. **Dynamical Systems Analysis** — fixed points and stability, bifurcation analysis, phase portraits, limit cycles, excitability; what a bifurcation diagram establishes that a time course cannot.
266. **Control Theory for Biological Networks** — controllability and observability, feedback control in synthetic circuits, integral feedback and robust perfect adaptation, control-theoretic design of genetic controllers.
267. **Model Reduction and Multiscale Coupling** — timescale separation and quasi-steady-state approximation, lumping, surrogate construction, and coupling ODE, stochastic and constraint-based layers within one simulation.
268. **Model Standards and Reproducibility** — SBML, CellML, SED-ML and COMBINE archives, BioModels, simulator registries and recommendation services (BioSimulators), and the measured state of published-model reusability.
269. **Parameter Estimation at Scale** — global optimization, Bayesian inference and ABC, simulation-based inference for mechanistic models, multiple shooting and curriculum strategies for stiff systems, identifiability revisited from Part XXIX.

## Part XXXII — Hybrid Mechanistic–ML Modelling

270. **The Hybrid Modelling Case** — why mechanistic structure plus learned components outperforms either alone on noisy, sparse biological data; grey-box modelling and its lineage in process engineering.
271. **Neural and Universal Differential Equations** — neural ODEs parameterizing the entire vector field versus UDEs of the form retaining known terms and learning only the uncertain ones; the reported UDE advantage when data are insufficient; and the published survey of current state and open problems for UDEs in systems biology.
272. **Physics-Informed and Operator Learning** — PINNs and residual penalties, scale-aware residuals for stiff biophysical dynamics, Fourier neural operators as fast surrogates for repeated simulation and parameter exploration.
273. **Training Hybrid Models** — stiffness and solver choice, adjoint sensitivity, multiple shooting, loss formulations for sparse noisy data, synthetic-data augmentation from mechanistic simulators, transfer learning across systems.
274. **Symbolic Regression and Model Discovery** — sparse identification of nonlinear dynamics, equation discovery and model selection under noise, and the gap between a recovered equation and a mechanism.
275. **Conditional and Personalized Hybrid Models** — conditional UDEs capturing population dynamics and interindividual variation, hybrid causal modelling, and personalized prediction for physiological time series such as platelet and glycemic dynamics.
276. **Interpreting Hybrid Models** — what a learned term means, extrapolation behaviour outside the training regime, uncertainty propagation, and the conditions under which a hybrid model supports a mechanistic claim at all.

## Part XXXIII — Whole-Cell and Multiscale Simulation

277. **The Whole-Cell Programme** — Crick's 1973 proposal of a complete solution of an organism, the 2012 *Mycoplasma genitalium* whole-cell simulation, and what a whole-cell model is actually for.
278. **Reconstruction and Parameterization** — assembling annotated genomes, proteomics, transcriptomics, metabolic maps, cryo-electron tomograms, chromosome contact maps and predicted structural proteomes into one model; where parameters come from and where they are invented.
279. **The E. coli Whole-Cell Model** — integrating regulatory interactions and kinetic reaction rates, mechanisms of growth-rate control, simulation across environmental conditions, and the whole-colony extension quantifying single-cell heterogeneity in antibiotic response.
280. **4D Whole-Cell Modelling** — the spatially resolved JCVI-syn3A model simulating the complete 105-minute cell cycle with expression of all 493 genes, kinetics of the entire metabolic network, ribosome biogenesis, DNA replication and dynamics, growth and division; the 20 nm resolution and microsecond-timestep autotroph extension adding spatial genetic information processing and carbon fixation.
281. **Simulation Engines and Composition** — Lattice Microbes, Vivarium's interface and engine for integrative multiscale modelling, BioSimulators, process-bigraph composition, and the practical problem of coupling heterogeneous solvers.
282. **Spatial Stochastic Simulation** — reaction–diffusion master equations, particle-based methods, crowding and localization effects, GPU and distributed implementations.
283. **Validating Large Models** — what counts as a successful prediction, reproducing inputs versus discovering emergent properties at the intersection of interacting processes, in-silico genetic and environmental perturbation screens, and the critique that simulating is not always understanding when model complexity obscures biology.
284. **Toward Whole-Cell Eukaryotes** — compartmentalization, chromatin and nuclear processes, organelle dynamics, the data and compute gaps, and the standing contest between mechanistic simulation and the learned virtual-cell models of Part LV.

## Part XXXIV — Multicellular, Tissue, and Organism Systems

285. **Agent-Based Multicellular Modelling** — off-lattice physics-based simulators (PhysiCell over BioFVM), lattice frameworks (CompuCell3D, Morpheus), subcellular element models, and choosing a formalism to fit a question.
286. **Coupling Scales in Tissue Models** — PhysiBoSS-style embedding of stochastic Boolean signalling inside agent-based cells, mechanics coupled to signalling, and the seven standing challenges in multiscale modelling of multicellular tissues.
287. **Performance for Tissue Simulation** — GPU and multi-GPU agent-based simulation with learned workload balancing, FLAMEGPU-class frameworks, real-time interaction, and the cell-count and microenvironment-size limits that bound every published study.
288. **Morphogenesis and Pattern Formation** — reaction–diffusion patterning, positional information, mechanical feedback, growth and remodelling, jamming transitions, and developmental programmes simulated as the design targets of Part LXIV.
289. **Tumour and Immune Systems Modelling** — agent-based tumour growth in 3D microenvironments, hypoxia and nutrient gradients, immune infiltration, integration of multiplexed imaging with multiscale models, and phenotype conversion in therapeutic T-cell efficacy.
290. **Microbial Communities and Ecosystems** — community metabolic modelling in time and space (COMETS), cross-feeding and interaction inference, spatial structure, stability and invasion, and designed consortia feeding Part LVI.
291. **Physiological and Organ-Scale Models** — PBPK, organ and circulatory models, organ-on-chip calibration, whole-body metabolism, and bridging molecular models to physiology.
292. **Agents That Build Models** — autonomous generation, execution and refinement of virtual tissue models (MorpheusAI-class systems), search over model space, and the verification problem for machine-authored mechanistic models.
293. **Organoid and In-Vitro Model Informatics** — imaging-based phenotyping, cross-line and cross-batch variability, differentiation quality control, comparison of organoid states against primary tissue atlases, and model selection for a given question.

## Part XXXV — Neurotechnology and Connectomics

294. **Connectomics as a Data Problem** — serial-section EM volumes, petabyte-scale alignment, the shift from manual tracing to automated reconstruction, and what a wiring diagram does and does not explain.
295. **Automated Reconstruction** — flood-filling and affinity-based segmentation, split and merge error taxonomies, proofreading workflows and their human cost, and completed connectomes from fly brain to mammalian cortical volumes.
296. **Synapses and Cell Types** — synapse detection and polarity assignment, neurotransmitter prediction from ultrastructure, morphological and transcriptomic cell typing, and reconciling the two taxonomies.
297. **Neural Activity Analysis** — calcium imaging segmentation and deconvolution, high-density electrode spike sorting, dimensionality reduction of population activity, and latent dynamical models.
298. **Neural Foundation Models** — pretraining across sessions, animals and modalities, transfer to unseen recordings, brain-wide activity prediction, and the benchmark question of what counts as generalization.
299. **Genetic Tools for Neural Circuits** — cell-type-specific enhancers and promoters drawn from the regulatory models of Part XIV, CNS-tropic capsid engineering from Part LIV, and computational design of optogenetic and chemogenetic actuators and sensors.
300. **Interfaces and Decoding** — neural decoding models, closed-loop stimulation, speech and motor BCI performance metrics, and the engineering and ethical constraints that bound them.

## Part XXXVI — Translational Systems Biology and Digital Twins

301. **Quantitative Systems Pharmacology** — model scope from molecular pathway through cell and tissue to whole body, target engagement and biomarker chains, calibration against clinical trial data, and QSP's established position in pharmacometrics.
302. **Virtual Patients and Virtual Populations** — generating plausible parameter sets, virtual patient matching to individual data, VPop-based versus digital-twin-based analysis, and how to tell the difference between a model and a digital twin.
303. **Digital Twins in Practice** — immuno-oncology twins and the lessons drawn from mechanistic QSP, imaging-driven patient-specific tumour forecasting, QSP digital patient twins used for in-silico translation in rare disease, and an honest accounting of which published twins meet the definition.
304. **In-Silico Clinical Trials** — trial simulation, virtual control arms from historical and real-world data, dose and regimen optimization, patient stratification, small and rare populations, multi-agent QSP–PBPK platforms, and the regulatory status of model-based evidence.
305. **QSP Meets Machine Learning** — ML surrogates for QSP models, learned virtual-population generation, hybrid QSP–ML prediction, and the current integration landscape between the two communities.
306. **Causal Inference Alongside Mechanism** — target trial emulation from real-world data versus mechanistic trial simulation, what each estimates and from what data, their respective maturity in drug development, and when a causal estimate and a simulated trajectory should be expected to agree.
307. **Systems Approaches to Engineered Therapeutics** — modelling cell-therapy expansion and persistence, gene-therapy dose–expression–response chains, immunogenicity dynamics, dynamic labelling and decision-support instantiations, and connecting the delivery models of Part LIV to clinical endpoints.

---

# TRACK F — SYNTHETIC BIOLOGY: PARTS, GENOMES, CIRCUITS, AND CELLS

## Part XXXVII — Parts, Devices, and Design Abstraction

308. **The Engineering Abstraction** — parts, devices and systems; the promise of modularity and its persistent failure in living hosts; context dependence as the field's defining obstacle.
309. **Part Characterization and Registries** — standard units and reference measurements, interlaboratory reproducibility, the iGEM registry and its data quality, SBOL and design-data exchange.
310. **Genetic Design Automation** — Cello-class circuit compilers, logic synthesis to DNA sequence, constraint-driven part selection, design rule checking, and round-tripping from specification to construct.
311. **Promoter, RBS, and Terminator Engineering** — tunable expression, RBS calculators and their measured accuracy, insulators and ribozyme buffers, terminator strength, and the sequence-to-activity predictors of Part XVII deployed as design tools.
312. **Chassis and Host Engineering** — standard hosts and their quirks, genome-reduced strains, landing pads and integration site selection, host-specific part portability.
313. **Burden, Load, and Resource Competition** — proteome and ribosome competition, retroactivity between modules, growth feedback destabilizing otherwise sound circuits, burden biosensors and load-aware design.
314. **Measurement and Debugging** — absolute units and calibration, flow cytometry versus plate readers, single-cell variation, failure diagnosis, and the debugging loop that most published circuits do not report.

## Part XXXVIII — DNA Synthesis, Assembly, and Genome Writing

315. **Chemical DNA Synthesis** — phosphoramidite chemistry, array-based synthesis, error rates and length limits, oligo pools, cost curves and where they have stopped falling.
316. **Enzymatic DNA Synthesis** — template-independent polymerases as the next-generation route; TdT with reversible terminators, TdT–nucleotide conjugates, and terminator-free kinetically controlled strategies; structure-guided TdT redesign reducing aggregation-prone regions to reach gram-per-litre soluble expression with high polymerization efficiency and writing fidelity; digital-microfluidic end-to-end writing; and secondary-structure stalling as the underexplored bottleneck.
317. **Assembly Methods** — Gibson, Golden Gate and MoClo hierarchies, yeast homologous assembly, in-vivo recombination, error correction, and verification sequencing strategies.
318. **Designing Synthetic Genomes** — refactoring and recoding, removal of mobile elements and introns, tRNA relocation, stop-codon swaps, codon compression, and the trade-off between fidelity to wild type and future programmability.
319. **Building Synthetic Chromosomes** — the Sc2.0 programme, having delivered functional synthetic versions of all sixteen native yeast chromosomes plus a tRNA neochromosome and brought a fully synthetic eukaryotic cell within reach; the bug-discovery, redesign and chromosome-repair cycle; precise compaction of large repeat regions; pan-genome neochromosomes assembled from diverse strain sequences; and the assembly limits the consortium documented.
320. **SCRaMbLE and Programmed Genome Evolution** — symmetrical loxP site design as an embedded diversity generator, inducible recombination for rearrangement and minimization, combining SCRaMbLE with CRISPR deletion to trim a synthetic chromosome, and rearrangement as a discovery tool that has turned up unexpected biology.
321. **Genome Writing Beyond Yeast** — viral and bacterial genome synthesis, genome transplantation, synthetic mammalian chromosomes, proposed synthetic human genome efforts, and the governance questions they hand to Part LXIII.

## Part XXXIX — DNA Nanotechnology and Molecular Computing

322. **Structural DNA Nanotechnology** — tile assembly and the origami method, scaffold routing, staple design, and the sequence design problem underlying all of it.
323. **Design Tools and Simulation** — caDNAno and scadnano, automated wireframe and polyhedral design, coarse-grained simulation with oxDNA, thermodynamic validation, and design-to-yield prediction.
324. **Dynamic DNA Systems** — toehold-mediated strand displacement, seesaw gates, compilation of chemical reaction networks to DNA, and leak and kinetics modelling.
325. **Molecular Computing** — DNA logic circuits and molecular neural networks, winner-take-all classifiers, computation embedded in diagnostics, and the throughput and reusability limits.
326. **DNA Data Storage** — codec design matched to synthesis and sequencing error profiles, indexing and random access, consensus reconstruction from noisy reads, scaling economics, and the dependency on enzymatic synthesis from Part XXXVIII.
327. **Hybrid Nano-Bio Systems** — nanostructure-templated protein assembly, DNA-based sensors and nanodevices, delivery vehicles, and interfaces to the synthetic cells of Part XLI.

## Part XL — Circuit Design and Dynamics

328. **Logic and Combinatorial Circuits** — transcriptional logic gates, layered circuit composition, orthogonal repressor families, CRISPR-based logic, fan-out and signal matching between layers.
329. **Memory and State** — toggle switches, recombinase-based memory and state machines, DNA writing as a recording medium, counters and lineage recorders.
330. **Dynamic Circuits** — oscillators, pulse generators, incoherent feedforward adaptation, band-pass detectors, and population-level synchronization.
331. **Feedback Control in Cells** — integral feedback and robust perfect adaptation, antithetic controllers, and the control theory of Part XXXI realized in genetic hardware.
332. **RNA Devices** — riboswitches, ribozymes, toehold switches, RNA logic, guide-RNA regulation, translational control, and the design tools that predict their behaviour.
333. **Protein-Level Circuits** — protease-based circuits, degron and phospho-signalling networks, protein switches and allosteric sensors, and the speed advantage of post-translational computation.
334. **Circuit Characterization and Model-Guided Tuning** — parameterizing circuit models from part data, predicting composite behaviour, and why the gap between simulated and measured circuit performance remains the field's core unsolved problem.

## Part XLI — Cell-Free Systems and Synthetic Cells

335. **Cell-Free Expression** — lysate and PURE systems, all-*E. coli* TXTL, energy regeneration, batch and continuous formats, yields and cost.
336. **Prototyping and Rapid Iteration** — circuit and pathway prototyping in TXTL ahead of in-vivo transfer, quantitative description in bulk versus liposomes, and transfer fidelity between cell-free and cellular contexts.
337. **Cell-Free Biosensors and Diagnostics** — freeze-dried paper-based sensors, toehold-switch diagnostics, field deployment, limits of detection, and regulatory status.
338. **Bottom-Up Synthetic Cells** — lipid and polymer vesicle compartments, microfluidic fabrication of polymersomes, encapsulated TXTL as a synthetic cytoplasm, membrane protein insertion and selective permeability, and ATP synthesis coupled to downstream protein production as a step toward self-sustaining operation.
339. **Growth, Division, and Replication** — chemically defined synthetic cells capable of growth and replication, genetically encoded feeding between populations, complete synthetic cell cycles under selection, and the distance remaining to self-reproduction coupled with evolution.
340. **Top-Down Minimal Cells** — JCVI-syn3A and relatives, essential and quasi-essential gene sets, and the complementarity between genome minimization and bottom-up construction.
341. **The SynCell Roadmap** — community consensus on direction, biofoundries and funding programmes, the standing assessment that the field remains far from the initial conditions needed to boot a bottom-up synthetic cell, and defensible criteria for claiming one.

## Part XLII — Orthogonality and Expanded Chemistry

342. **Principles of Orthogonality** — insulation from host regulation, crosstalk measurement, orthogonal polymerases and ribosomes, and running parallel information channels inside one cell.
343. **Genetic Code Expansion** — orthogonal aminoacyl-tRNA synthetase/tRNA pairs, amber suppression, engineered eRF1 and optimized expression for multi-site incorporation in mammalian cells, efficiency and context dependence, and codon usage as a previously unrecognized determinant of incorporation efficiency at non-native codons.
344. **Multiple and Mutually Orthogonal Codes** — mutually orthogonal PylRS/tRNA pairs, quadruplet codons and unnatural base pairs, blank codons established by recoding, the genetic encoding of two distinct noncanonical amino acids in an animal, and chimeric synthetase/tRNA families with distinct amino-acid binding pockets.
345. **Genomically Recoded Organisms** — removal of all endogenous TAG codons, recoded hosts as platforms for multi-site nonstandard amino acid incorporation, in-vivo selection of orthogonal translation systems from metagenomic libraries in a recoded strain, and the fitness costs of recoding.
346. **Noncanonical Monomer Chemistry** — beyond α-L-amino acids to β-amino acids and α,α-disubstituted residues, tRNA display for high-throughput synthetase screening without requiring monomers to be ribosomal substrates, flexizyme-mediated reprogramming, and autonomous ncAA biosynthesis coupling metabolic engineering to orthogonal translation machinery.
347. **Xenobiology** — xeno nucleic acids, alternative base pairs, non-canonical backbones, and orthogonal genetic systems as simultaneously a capability and a containment strategy.
348. **Applications of Expanded Chemistry** — site-specific conjugation, photo-crosslinking and bioorthogonal handles, proximity labelling, expanded-chemistry enzymes and therapeutics, connecting to the chemistry of Part XXIII.

## Part XLIII — Mammalian and Therapeutic Synthetic Biology

349. **Mammalian Gene Expression Control** — CRISPR-based synthetic transcription platforms built from characterized guide RNA libraries, synthetic operator motifs and transcriptional activators giving predictable and tunable expression; dosage-invariant control; and epigenetic silencing as the recurring failure mode.
350. **Synthetic Receptors** — synNotch mechanism and modularity, MESA and GEMS, and phosphorylation-driven receptors (Phos-SynR) that convert ligand-dependent association into transcriptional output through an engineered bacterial phosphotransfer module designed to minimize crosstalk with endogenous mammalian signalling; trade-offs across protease-dependent and phosphorylation-dependent platforms.
351. **Receptor Circuits and Feedback** — the absence of intrinsic regulation in synNotch and CAR platforms, engineered orthogonal microRNA negative feedback giving antigen-responsive self-limiting control, and tunable autonomous regulation of receptor activity.
352. **Programmable Cell Therapies** — logic-gated CARs, synNotch-driven CAR and cytokine programmes, antigen-density discrimination, safety switches, and the manufacturing constraints that shape circuit choice.
353. **Multicellular Communication and Consortia** — orthogonal synthetic communication via secreted multidomain coiled-coils, three-population AND logic, receptor cascades distributing genetic load across engineered cell lines, and designed microbial and mammalian consortia.
354. **Synthetic Development and Tissue Engineering** — material-to-cell signalling through synthetic receptors, spatial control of differentiation in multicellular constructs, synthetic morphogen systems, organoid patterning, and the link to the tissue models of Part XXXIV.
355. **Living Therapeutics and Diagnostics** — engineered bacteria and probiotics, tumour-targeting strains, in-vivo biosensing, gut-resident recorders, and the clinical and regulatory path for a living device.

## Part XLIV — Evolution, Robustness, and Containment

356. **Evolutionary Instability** — mutational escape from engineered burden, circuit breakage over generations, measuring evolutionary robustness, and designing for persistence rather than peak performance.
357. **Continuous Directed Evolution** — PACE applied to proteases, polymerases and base editors, PANCE for lower-stringency campaigns, OrthoRep's orthogonal error-prone replication delivering roughly hundred-thousand-fold mutational acceleration on user-selected genes without raising the genomic mutation rate, automated continuous evolution coupling OrthoRep to eVOLVER, and feedback-controlled evolution platforms.
358. **Evolution as a Design Tool** — evolving multigene pathways and whole circuits rather than single parts, compartmentalized partnered replication, and combining computational design with continuous evolution instead of choosing between them.
359. **Biocontainment** — auxotrophy and synthetic dependencies, kill switches and their measured escape frequencies, genetic firewalls via recoding and xeno nucleic acids, semantic containment, and escape rate as the only honest metric.
360. **Biosafety by Design** — intrinsic containment versus extrinsic controls, layered safeguards, horizontal gene transfer risk, environmental release modelling, and the connection to Part LXIII.
361. **Open Problems in Synthetic Biology** — the composition problem, context dependence, the predictability gap between designed and measured behaviour, scale-up from circuit to organism, and what would have to change for genetic engineering to become engineering in the full sense.

---

# TRACK G — COMPUTATIONAL DRUG DISCOVERY: FROM TARGET TO CLINIC

## Part XLV — Target Identification and Validation

362. **The Target Hypothesis** — what a target is, mechanism of action, modality fit, the historical record of confident target calls that failed in the clinic, and why target choice dominates programme risk more than any downstream optimization.
363. **Human Genetics as Target Evidence** — GWAS and rare-variant burden testing, Mendelian randomization, allelic series, human loss-of-function knockouts; the finding that drug mechanisms with human genetic support are roughly 2.6 times more likely to reach approval, which is the core rationale for genomics-driven target identification, and the limits of that statistic.
364. **Computational Target Prioritization** — ML models trained on curated GWAS loci, graph attention over gene–disease links (GATher-class), evidence-aggregation platforms, disease-specific multi-modal frameworks with dedicated benchmarks (TargetPro and TargetBench), and the central reading that AI is most useful connecting heterogeneous evidence — human genetics, multi-omics, perturbation data, imaging, literature, clinical records, structure — into testable hypotheses rather than discovering a target by itself.
365. **Druggability and Tractability** — pocket detection and ligandability, the large undrugged fraction of the proteome, ensemble druggability predictors (DrugnomeAI), modality-specific tractability, and the contribution of the cryptic pockets of Part XXIV.
366. **Functional Genomics for Validation** — CRISPR knockout, CRISPRi/a and base-editing screens, dependency maps, isogenic models, orthogonal perturbation, and the recurring discordance between genetic and pharmacological validation.
367. **Target Profiling and Liability Prediction** — proteome-scale activity prediction across hundreds of human targets (ProfhEX-class platforms with hundreds of models), off-target interaction identification, anti-target avoidance, and building the safety hypothesis alongside the efficacy hypothesis.
368. **What Validation Can and Cannot Establish** — AI ranks thousands of candidate proteins by evidence weight in hours rather than months, while genetics and bench experiments remain what actually decide; translational-potential prediction, the model-organism gap, and the evidence a target package should carry before capital is committed.

## Part XLVI — Aging, Longevity, and Geroscience

369. **Aging as a Computational Problem** — the hallmarks framework and its testability, aging as a rate rather than a state, cross-sectional versus longitudinal designs, and the endpoint problem that shapes every study in the field.
370. **Epigenetic Clocks** — first-generation methylation clocks, phenotypic-age and mortality-trained clocks, pace-of-aging estimators, technical reliability and batch sensitivity, and the critique that a clock measures its training labels rather than aging itself.
371. **Multi-Omic and Functional Aging Measures** — transcriptomic, proteomic and metabolomic clocks, organ-specific aging estimates, imaging-derived age, functional and frailty indices, and concordance between measures.
372. **Genetics of Longevity** — longevity and healthspan GWAS with their replication record, Mendelian randomization for aging traits, comparative genomics of long-lived species, and the statistical power problem intrinsic to the phenotype.
373. **Cellular Senescence** — senescence signatures and their heterogeneity, SASP characterization, senolytic target identification, and distinguishing senescence from adjacent arrested states computationally.
374. **Reprogramming and Rejuvenation** — partial reprogramming dynamics, trajectory models separating identity loss from age reversal, safety modelling of oncogenic risk, and in-silico screening of reprogramming regimes.
375. **Intervention Discovery and Evaluation** — drug-repurposing signatures for geroprotection, model-organism intervention programmes and their measured effect sizes, trial design for aging endpoints, and the evidentiary standard a geroprotective claim must meet.

## Part XLVII — Hit Discovery to Development Candidate

376. **The Small-Molecule Campaign** — stage gates from hit to lead to candidate, target product profiles, and where each computational method from Track C actually enters.
377. **Hit Finding Strategies Compared** — HTS, DELs, fragment screening, ultra-large virtual screening and generative design side by side on hit rate, chemotype diversity, IP space and cost per validated hit; the expansion of accessible chemistry by orders of magnitude as the trend reshaping the whole stage.
378. **Hit Triage and Artefact Filtering** — aggregation, reactivity and assay interference, frequent hitters, orthogonal confirmation, dose–response quality, and the computational filters that catch each class.
379. **Lead Optimization** — matched molecular pairs, Free–Wilson and QSAR in practice, scaffold hopping, bioisosterism, property-based design, and what the medicinal chemist's objective function actually contains.
380. **Structure-Guided Optimization** — SAR by structure, water displacement, selectivity through structural divergence, resistance mutation anticipation, and practical deployment of the affinity methods of Parts XVI and XXII.
381. **Multiparameter Optimization in Practice** — potency against permeability against clearance against selectivity; desirability functions and their arbitrariness; prospective MPO performance versus retrospective fit.
382. **Candidate Selection and the Design Record** — preclinical candidate criteria, backup series, the information a programme should hold before nomination, and audit trails for computationally designed molecules.

## Part XLVIII — Biologics: Antibodies and Protein Therapeutics

383. **Antibody Structure and Formats** — IgG architecture and CDR loops, VHH and scFv, bispecifics and multispecifics, Fc engineering, and format choice as a design constraint rather than a downstream detail.
384. **Repertoires and Antibody Representation** — the Observed Antibody Space and repertoire sequencing, antibody-specific language models, humanness scoring, germline assignment, and why general protein language models underperform on CDRs.
385. **Antibody Structure Prediction** — CDR-H3 as the standing hard case, antibody-specific predictors, antibody–antigen co-folding, and the accuracy threshold that separates interpretation from design.
386. **De Novo Antibody Design** — epitope-conditioned generation replacing library screening: SE(3) diffusion backbones (IgDiff), unified generative sequence frameworks (IgCraft), joint atomic modelling (JAM) for VHH and scFv, Germinal's epitope-directed CDR generation, Chai-2 as the first model reported to design antibodies at double-digit success rates, Origin-1 integrating epitope-conditioned all-atom structure generation with paired CDR design and co-folding-based scoring, validated by cryo-EM at 3.0–3.1 Å with DockQ 0.73–0.83 and extended by AI-guided affinity maturation, OFAntibody as a unified framework reaching bispecific formats, and compact generative LLMs with agentic evaluation (sdAbs-LLM).
387. **The Honest State of De Novo Antibodies** — published binding success rates still in the single-digit to low-double-digit percentages; the instructive case of a designed VHH that met its biochemical design criteria while cryo-EM revealed a markedly different binding orientation than the model predicted; and what a reported success rate must specify — targets, epitope novelty, attempts per target, assay — to mean anything.
388. **Affinity Maturation and Specificity** — AI-guided maturation, polyreactivity and off-target binding, epitope binning, species cross-reactivity for toxicology, and escape resistance for anti-infectives.
389. **Developability** — aggregation, viscosity, thermostability, chemical liabilities and expression titre; protein-language-model developability assessment shown to support real industrial discovery pipelines both through supervised property prediction and through unsupervised screening on sequence perplexity; and the residual gap between computed developability and manufacturing reality.
390. **Beyond Antibodies** — enzyme and cytokine therapeutics, engineered scaffolds, fusion proteins, half-life extension, and antibody–drug conjugates with their payload and linker design problems.

## Part XLIX — Peptides, Oligonucleotides, and New Modalities

391. **The Modality Decision** — matching modality to target biology and tissue, intracellular versus extracellular targets, and the distinct computational question each modality poses.
392. **Peptides and Macrocycles** — cyclic peptide design, membrane permeability as the central obstacle, conformational ensembles in the chameleonic regime, mRNA display paired with computational design, and generative macrocycle design.
393. **Oligonucleotide Therapeutics** — ASO and siRNA target site selection, off-target hybridization prediction, modification patterns from Part XXIII, and delivery-limited tissue reach.
394. **RNA-Targeting Small Molecules** — RNA structure as a target, pocket definition in RNA, selectivity against the transcriptome, and the evidentiary bar this field has repeatedly struggled to clear.
395. **Targeted Degradation and Induced Proximity** — the design problems carried forward from Part XXIII, ternary complex modelling and cooperativity, degrader-specific developability, and molecular glues against targets without pockets.
396. **Cell and Gene Therapies as Drugs** — potency assays and release criteria, dose–expression–response chains, durability and redosing, and the models that sit between the engineering of Track F and the clinic.
397. **Combination and Polypharmacology Strategies** — synergy prediction and its reproducibility problems, dose–response surfaces, resistance modelling, and designing combinations rather than stumbling onto them.

## Part L — Immunology, Vaccines, and Immunogenicity

398. **Computational Immunology Foundations** — MHC class I and II binding and presentation prediction, TCR and BCR repertoire analysis, HLA population coverage, and the data biases carried by every epitope predictor.
399. **Epitope Prediction and Antigen Selection** — linear and conformational B-cell epitopes, cytotoxic and helper T-lymphocyte epitopes, conservancy across genotypes, antigenicity and allergenicity scoring, and the known weakness of conformational epitope prediction relative to linear.
400. **Reverse Vaccinology and Multi-Epitope Design** — proteome-wide antigen mining, epitope string assembly with linkers and adjuvants, population coverage analysis, and structural plus immune-simulation evaluation of constructs.
401. **mRNA Vaccine Design** — codon adaptation index optimization, UTR and Kozak selection, secondary structure and minimum free energy, target accessibility, modified nucleosides, encoded adjuvants and trafficking signals, and unified protocols spanning epitope selection through construct optimization.
402. **Reading the In-Silico Vaccine Literature** — the large and fast-growing body of immunoinformatics papers reporting predicted antigenicity, stability, docking and simulated immune responses for multi-epitope constructs; what in-silico immune simulation does and does not evidence; and the experimental steps that must follow before a construct is a candidate rather than a design.
403. **Immunogenicity of Therapeutics** — anti-drug antibodies, T-cell epitope content in biologics, deimmunization and tolerogenic design, and immunogenicity risk assessment for engineered proteins and capsids feeding Part LIV.
404. **Cancer Immunotherapy Targets** — neoantigen prediction and its measured validation rate, tumour antigen selection, TCR engineering and cross-reactivity safety, and the link to the cell-therapy circuits of Part XLIII.

## Part LI — Safety, Toxicology, and Clinical Pharmacology

405. **In-Silico Toxicology** — structural alerts, QSAR for genotoxicity under the ICH M7 framework for impurities, read-across, and the boundary of regulatory acceptance for computational toxicology.
406. **Secondary Pharmacology and Organ Toxicity** — hERG and proarrhythmia under CiPA, hepatotoxicity, nephrotoxicity, phospholipidosis, and the predictive ceiling imposed by mechanism heterogeneity.
407. **Mechanistic Safety Modelling** — pathway-level toxicity models, adverse outcome pathways, organ-on-chip calibration, and linking molecular initiating events to clinical findings.
408. **Pharmacokinetics and PBPK** — ADME modelling, tissue partitioning, transporter and metabolism prediction, drug–drug interactions, and first-in-human dose projection.
409. **PK/PD and Dose Selection** — exposure–response, target engagement biomarkers, receptor occupancy modelling, therapeutic index, and model-informed drug development as practised.
410. **Translational Prediction** — allometric scaling and its documented failures, animal-to-human translation, humanized models, and the systematic reasons preclinical efficacy does not transfer.

## Part LII — Clinical Development and the Evidentiary Record

411. **Biomarkers and Patient Stratification** — predictive versus prognostic biomarkers, companion diagnostics, multi-omic stratification, and the validation burden a biomarker must carry before it guides a decision.
412. **Machine Learning in Clinical Trials** — site and patient selection, eligibility screening from records, endpoint and dropout prediction, digital endpoints, adaptive designs, and the regulatory expectations attached to each.
413. **Real-World Evidence** — EHR and claims analysis, confounding and bias, target trial emulation from Part XXXVI, external control arms, and the circumstances under which regulators have accepted them.
414. **Drug Repurposing** — signature-based and network-based repurposing, the base rate of progression, why most computational repurposing claims stop at the publication, and the designs that have actually worked.
415. **The Clinical Record of AI-Derived Drugs** — the first cohort analysis reporting roughly 80–90% Phase I success against historic averages nearer 40–65%, with Phase II around 40% and so in line with historical norms; an independent 2026 analysis of 129 AI-enabled therapeutics across 69 companies as of March 2026 reporting 77.8% Phase I and 19.5% Phase II success, with oncology at 57.3% of assets and small molecules at 79.8%, and few programmes clearing Phase 2; and the audit that reconstructed and extended the original cohort to 107 candidates followed to November 2026, where Phase I success ranged from 64% to 90% depending on how failures were counted, positive Phase II results from 48% to 67%, the clearest Phase I excess over expectation sat on targets of already-approved drugs and became indistinguishable from expectation once programmes silent for two years were counted as failures, and progression to Phase III or approval was 33% against a 32% industry median.
416. **What the Record Implies** — compressed preclinical timelines as the demonstrated contribution; the explicit caution from a Phase 2a report that AI-discovered drugs have experienced similar levels of Phase 2 failure as non-AI-discovered drugs; the thinness of Phase III and approval evidence; the definitional problem of what "AI-discovered" denotes across wildly different computational paradigms; and the study designs that would settle the question rather than restate it.
417. **Regulatory Science for AI Itself** — software as a medical device, model lifecycle and change control, documentation and transparency expectations, evidence standards for model-derived claims in submissions, and the difference between a qualified tool and an accepted result.

# TRACK H — ENGINEERING, EVALUATION, AND GOVERNANCE

## Part LIII — Genome Editing and Its Predictive Models

418. **CRISPR Mechanisms** — Cas9, Cas12a, Cas13, PAM requirements, R-loop formation, DSB repair pathways (NHEJ, MMEJ, HDR), the determinants of editing outcome.
419. **On-Target Activity Prediction** — from rule-based scores to CNNs and transformers; DeepCRISPR-style multi-modal models combining sequence with chromatin accessibility; interpretable models and per-nucleotide attribution over the 20-nt spacer.
420. **Off-Target Prediction** — mismatch- and indel-tolerant models (CRISPR-Net's recurrent-convolutional scoring, CRISPR-M's multi-view network), BERT-based paired guide–target scoring, Elevation-class site-level and aggregate risk, physically informed models (piCRISPR), genome-wide candidate site search.
421. **Joint On/Off-Target Optimization** — multi-task models predicting efficacy and off-target propensity together, the GC-rich motifs that raise both, CRISPGen-style conditional latent diffusion with dual-critic RL for multi-objective guide design.
422. **Experimental Ground Truth** — GUIDE-seq, CIRCLE-seq, CHANGE-seq and its reported genetic and epigenetic effects on genome-wide activity, DISCOVER-seq, targeted deep sequencing; how assay choice shapes the label distribution and therefore the model.
423. **Benchmark Integrity in Off-Target Prediction** — leakage across published datasets, free baselines that match learned models, what conformal selection can and cannot certify, finite-sample cohort requirements for safety claims.
424. **Repair Outcome Prediction** — indel spectrum prediction (inDelphi, FORECasT and successors), microhomology scoring, HDR efficiency, designing for a specific repair product.
425. **Base Editing** — cytosine and adenine base editors, bystander editing, editing windows, sequence-context models of efficiency and purity, RNA off-target effects.
426. **Prime Editing** — pegRNA architecture, PBS and RT template design; OptiPrime's mechanism-based decomposition into per-step pseudo-rate models predicting efficiency and mismatch-repair effects, with PE3 nicking-guide and twinPE outcome prediction; navigating the high-dimensional pegRNA search space.
427. **Epigenome Editing** — dCas9 effectors, CRISPRi/CRISPRa, targeted methylation, durability of epigenetic edits, AI-driven precision design of epigenetic editors and their delivery.
428. **Large-Scale and Structural Editing** — recombinases, integrases, bridge RNAs and programmable recombination, prime-editing-assisted integration, transposon-based insertion; computational target-site selection and verification sequencing.
429. **Nuclease Engineering** — discovering and engineering Cas orthologs from metagenomes, compacting effectors for delivery, engineering PAM specificity, protein-language-model-guided nuclease variants, closed-loop nuclease engineering campaigns.

## Part LIV — Delivery

430. **The Delivery Bottleneck** — why delivery rather than editing limits most in-vivo programmes; tropism, immunogenicity, dose, manufacturability.
431. **AAV Capsid Engineering with ML** — comprehensive capsid fitness landscapes, deep diversification by machine learning, protein-language-model fitness prediction, Fit4Function multi-trait libraries analysing 201,426 variants, diffusion models guided by viability predictors, RL-guided generative pLMs for diverse de novo capsids, and ML-assisted directed evolution reporting large gains in EV-AAV manufacturing and encapsulation efficiency.
432. **Tissue Targeting and Barrier Crossing** — engineering capsid–receptor interactions to cross the blood–brain barrier, retinal and muscle tropism, AI-guided capsids with improved nonhuman-primate retinal transduction, cross-species transfer of engineered tropism.
433. **Lipid Nanoparticles** — ionizable lipid design, deep-learning-accelerated clinical-stage formulation screening, organ-selective targeting, ML on barcoded high-throughput screens.
434. **Non-Viral and Protein Delivery** — virus-like particles, engineered delivery peptides, ML-guided peptide-targeted vectors for tissue-specific non-coding RNA knockdown, ribonucleoprotein delivery.
435. **Immunogenicity Prediction** — MHC binding and presentation prediction, T-cell and B-cell epitope prediction, pre-existing immunity to capsids and effectors, deimmunization of designed proteins.

## Part LV — Cellular, Tissue, and Organism Models

436. **The Virtual Cell Programme** — what a virtual cell would have to predict, the priorities-and-opportunities framing, the Virtual Cell Challenge as a Turing test, the CZI benchmarking-and-evaluation recommendations.
437. **Single-Cell Foundation Models** — scGPT, Geneformer, scFoundation, Universal Cell Embeddings, GeneCompass, CellVQ; pretraining objectives, gene and count tokenization, parameter-scaling results.
438. **Perturbation Response Prediction** — GEARS-class graph methods, STATE's set-based transition model, PerturbNet, neural optimal transport, diffusion and flow-matching formulations (scDiVa, scDFM, PerturbDiff), autoregressive models (MaxToki), cellular world models (AlphaCell, Lingshu-Cell), adapters over foundation models (PertAdapt).
439. **The Benchmarking Reckoning** — simple linear baselines and single-PCA controls matching or exceeding deep perturbation models; zero-shot evaluations exposing scFM limitations; VCBench's seven capability dimensions across five foundation models; immune-aware generalization benchmarks on primary cells; the delta-gap critique separating global correlation from genuine perturbation-effect recovery; Systema-style evaluation beyond systematic variation.
440. **Designing Perturbation Experiments** — Perturb-seq and CRISPRi/a screen design, combinatorial perturbation selection, active learning over perturbation space, budget allocation, harmonized resources (scPerturb, PerturBase).
441. **Gene Regulatory Network Inference** — correlation and information-theoretic methods, causal inference from interventions, dynamical and ODE-based models, benchmark pitfalls and the gap between inferred and mechanistic networks.
442. **Cell Fate and Differentiation** — reprogramming factor discovery, Waddington landscapes, in-silico design of differentiation protocols, validating a predicted fate transition.
443. **Developmental Programmes and Morphogenesis** — from genotype to body plan: morphogen gradients, Hox logic, patterning as a computational process, learned models of developmental dynamics, agentic charting of in-vivo maturation trajectories.
444. **Genotype-to-Phenotype at Organism Scale** — polygenic architecture, fine-mapping of non-coding associations, mechanistic interpretation via regulatory models, cross-species comparative genomics, morphometrics as a phenotype representation.

## Part LVI — Metabolic Engineering and Biomanufacturing

445. **Genome-Scale Metabolic Models** — stoichiometric reconstruction, FBA and its variants, automated reconstruction (CarveMe, ModelSEED, RAVEN), quality control with MEMOTE.
446. **Strain Design Algorithms** — OptKnock-class bilevel optimization, growth-coupled design, knockout and activation target identification, high-throughput search (FastPros), graph learning over GEMs for growth-coupled gene-deletion prediction (GraphGDel).
447. **Hybrid Mechanistic + ML Modeling** — combining GEMs with learned predictors (ART and EVOLVE pipelines), kinetic models with learned parameters, ML-assisted model refinement, community-scale metabolic modeling.
448. **Combinatorial Pathway Optimization** — large design spaces, gradient-boosted and ensemble titer predictors, exploration–exploitation balance in strain recommendation, reported improvements such as 137% p-coumaric acid gains over a parent strain, and ML4SD-style active-learning DBTL over GEM scores.
449. **Foundation Models for Metabolism** — heterograph foundation models (Canopy), reaction and pathway embeddings, transfer across hosts and products.
450. **Enzyme Discovery and Biocatalysis** — retrobiosynthesis and pathway search, enzyme–reaction matching, generative AI for proficient industrial biocatalysts, cofactor engineering, thermostability, experimental feedback loops that improve both enzyme and model.
451. **Host and Chassis Selection** — model versus non-model hosts, yeast biodiversity, ML for host–pathway compatibility, genome reduction, non-conventional organisms.
452. **Bioprocess Optimization** — media design, fed-batch and continuous process control, soft sensors, RL for process control, scale-up and scale-down modeling, techno-economic coupling.

## Part LVII — Optimization, Active Learning, and the Closed Loop

453. **Black-Box Optimization over Sequences** — the problem statement, discrete search spaces, batch and budgeted settings, the distinction between search and generation.
454. **Bayesian Optimization in Biological Design** — Gaussian processes on sequences and embeddings, deep kernels, acquisition functions, batch acquisition, trust regions.
455. **Active Learning and Experimental Design** — uncertainty versus diversity sampling, information-theoretic acquisition, cost-aware design, measuring sample efficiency honestly.
456. **Offline and Model-Based Optimization** — design from fixed datasets, conservative objective models, distribution shift away from the training manifold, the extrapolation problem.
457. **Reinforcement Learning for Design** — policy-gradient sequence design, constrained RL for multi-objective targets, reward model specification, reward hacking of learned oracles.
458. **Machine-Learning-Guided Directed Evolution** — library design, regression on measured fitness, round-over-round gains, comparison against classical directed evolution, where the method's advantage is real.
459. **Multi-Objective Design** — Pareto fronts over activity, specificity, stability, manufacturability and immunogenicity; scalarization versus explicit front estimation; preference elicitation from experimentalists.
460. **Simulated DBTL Studies** — in-silico DBTL cycles as a testbed for method comparison; the measured effect of library size, experimental budget and model configuration on outcome across pathway topologies.

## Part LVIII — Automated Laboratories and Agentic Systems

461. **Biofoundries** — liquid handling, acoustic dispensing, cloud labs, standardized protocols, LIMS, the physical throughput envelope.
462. **Self-Driving Labs** — closed-loop autonomous experimentation, orchestration architectures (ChemOS 2.0, MCP-based controllers such as NIMO), minimal-working-example testbeds, the gap between demonstration and generalization.
463. **AI-Native Biofoundries** — cloud–edge architectures orchestrating the full DBTL cycle from natural language, MCP-based agent-to-instrument integration, active learning coupled to automated execution, autonomous enzyme-engineering campaigns.
464. **Agents at the Bench** — grounding agents in lab robotics, closed-loop molecular design cycles reaching single-digit nanomolar binders for cancer targets, measurement-grounded safe and resource-efficient experimentation frameworks, semantic representations for agentic self-play in automated laboratories.
465. **Multi-Agent Scientific Systems** — co-scientist architectures for hypothesis generation, multi-agent systems for automating discovery, literature-grounded ideation, domain research-collaborator agents, teacher-audited multi-agent prediction systems.
466. **LLM Agents for Bioinformatics Analysis** — Biomni, K-Dense, Finch, ToolsGenie, GenoMAS and code-driven analysis agents; what they automate across standard omics pipelines and where they break.
467. **Benchmarking Analysis Agents** — PromptBio-Bench on end-to-end analysis and its accuracy decline with task difficulty; OmicsBench's 784 expert-reviewed short- and long-horizon tasks across six data-intensive domains, with campaigns averaging hours of work and hundreds of tool calls, on which no agent solved half; BixBench3, LAB-Bench and LabBench2, BioAgent Bench, GenoTEX, single-cell omics agent frameworks with their 50-task 18-metric design; failure-mode discovery pipelines surfacing agents substituting their own statistical filters or answering from memory.
468. **Benchmarking Autonomous Discovery** — budgeted design–build–test–learn campaign benchmarks (Autonomous Science Bench across nuclease engineering, biosensors and catalysis), agentic self-driving microscopy benchmarks that support qualification but fail to generalize to unseen tasks, wet-lab task evaluations, nature as the final verifier.
469. **Protocol Generation and Execution** — natural-language to executable protocol, protocol representation languages, protocol-understanding benchmarks, error detection and recovery, provenance capture, cross-site reproducibility.
470. **Human-AI Interfaces for Scientific Work** — visual analytics over model output, provenance and audit display, trust calibration and automation bias, interactive constraint specification, and design patterns for human-AI interfaces in research settings.

## Part LIX — Evaluation, Uncertainty, and Interpretability

471. **What Counts as Evidence** — in-silico metrics versus wet-lab validation, prospective versus retrospective evaluation, preregistration, effect sizes, the publication incentives that inflate reported capability.
472. **Benchmarks of the Field** — CASP/CAPRI, ProteinGym, DART-Eval, GIAB, CAMI2, NovoBench, PertEval-scFM, VCBench, CRISPR off-target test sets, nucleic-acid screening test sets, DREAM challenges; construction, maintenance, saturation and retirement.
473. **Baselines That Matter** — nearest neighbour, PCA, linear models, k-mer features, non-learned biophysical scores; the repeated finding that trivial baselines are competitive, and the obligation to report them.
474. **Simulation as Evaluation** — simulated reads, communities, demographies and DBTL cycles; what simulators get right, the biases they encode, and the limits of conclusions drawn from them.
475. **Uncertainty Quantification** — ensembles, Bayesian deep learning, conformal prediction and coverage guarantees under covariate shift, calibration on biological data, communicating uncertainty to experimentalists.
476. **Distribution Shift and Generalization** — species transfer, cell-type transfer, assay and platform transfer, out-of-distribution detection, the practical limits of extrapolation in sequence space.
477. **Interpretability for Biology** — attribution on sequence (saliency, DeepLIFT, in-silico mutagenesis), motif discovery from learned filters and matching to reference profiles (TF-MoDISco, Tomtom, JASPAR), sparse autoencoders and feature dictionaries, probing representations for known biology.
478. **Causality** — correlation versus causation in regulatory inference, interventional data, instrumental variables and Mendelian randomization, causal representation learning for perturbation prediction.

## Part LX — Scientific Language, Literature, and Knowledge

479. **Biomedical Information Extraction** — named entity recognition and normalization to ontologies, relation and event extraction, document-level and cross-document inference, and the annotation scarcity that shapes the field.
480. **Automated Knowledge Base Construction** — populating graphs from literature at scale, evidence attribution and confidence, contradiction detection, and keeping a graph current as its sources change.
481. **Literature-Based Discovery** — Swanson-style linking and its modern successors, hypothesis generation from co-occurrence versus from mechanism, prospective validation attempts, and the base rate of useful output.
482. **Domain Language Models** — biomedical and scientific LLMs, continued pretraining versus retrieval, instruction tuning on scientific tasks, and the benchmark suites used to compare them.
483. **Grounding, Citation, and Hallucination** — retrieval-augmented reasoning over primary literature, citation verification and fabricated reference detection, calibration of expressed confidence, and the failure modes specific to biological claims.
484. **Automated Synthesis and Review** — automated systematic review and meta-analysis, screening and data extraction, reproducibility auditing of published results, and the limits of what can be concluded from text alone.

## Part LXI — Translation: Therapeutics, Agriculture, Industry

485. **Therapeutic Programme Design** — target selection and validation, editing strategy choice, preclinical model selection, IND-enabling studies, the regulatory pathway for genome-edited therapies.
486. **Ex-Vivo Cell Therapy** — CAR-T and engineered immune cells, ML for construct and signaling-domain design, synthetic CREs targeting specific immune cell states, manufacturing variability and release testing.
487. **In-Vivo Editing Programmes** — tissue-specific promoters and regulatory elements, dose–response modeling, durability, redosing, the first approved and bespoke in-vivo edits and what they revealed.
488. **Safety Assessment** — genotoxicity, off-target editing in primary cells, chromosomal rearrangements, insertional mutagenesis, clonal expansion monitoring, and the computational contribution to each.
489. **Clinical Genomics and Variant Interpretation** — bringing foundation-model variant scores into ACMG-style frameworks, reclassification of variants of uncertain significance, evidence standards, LLMs in clinical genetic interpretation and their documented failure modes.
490. **Agricultural Genome Engineering** — crop trait design, yield and stress tolerance, crop pangenomes as a design substrate, regulatory divergence across jurisdictions, gene drives and ecological modeling.
491. **Industrial Biotechnology** — commodity chemicals, proteins and materials, cultivated meat and alternative protein bioprocesses, techno-economic modeling coupled to design, scale and cost as design objectives.
492. **Economics and Portfolio Modelling** — cost of capital and attrition-adjusted value, portfolio construction under correlated risk, make-versus-buy decisions for computational capability, and what a credible return estimate for a discovery platform requires.

## Part LXII — Genomic Privacy and Federated Computation

493. **Genomic Data as Identifying Data** — re-identification from genotypes, surname inference from Y-chromosome haplotypes, relative matching in consumer databases, and why genomic data cannot be de-identified in the conventional sense.
494. **Attacks on Aggregate and Summary Data** — membership inference from allele frequencies, beacon attacks, attribute inference from summary statistics and polygenic scores, and model inversion against trained genomic models.
495. **Formal Privacy** — differential privacy applied to allele frequencies, GWAS summary statistics and model training; the utility cost at biobank scale; and composition and privacy budgets across repeated queries.
496. **Cryptographic Computation** — secure multiparty computation for GWAS and relatedness, homomorphic encryption for variant queries, trusted execution environments, and realistic performance envelopes.
497. **Federated and Distributed Analysis** — federated GWAS and meta-analysis, federated learning across cohorts and hospitals, trusted research environments and data-visiting models, and heterogeneity as a statistical rather than a legal problem.
498. **Synthetic Data and Governance** — generative models of genomes and health records, leakage measurement, consent frameworks including dynamic consent, cross-border transfer, and the gap between legal de-identification standards and technical reality.

## Part LXIII — Safety, Biosecurity, Ethics, and Governance

499. **Dual-Use in Biological Design** — the capability landscape, the 2026 International AI Safety Report's finding that AI systems match or exceed expert performance on several biosecurity-relevant knowledge benchmarks, reported novice uplift on in-silico biology tasks, agentic capability evaluations, and how uplift is measured and contested.
500. **Nucleic Acid Synthesis Screening** — order screening against curated sequences of concern, the 2024 OSTP Framework, Executive Order 14292, the November 2026 National Policy for Nucleic Acid Synthesis Screening conditioning federal funding on verifiable standards with a NIST test-and-evaluation mandate, the International Gene Synthesis Consortium, and calls to make screening of sequence orders and synthesis equipment mandatory.
501. **AI-Resilient Screening** — demonstrations that open protein-design models can generate function-retaining variants of proteins of concern that evade identity-based screening, the multi-stakeholder effort that developed and deployed detection patches with four commercial synthesis providers, and the argument for function-based rather than similarity-based detection.
502. **Guardrails for Biological Design Tools** — model-level mitigations, access tiering and structured access, KYC for synthesis and cloud labs, genome-writing-native governance layers for agentic design (BioFirewall-class), vulnerability taxonomies for agentic biological scientists, and red-teaming biodesign pipelines.
503. **Biosafety Practice** — containment levels, institutional biosafety committees, dual-use research of concern review, the 2026 U.S. policy for stopping high-risk life sciences research, and the responsibilities of purely computational contributors.
504. **Heritable Editing and Human Enhancement** — germline editing, the He Jiankui case and its aftermath, embryo selection and polygenic scoring, international governance, the enhancement debate and the positions within it.
505. **Justice, Access, and Consent** — cost and access to genetic medicines, representation in genomic datasets and its measurable effect on model performance and polygenic score portability, benefit sharing, indigenous data sovereignty, informed consent for data reuse, and privacy attacks on genomic data.
506. **Ecological and Long-Horizon Risk** — released organisms, gene drives, biocontainment and kill switches, nucleic acid observatories and wastewater surveillance, irreversibility as a design consideration.

## Part LXIV — Frontiers

507. **Multimodal Biological Foundation Models** — joint DNA/RNA/protein/cell models, unified biological representation, multimodal reasoning over sequence plus structure plus literature (BioReason-class systems).
508. **Whole-Cell and Whole-Organism Simulation** — from virtual cell to virtual organism, multi-scale coupling, the computational and data requirements, and what would have to be true for it to work.
509. **De Novo Life** — synthetic genomes, minimal cells, expanded genetic codes, non-canonical amino acids, xenobiology and orthogonal biological systems.
510. **Designing Novel Morphology** — the developmental programme as design target, cross-species morphometric variance, genotype-to-shape inverse problems, and the computational structure of a CAD system for organisms.
511. **AI Scientists in Biology** — autonomous hypothesis generation and testing, the current evidence on what such systems have independently discovered, and the epistemics of machine-generated biological knowledge.
512. **Theoretical Biology** — fitness landscape theory, information theory of regulation and development, thermodynamic limits of cellular computation, evolvability and robustness theory, and what a general principle in biology would even look like.
513. **Open Problems** — the labeled-data ceiling, the oracle-circularity problem, wet-lab validation throughput, segmentation and measurement error as hidden limits, generalization beyond evolution's sampled manifold, and the measurement technologies that would most change the field.

---

# TRACK I — COMPUTATIONAL ANATOMY: SHAPE, FORM, AND ORGANISM-SCALE PHENOTYPE

## Part LXV — Shape Spaces and Morphometrics

514. **What Computational Anatomy Is** — anatomy as a deformable-template orbit, group actions on landmarks, images, surfaces and measures, observation models over the orbit, what separates it from generic image analysis, the measurement-to-inference chain and where error enters it.
515. **Landmarks and Shape Spaces** — Kendall shape space, the pre-shape sphere, ordinary and generalized Procrustes superimposition, Riemannian and Procrustes distances, tangent-space projection and when it distorts, coordinate-free alternatives.
516. **Geometric Morphometrics in Practice** — landmark types and schemes, semilandmarks and sliding by bending energy or Procrustes distance, missing landmarks, digitization and measurement error, automated landmarking, Procrustes ANOVA.
517. **Size, Allometry and Growth** — centroid size, multivariate allometric regression, the common allometric component, shape versus form space, growth trajectories and their comparison, separating size from shape and the cases where it fails.
518. **Landmark-Free Shape Representations** — currents, varifolds and normal cycles, point clouds and meshes, signed distance and occupancy fields, spectral descriptors and functional maps, what each representation is invariant to and what it discards.
519. **Riemannian Geometry of Shape** — metrics on deformations and the metrics they induce on shapes, elastic and Sobolev metrics, geodesics, exponential and log maps, parallel transport, curvature and its practical consequences.
520. **Statistics on Shape Manifolds** — the Fréchet mean and its existence, tangent PCA, principal geodesic analysis, geodesic regression, hypothesis testing on manifolds, permutation methods, inference when the dimension exceeds the sample size.

## Part LXVI — Registration, Atlases, and Anatomical Measurement

521. **Anatomical Imaging Data** — MRI, CT and micro-CT, light-sheet and histological volumes, surface scans, resolution, contrast and artefact by modality, coordinate conventions and header geometry, public collections and their access terms.
522. **Intensity-Based Registration** — similarity metrics (SSD, normalized cross-correlation, mutual information), rigid, affine and free-form transformation models, regularization, multi-resolution optimization, interpolation artefacts, initialization failure.
523. **Diffeomorphic Registration and LDDMM** — flows of time-varying velocity fields, reproducing-kernel norms, the Euler–Lagrange and shooting formulations, momentum conservation and the EPDiff equation, landmark, image and measure matching, the metric LDDMM induces on anatomy.
524. **Stationary Velocity Fields and Production Pipelines** — the Lie-group exponential by scaling and squaring, log-Demons, DARTEL and symmetric normalization (ANTs), inverse consistency, what is lost against the time-varying formulation, whole-cohort pipelines and their settings.
525. **Learned Registration** — amortized networks (VoxelMorph-class), unsupervised and weakly supervised losses, diffeomorphic layers, contrast-agnostic and foundation-model registration, implicit neural fields, instance optimization, Learn2Reg evidence on when learning beats optimization.
526. **Surface and Mesh Registration** — iterative closest point and its non-rigid extensions, coherent point drift, spherical and cortical surface registration, functional-map correspondence, template fitting to scans, correspondence error as a downstream confound.
527. **Segmentation for Anatomical Measurement** — atlas-based and multi-atlas label fusion, U-Net and nnU-Net baselines, promptable and foundation segmentation models, topology-aware losses, partial volume, segmentation error propagated into volumes, thickness and shape.
528. **Atlas and Template Estimation** — unbiased group-wise templates, Bayesian template estimation on the deformation orbit, multi-modal and spatiotemporal atlases, common coordinate frameworks, conditional and learned templates, template bias.
529. **Validating Anatomical Measurement** — overlap and surface-distance metrics and what they miss, landmark target registration error, folding and Jacobian checks, test–retest reliability, phantoms and simulated deformation, site and scanner harmonization.

## Part LXVII — Anatomical Phenotypes and Genetics

530. **Imaging-Derived Phenotypes at Biobank Scale** — automated phenotype extraction from UK Biobank-class imaging, quality control without manual review, confounds of head motion, body size and scanner, normative modelling, learned against hand-defined phenotypes.
531. **Imaging Genetics and Shape GWAS** — heritability of anatomical phenotypes, univariate, multivariate and voxel- or vertex-wise association, global-to-local shape segmentation, multiple testing over correlated phenotypes, replication, from locus to mechanism.
532. **Craniofacial and Skeletal Genetics** — facial-shape loci, neural crest regulatory variation, rare craniofacial syndromes and facial phenotyping, limb patterning and limb-bone proportion, bone density and geometry, enrichment in developmental enhancers.
533. **Model-Organism Phenomics** — knockout-mouse embryo and adult imaging, automated three-dimensional phenotyping, zebrafish micro-CT, statistical power and control designs, inbred-strain variation, linking anatomical phenotype to gene function.
534. **Comparative and Evolutionary Morphometrics** — morphospace and disparity, phylogenetic comparative methods for shape, Brownian and Ornstein–Uhlenbeck models in high dimension, integration and modularity, fossils and incomplete specimens, homology across distant taxa.
535. **Development and the Origins of Shape Variation** — developmental variation and canalization, the developmental G and P matrices, fluctuating asymmetry, morphogen dosage and nonlinear genotype–phenotype maps, staging embryos by shape, growth fields estimated from time series.
536. **Generative Models of Anatomy** — statistical shape models, mesh and implicit-field autoencoders, diffusion and flow models for anatomical volumes and surfaces, conditioning on covariates and phylogeny, anatomical validity, memorization of training subjects.

## Part LXVIII — Anatomy as a Design Target

537. **Biomechanics on Anatomical Geometry** — image-to-mesh pipelines, finite element analysis of bone and soft tissue, material assignment from imaging, boundary and muscle loads, mesh convergence and validation, differentiable and learned surrogate solvers.
538. **Growth, Remodelling, and Form Optimization** — volumetric growth kinematics, mechanically driven bone remodelling, topology optimization and its relation to trabecular architecture, functional trade-offs and Pareto fronts in morphospace, the limits of optimality as an explanation of form.
539. **Inverse Problems from Genotype to Form** — predicting anatomy from genotype, developmental simulators as forward models, amortized and simulation-based inference of developmental parameters, identifiability, uncertainty over reachable forms, what a validated morphological design would require.

---

# TRACK J — COMPUTATIONAL ZOOLOGY: ANIMALS AS SUBJECTS, MODELS, AND TARGETS

Chapters 540-546 are not included.

## Part LXX — Observing Animals

547. **Bioacoustic Monitoring** — passive acoustic recording as a sampling design, detection radius, spectrogram classifiers (BirdNET, Perch 2.0), embeddings and few-shot transfer to unseen taxa, why a score is not a probability, call-density estimation without a threshold, false positives that follow an environmental gradient, allocating review effort, and cue counting from calls to animal density.
548. **Animal Communication and Repertoire Discovery** — what counts as a call type, unsupervised segmentation and clustering of vocalizations and the test for discreteness, sequence structure and its null models, what the sperm whale coda, elephant name and bonobo combination studies showed, generative audio models, playback experiments and their design faults, and the evidence each claim about communication requires.
549. **Camera Traps and Wildlife Detection** — the infrared trigger as a sampling filter, detector-then-classifier pipelines (MegaDetector, SpeciesNet), empty-frame thresholds and their audit, generalization to unseen locations and prior-shift correction, when classifier error changes the ecological result, density of unmarked animals (random encounter, staying time, distance sampling), and automated distance estimation.
550. **Individual Identification and Re-Identification** — natural marks and their limits, local feature matching against metric-learning embeddings (HotSpotter, ArcFace, MegaDescriptor), encounter and background leakage in benchmarks, open-set matching as the catalogue grows, how false matches and false non-matches bias capture–recapture, estimation with imperfect identities, and spatial capture–recapture.
551. **Pose Estimation and Markerless Tracking** — heatmap keypoint models, top-down and bottom-up multi-animal pose (DeepLabCut, SLEAP), pretrained animal models, label selection and evaluation on held-out animals, detecting tracker error that network confidence misses (Lightning Pose, ensemble smoothing), identity swaps over long recordings, multi-view triangulation, and how tracking error propagates into behavioural measures.
552. **Quantitative Behaviour** — supervised ethograms and annotator disagreement, correcting behaviour durations for classifier error, unsupervised syllables (MoSeq, Keypoint-MoSeq) and their timescale, the scalar baseline in drug-discrimination studies, behavioural traits for genetic mapping and compound screening, and genotype-by-laboratory variance as the obstacle to replication.
553. **Biologging and Movement Ecology** — positioning and accelerometer tags and their errors, behaviour classification from acceleration with splits by individual, hidden Markov movement models and their dependence on sampling interval, step-selection functions, home-range estimation from autocorrelated tracks, migration classification, and the effects of the tag on the animal.
554. **Species Distribution and Abundance Models** — what each kind of record can estimate, N-mixture models and their fragility, presence-only data as a thinned point process (MaxEnt, target-group background, joint fitting), benchmarks of classical, deep multi-species and tabular foundation models, remote-sensing covariates, spatial validation, and what range forecasts can support against a no-change null.

## Part LXXI — Organism Function

555. **Comparative Physiology and Allometric Scaling** — body mass as the organizing variable, interspecific against intraspecific and ontogenetic scaling, the metabolic exponent dispute and its competing explanations, line-fitting choice and phylogenetic regression, thermal performance curves, safety margins, where scaling laws fail, and transferring physiological models across body sizes (allometric, physiologically based, dynamic energy budget).
556. **Animal Biomechanics and Locomotion** — inverse and forward dynamics, Hill-type muscle–tendon units, muscle redundancy and static optimization, models built from imaging, joint kinematics from tracked video, gait, dynamic similarity and the cost of transport, locomotion as a constraint on viable morphology, learned surrogates and differentiable simulation, and validation beyond kinematic agreement.
557. **Neuroethology and Comparative Neuroscience** — natural behaviour as the unit of analysis, recording from behaving animals and its biases, what a connectome predicts when run untrained and what the wiring leaves out, cross-species cell-type matching, circuit motifs and their null models, model systems and what each buys, circuit solutions that recur across lineages, and genetic access as the binding constraint.
558. **Sensory Ecology and Perception** — stimuli specified in the animal's own coordinates, quantum catch and the receptor-noise-limited model of colour discrimination, auditory filter banks and active space, odour maps and receptor spaces, electroreception and mechanoreception, decision rules linking perception to behaviour, metamers and stimulus design, and engineering the sensory periphery.
559. **Evo-Devo Across Animals** — regulatory, protein and initial-condition routes to morphological change, the conserved toolkit and the developmental hourglass, Hox patterning, segmentation and the somite clock, evolution of gene regulatory networks, enhancer turnover and buffering, heterochrony and developmental tempo, matching cell states and developmental time between species, and implications for engineering form.

## Part LXXII — Engineering with Animals

560. **Livestock and Aquaculture Genomics** — breeding programmes and the terms of genetic gain, single-step genomic evaluation, where machine learning helps over linear models, crossbreeding and non-additive effects, reaction-norm models of genotype-by-environment interaction, the distinct constraints of aquaculture, optimal contribution selection, genome editing in food animals and its regulatory record, and what limits prediction accuracy.
561. **Animal Models and Their Informatics** — construct, face and predictive validity, choosing a species, humanized and transgenic models, systematic knockout phenotyping (IMPC) and its statistical practice, phenotype ontologies and cross-species similarity scoring (PhenoDigm), reporting standards and the standardization fallacy, why translation fails, and using models in an engineering programme.
562. **De-Extinction and Genetic Rescue** — de-extinction against genetic rescue, the published record against company announcements (dire wolf, mammoth-directed mouse editing, thylacine), reconstructing an extinct genome from ancient DNA, prioritizing which differences to edit, surrogate hosts and reproductive technology, the distance from edited genome to functional organism, cloning, assisted gene flow and facilitated adaptation, and ecological uncertainty after release.
563. **Animal Welfare, Ethics, and Biodiversity Governance** — welfare assessment, severity classification and humane endpoints, the 3Rs in computational practice, welfare consequences of genome editing, CITES, access and benefit sharing under the Nagoya Protocol, digital sequence information and the Cali Fund, governance of sensitive-locality and Indigenous data, and the contested release of engineered organisms into natural ecosystems.

---

# TRACK K — COMPUTATIONAL DEVELOPMENTAL BIOLOGY: FROM FATE TO FORM

## Part LXXIII — Measuring Development

564. **Embryo Imaging Pipelines** — light-sheet geometries (SPIM, dual-view and multi-view, adaptive and tiled acquisition) against confocal and two-photon time-lapse, photobleaching and phototoxicity budgets, sample drift and multi-view fusion, deconvolution, chunked storage and conversion (OME-Zarr, N5, HDF5) under terabyte-per-embryo rates, BigStitcher and BigDataViewer-class pipelines, and the trade-off between temporal resolution and the dose an embryo survives.
565. **Cell Tracking and Lineage Reconstruction from Imaging** — detection and segmentation of nuclei and membranes as the tracking substrate, linking by graph association and integer programming against learned association (Trackastra-class transformers, higher-order candidate-graph formulations), explicit division detection, the Cell Tracking Challenge and its DET, SEG, TRA and biologically motivated metrics, higher-order metrics such as CHOTA, proofreading and the tooling it demands (Mastodon, Elephant), and how per-link error compounds into lineage-tree error.
566. **Molecular Lineage Recording** — Cas9 target-array recorders (GESTALT, scGESTALT, ScarTrace, LINNAEUS, CARLIN), sequential and ordered writers (DNA Typewriter), base- and prime-editing recorders, static clonal barcodes (LARRY, CellTag) against evolving ones, excision and dropout, barcode saturation and collision, the information capacity of a recorder, and what tree depth and resolution the recorded edits actually support.
567. **Single-Cell Developmental Atlases** — whole-embryo time courses and their sampling design, atlas integration across stages, batch and protocol, annotation of transient and intermediate states, ambiguity between a transitional state and a doublet, cross-species atlas mapping, label transfer and reference mapping, and the confounding of batch with developmental time when each stage is a separate experiment.
568. **Spatiotemporal Atlases and the Canonical Embryo** — registering specimens into a shared developmental frame, morphological and molecular staging against chronological age, spatial transcriptomic embryo sections and their alignment into three dimensions, common coordinate frameworks for a changing anatomy (Ch. 528), virtual-embryo reconstruction from live imaging, and inter-individual variability treated as measured signal rather than registration error.
569. **Fate Mapping and Trajectory Inference in Practice** — what pseudotime and velocity estimates (Part VII) can and cannot establish about fate, clone-resolved fate bias (CoSpar-class estimators), joint lineage-and-expression inference, the distinction between a trajectory in expression space and an observed ancestry, and the standard of evidence a claimed fate transition requires.
570. **Perturbation Screens in Development** — F0 crispants and mosaic knockouts at embryo scale, single-cell readouts of pooled perturbation in embryos and organoids, mosaic analysis and internally controlled designs, time-resolved and staged readouts, compositional shifts in cell-type abundance as the primary signal, and the statistics of screens where developmental time is a covariate and the unit of replication is the embryo.

## Part LXXIV — Models of Fate and Form

571. **Gene Regulatory Networks of Fate** — network inference from single-cell expression and accessibility, enhancer-driven and multi-omic regulon construction (SCENIC+, CellOracle, Dictys-class methods), Boolean and threshold models of fate decisions, in-silico perturbation and its calibration against measured knockouts, and the gap between a correlational regulon and a causal regulatory edge.
572. **Dynamical Systems Views of Differentiation** — fate decisions as bifurcations, saddle-node and pitchfork normal forms, attractor and basin structure, potential and quasi-potential estimation, vector fields fitted to expression dynamics, optimal transport between stages as an inference device, and the conditions under which a fitted landscape has dynamical rather than descriptive content.
573. **Mechanics of Morphogenesis** — vertex, cellular Potts and continuum formulations of epithelial and mesenchymal tissue, active stress, junctional tension and T1/T2 transitions, tissue rheology and jamming, force and stress inference from imaging (Bayesian inversion, learned estimators), differentiable vertex models for parameter fitting and target-shape design, and what a mechanical parameter fitted to one tissue transfers to.
574. **Growth, Scaling, and Size Control** — morphogen gradient scaling and expansion–repression, size control through growth-rate feedback, allometric growth in the embryo (Ch. 517), the French-flag problem under variable domain size, growth fields estimated from time-lapse deformation, and the distinction between scaling as an emergent property and scaling imposed by a fitted model.
575. **Multiscale Embryo Simulation** — coupling regulatory state to mechanics and to diffusible signals, simulation frameworks for cell-resolved tissue (Ch. 285 to Ch. 287) applied at embryo scale, boundary and initial conditions taken from imaging, numerical stability and time-step coupling across scales, parallelism and cost, and the resolution at which a whole-embryo simulation stops being tractable.
576. **Learned Surrogates and Foundation Models for Development** — neural surrogates and operator learning for reaction–diffusion and tissue-mechanics solvers, physics-informed losses, generative models of embryo state and morphology, transfer from simulated physics to imaged embryos, and the open question of whether a pretrained developmental model predicts anything unseen at training.
577. **Comparing Model to Embryo** — choosing summary statistics that discriminate mechanisms rather than fit curves, shape- and topology-based comparison of simulated to imaged morphology, posterior predictive checks, falsification by perturbation rather than by fit to wild type, and the recurring failure mode of a model tuned until it reproduces the one embryo it was fitted to.

## Part LXXV — Engineered Development

578. **Organoids and Gastruloids as Computational Objects** — gastruloids, somitoids and trunk-like structures as reproducible and perturbable systems, emergent reference frames for measurement, automated three-dimensional quantification and segmentation, image-based morphological profiling and learned representations, batch and inter-organoid heterogeneity, and reproducibility as a measured quantity (Ch. 293).
579. **Synthetic Morphogenesis** — engineered cell–cell signalling (synNotch-class receptors), programmed adhesion codes, optogenetic and chemically inducible control of patterning, synthetic oscillators and patterning circuits in tissue, design of self-organizing structures, and the gulf between a circuit that works in culture and one that holds in a developing tissue.
580. **Optimizing Differentiation Protocols** — protocol space as a scheduled sequence of signals and doses, Bayesian optimization and active learning over media schedules, reinforcement learning against a staged reward, transcriptomic scoring of protocol output against a reference cell type, off-target and immature populations as the dominant failure mode, and the cost model that decides how many protocol variants can be tested.
581. **Reprogramming and Fate Conversion** — transcription-factor-driven conversion and the search for factor combinations, computational ranking of candidate factors, direct conversion against transit through a pluripotent state, partial and transient reprogramming, cross-species and cross-protocol transfer of predictions, and the evidence standard for a converted cell being the target cell type.
582. **Embryo Models, Standards, and Governance** — stem-cell-based embryo models and the regulatory categories they occupy, professional guidelines and codes of practice for embryo research and embryo models, the status of the historical fourteen-day limit, data and metadata standards for developmental data (Ch. 013), and what governance applies to a model that is computational rather than cellular.

## Part LXXVI — Inference and Design

583. **Identifiability and Parameter Inference for Developmental Models** — structural against practical identifiability, profile likelihood and sensitivity analysis, simulation-based and likelihood-free inference for simulators with no tractable likelihood, multi-fidelity and amortized schemes, sloppy parameter directions, and reporting what a fitted developmental parameter is actually constrained to.
584. **Benchmarks and What Counts as Prediction in Development** — held-out perturbations, held-out stages and held-out species as the only meaningful splits, baselines that must be beaten before a model is credited (mean shift, nearest neighbour, no-change), the leakage routes specific to developmental data (Ch. 14), compositional against per-cell metrics, and the absence of a shared developmental benchmark suite.
585. **Development as a Design Target** — what Ch. 510 and Ch. 539 require from a developmental forward model, controllability of a developmental programme and the reachable set under feasible interventions, where in the fate-to-form chain prediction currently breaks, the measurements that would most reduce that uncertainty, and an honest account of what remains out of reach.

---

# TRACK L — COMPUTATIONAL BIOPHYSICS AND BIOMECHANICS: FORCE, FLOW, AND DEFORMATION

## Part LXXVII — Physical Foundations Beyond the Molecule

586. **Continuum Mechanics for Biology** — when a tissue may be treated as a continuum, motion and the deformation gradient, Green–Lagrange, Hencky and small-strain measures, Cauchy, first and second Piola–Kirchhoff stress, balance of mass, momentum and energy, the weak form solved by finite-element codes, objectivity and the dissipation inequality, near-incompressibility and locking, residual stress and the missing stress-free state, where the small-strain assumption breaks in tissue.
587. **Constitutive Models of Soft Tissue** — isotropic and fibre-reinforced hyperelasticity (neo-Hookean, Mooney–Rivlin, Ogden, Fung, Holzapfel–Gasser–Ogden, Holzapfel–Ogden), polyconvexity, fibre dispersion measured from imaging, quasi-linear and fractional viscoelasticity, biphasic and poroelastic theory, fitting to uniaxial, biaxial, shear and indentation tests, preconditioning, structural and practical identifiability of fitted parameters, reported stiffness as a function of test protocol.
588. **Polymer Physics of Biomolecules and Chromatin** — freely jointed and worm-like chains, persistence length and the Marko–Siggia interpolation, self-avoidance and Flory scaling, Rouse and Zimm dynamics, ideal, fractal and equilibrium globules, copolymer phase separation of compartments, loop extrusion with CTCF barriers, simulation in OpenMM-class engines (polychrom, OpenMiChroM), inversion of Hi-C and chromatin tracing data, what polymer models predict that sequence-to-contact models do not.
589. **Membrane Mechanics and Biophysics** — Helfrich elasticity, bending and Gaussian moduli, spontaneous curvature, tension and area–volume constraints, vesicle shape phase diagrams, tether pulling, the shape equation and triangulated-surface Monte Carlo, continuum solvers (Mem3DG), coarse-grained lipid simulation (Martini, implicit-solvent models), moduli from fluctuation spectra, curvature sensing and generation by BAR and ESCRT proteins, membrane wrapping of nanoparticles and lipid carriers.
590. **Stochastic Thermodynamics and Molecular Machines** — heat and work along single trajectories, detailed and integral fluctuation theorems, Jarzynski and Crooks relations and their estimators, entropy production from trajectories, Markov-network models of kinesin, myosin and rotary motors, thermodynamic uncertainty relations and efficiency bounds, kinetic proofreading, the energetic cost of accuracy, limits these set for engineered molecular devices.
591. **Single-Molecule Force Spectroscopy and Its Analysis** — optical tweezers, magnetic tweezers, AFM and acoustic or centrifuge force spectroscopy, trap and cantilever calibration, extensible worm-like-chain fits to force–extension curves, hopping and hidden Markov analysis, the Bell–Evans and Dudko–Hummer–Szabo models, catch bonds, force clamp against force ramp, instrument compliance and linker effects, dead time and missed events, why extrapolation to zero force is fragile.
592. **Active Matter and Cytoskeletal Mechanics** — active stress and broken detailed balance, polar and nematic order, active-gel hydrodynamics, the extensile and contractile instabilities, topological defects in microtubule and epithelial nematics, actomyosin cortex and network models, agent-based filament simulation (Cytosim, MEDYAN, AFINES), cortical flow and its measurement, continuum solvers, learning active hydrodynamics from imaging.

## Part LXXVIII — Cells and Tissues as Mechanical Systems

593. **Cell Rheology and Mechanical Phenotyping** — power-law rheology and soft glassy models, atomic force microscopy with Hertz-type contact models, micropipette aspiration, optical stretching, magnetic twisting, particle-tracking microrheology, Brillouin microscopy and what its modulus means, real-time deformability cytometry and learned label-free sorting, order-of-magnitude disagreement between methods, stiffness as a phenotype in genetic screens and disease.
594. **Mechanotransduction** — force-sensitive elements (talin and vinculin, integrin catch bonds, cadherin–catenin complexes, PIEZO channels, the nuclear lamina and LINC complex), molecular-clutch and motor–clutch models, YAP/TAZ and MRTF signalling models, nuclear deformation and chromatin response, FRET tension sensors and their calibration, coupling mechanical state to gene-regulatory models, mechanically gated synthetic receptors.
595. **Force Inference from Images** — traction force microscopy as an ill-posed inverse problem (Fourier, boundary-element, Bayesian regularization), monolayer and Bayesian inversion stress microscopy, tension and pressure inference from cell-boundary geometry, dynamic and three-dimensional extensions, learned traction and stress prediction, embedded droplet and gel sensors, laser ablation as validation, what is recovered only up to scale.
596. **Tissue-Scale Finite Element Modelling** — nonlinear quasi-static solution of soft-tissue problems, mixed and displacement–pressure elements for near-incompressible tissue, biphasic and multiphasic formulations, contact, fibre fields and prestress, solvers and their scope (FEBio, FEniCSx, MOOSE, Abaqus, SOFA), inverse finite-element analysis of indentation and imaging data, skin, cartilage, brain and tumour examples, reporting standards.
597. **Biological Fluid Mechanics** — low-Reynolds-number flow and the scallop theorem, slender-body and boundary-element methods for cilia and flagella, resistive-force theory, squirmers and microswimmer models, cytoplasmic streaming, interstitial and lymphatic flow, mucus and non-Newtonian fluids, transport against diffusion through Péclet number, organ-on-chip and bioreactor shear design, lattice-Boltzmann and finite-volume solvers.
598. **Fluid–Structure Interaction** — arbitrary Lagrangian–Eulerian, immersed-boundary, immersed finite-element and unified-continuum formulations, monolithic against partitioned coupling, the added-mass instability, valve and vessel-wall benchmarks, red-cell and capsule mechanics by dissipative particle dynamics, cilia and swimming bodies, solvers (IBAMR, svMultiPhysics, preCICE-coupled codes), verification of coupled solutions.
599. **Growth and Remodelling Mechanics** — the multiplicative split into growth and elastic parts, incompatibility and residual stress, homeostatic-stress and constrained-mixture models, stress- and strain-driven growth laws and their stability, arterial and cardiac hypertrophy models, tissue expansion, scar and engineered-tissue remodelling, buckling and folding as growth instabilities, coupling growth laws to cell signalling, calibration from longitudinal data.

## Part LXXIX — Organ-Scale and Physiological Mechanics

600. **Musculoskeletal Dynamics and Muscle Models** — multibody dynamics of the skeleton, Hill-type and Huxley cross-bridge muscle models, muscle redundancy and static optimization, inverse and forward dynamics, direct-collocation trajectory optimization, joint contact loads and instrumented-implant validation, OpenSim, Moco and MyoSuite, markerless capture as input, reinforcement-learned muscle control, sensitivity to maximum force, tendon slack length and moment arms.
601. **Cardiac Electromechanics** — ionic models and the monodomain, bidomain and eikonal equations, active-tension and active-strain coupling, passive orthotropic myocardium, rule-based fibre fields, closed-loop circulation coupling, calcium and length-dependent activation, verification benchmarks, solvers (openCARP, svMultiPhysics, life^x, simcardems), virtual cohorts, channelopathy and sarcomere-variant modelling, drug-induced arrhythmia prediction.
602. **Vascular Biomechanics and Hemodynamics** — pulsatile flow and Womersley number, blood rheology, lumped-parameter (Windkessel), one-dimensional and three-dimensional models and their coupling, outflow boundary conditions, wall shear stress indices and the evidence linking them to disease, arterial-wall mechanics and aneurysm rupture risk, computed fractional flow reserve, SimVascular and the Vascular Model Repository, inter-laboratory variability in computational haemodynamics.
603. **Respiratory and Airway Mechanics** — airway tree geometry and its generation, turbulent and laminar airflow regimes, coupled 3D–0D airway models, parenchymal elasticity and surfactant, ventilation heterogeneity, recruitment and ventilator-induced injury, mucociliary clearance and its failure in cystic fibrosis, particle and aerosol deposition for inhaled nucleic-acid delivery, imaging-derived regional ventilation, alveolar-scale models.
604. **Specimen- and Patient-Specific Model Pipelines** — from image to simulation: segmentation, meshing and mesh quality, material assignment and fibre estimation, unloaded-configuration recovery, boundary-condition personalization, parameter estimation by adjoint, Kalman and Bayesian methods, virtual populations and cohort synthesis, workflow automation and provenance, digital-twin claims against what is updated from data, the propagation of segmentation error to predicted stress.
605. **Verification, Validation, and Uncertainty Quantification** — code and calculation verification, manufactured solutions, observed order of convergence and grid-convergence index, validation metrics and comparators, the risk-informed credibility framework of ASME V&V 40, polynomial-chaos, multifidelity and Gaussian-process uncertainty propagation, global sensitivity analysis, model-form error, blind prediction challenges, what a validated context of use permits.
606. **Mechanics in Drug and Device Evaluation** — in silico trials and virtual cohorts, regulatory guidance on the credibility of computational models, stent, valve and orthopaedic implant simulation, fatigue and wear, drug-eluting device transport, injection and needle mechanics, mechanical endpoints in fibrosis and muscle disease, engineered-tissue potency assays, proarrhythmia assessment by cardiac simulation, where simulation has replaced or reduced a physical test.

## Part LXXX — Learning Physics

607. **Learned Constitutive Models and Differentiable Mechanics** — input-convex and physics-augmented neural potentials, constitutive artificial neural networks, sparse model discovery (EUCLID, CANN-class libraries), thermodynamic consistency by construction, training on full-field displacement and reaction force, differentiable finite-element codes (JAX-FEM-class), adjoint and implicit differentiation through a nonlinear solve, probabilistic model discovery, extrapolation beyond the tested deformation modes.
608. **Operator Learning and Surrogates for Biological PDEs** — Fourier neural operators, DeepONets, graph and transformer solvers on irregular anatomy, geometry encoding and diffeomorphic reference domains, reduced-order and Gaussian-process baselines, training-set cost against queries saved, surrogates for electrophysiology, haemodynamics and valve mechanics, rollout stability, error on clinically used outputs rather than field norms.
609. **Limits of Learned Physics in Biology** — weak baselines and reporting bias in learned PDE solvers, failure modes of physics-informed training, absence of an exact governing equation for living tissue, non-identifiability inherited from the constitutive model, geometry and load shift, simulated training data scored against simulated test data, calibrated uncertainty, when a classical solver remains the right choice, evidence required before a learned mechanical model informs a design.

---

## Appendices

- **A. Mathematical Background** — probability and information theory, optimization, geometric deep learning on SE(3), diffusion and flow-matching formalisms, coalescent theory essentials, statistical mechanics and free-energy estimators, Markov state model theory.
- **B. Biological and Chemical Reference Tables** — genetic code and recoding schemes, amino acid and noncanonical monomer properties, common vectors, promoters and standard part collections, Cas ortholog properties, sequencing platform error profiles, model organism and chassis reference assemblies, common reagents and protecting groups, E3 ligase ligands.
- **C. Software Stack** — *Bioinformatics:* samtools/htslib/bcftools, minimap2, BWA-MEM2, hifiasm, Verkko, Merqury, vg, PGGB/ODGI, GATK, DeepVariant, DeepSomatic, Dorado, STAR, salmon, scverse (scanpy/anndata/muon/squidpy), Seurat, Cellpose, DIA-NN, MSFragger, Casanovo, Kraken2, VAMB/TaxVAMB, CheckM2, IQ-TREE, msprime/SLiM/stdpopsim/tskit, REGENIE. *ML for biology:* ESM, OpenFold, Boltz, Chai, the RFdiffusion family, ProteinMPNN/LigandMPNN, CREsted, Foldseek, COBRApy. *Cheminformatics:* RDKit, OpenBabel, DeepChem, Chemprop, AutoDock Vina, DiffDock, PoseBusters, AiZynthFinder, Syntheseus, Open Force Field. *Computational biochemistry:* OpenMM, GROMACS, AMBER, ASE, PySCF, MACE and mace-foundations, PLUMED, sire/EMLE, PyEMMA and deeptime, MDAnalysis and MDTraj, BioEmu, AlphaFlow, cryoDRGN, RELION and cryoSPARC, IMP, PocketMiner, CALVADOS and Mpipi. *Systems biology:* COPASI, Tellurium/libRoadRunner, AMICI and PEtab, pyPESTO, SciML (DifferentialEquations.jl, DiffEqFlux), Diffrax, MaBoSS and PhysiBoSS, BioNetGen and Kappa, PySB, Vivarium, Lattice Microbes, PhysiCell, Morpheus, CompuCell3D, COMETS, NetworkX and PyTorch Geometric, eQuilibrator, BioSimulators. *Synthetic biology:* Cello, SBOL and pySBOL3, SynBioHub, Benchling and j5/DIVA, the RBS Calculator, DNA Chisel and Edinburgh Genome Foundry tooling, Primer3, NUPACK and ViennaRNA, Geneious, iBioSim, flapjack and FlowCal for calibrated measurement. *Drug discovery:* Open Targets and the Open Targets Genetics portal, DepMap, ChEMBL and BindingDB, Therapeutics Data Commons, NetMHCpan and MHCflurry, IEDB tools, ANARCI and the Observed Antibody Space, ImmuneBuilder, PoseBusters, Simcyp/PK-Sim and Open Systems Pharmacology, nlmixr and Monolix, ADMET-AI and DeepPK. *Added domains:* SigProfiler and PyClone for cancer genomics, Nextstrain/Augur, BEAST2 and pangolin for pathogen genomics, ASReml/BGLR/AlphaSimR for genomic prediction, CAVE/neuroglancer and SpikeInterface for connectomics, cadnano/scadnano and oxDNA for DNA nanotechnology, methylclock and biolearn for aging clocks, OpenMined/Flower, SMC-GWAS and OpenDP for private computation, scispaCy, PubTator and BioC for literature mining, Qiskit and PennyLane for quantum chemistry experiments. *Systems:* Nextflow/nf-core, Rust crates (bio, noodles, needletail, rust-htslib).
- **D. Datasets and Benchmarks Index** — accessions, sizes, licences and recommended splits for every dataset used in the book, across sequence, structure, single-cell, spatial, spectra, chemical and reaction data.
- **E. Companion Libraries** — the book's JAX reference implementations and Rust sequence/graph kernel crate, with the chapter-to-module mapping.
- **F. Pipeline Cookbook** — reference Nextflow workflows for assembly, variant calling, RNA-seq, single-cell, spatial, proteomics, metagenomics and virtual screening, plus reproducible model-simulation setups (SBML/PEtab, SED-ML, COMBINE archives), with compute and cost estimates.
- **G. Wet-Lab, Medicinal-Chemistry, and Synthetic-Biology Glossary for Computational Readers.**
- **H. Regulatory and Policy Reference** — nucleic acid synthesis screening frameworks, DURC/PEPP review, jurisdictional differences in genome-editing and agricultural biotechnology regulation, chemical controls relevant to designed small molecules, and the ICH guidelines (M7, S7B/E14, M12, E9(R1)) that bound computational evidence in drug development.
