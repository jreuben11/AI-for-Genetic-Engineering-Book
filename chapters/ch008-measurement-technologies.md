# Chapter 8 - Measurement Technologies

- [Sequencing by chain termination](#sequencing-by-chain-termination)
- [Short-read sequencing](#short-read-sequencing)
- [Long-read sequencing](#long-read-sequencing)
- [RNA-seq](#rna-seq)
- [Chromatin assays](#chromatin-assays)
- [Single-cell and perturbation assays](#single-cell-and-perturbation-assays)
- [Mass spectrometry](#mass-spectrometry)
- [Structural methods](#structural-methods)
- [Choosing and reading an assay](#choosing-and-reading-an-assay)

Every dataset in this book is the output of an instrument, and every instrument has a characteristic noise structure. A model trained on a measurement learns that measurement's artefacts alongside its biology, and the difference between a result and an artefact is usually a question about the assay rather than about the model. This chapter is the reference for what each assay physically reports.

## Sequencing by chain termination

Sanger sequencing extends a primer with a mixture of normal dNTPs and fluorescently labelled dideoxy-NTPs, which terminate the chain. Capillary electrophoresis separates products by length; the fluorophore at each length names the terminating base. Output is a single trace of 500-1000 bp at high per-base accuracy within the usable window, with poor quality in the first ~30 bases and degrading at the far end.

It remains the reference method for verifying constructs and single amplicons, and for clinical confirmation of a single variant. Its characteristic failure modes: heterozygous positions appear as overlapping peaks, which is interpretable; indel heterozygotes produce a frameshifted superposition of two traces downstream of the indel, which is not directly readable and requires deconvolution (TIDE and ICE do this, and are the standard way to quantify CRISPR editing outcomes from a single amplicon without sequencing).

## Short-read sequencing

Illumina's sequencing-by-synthesis: fragment the DNA, ligate adapters, amplify clonal clusters on a flow cell (bridge amplification or patterned nanowells), then cycle reversible-terminator nucleotides, imaging after each incorporation. Reads are typically 2×150 bp paired-end. Current high-throughput instruments are specified in the terabase range per run — NovaSeq X at up to 16 Tb and ~26 billion reads per flow cell over ~48 h, with the majority of bases above Q40 (manufacturer specifications). Competing short-read chemistries — Element AVITI (avidity sequencing), Ultima UG100 (open substrate, specified at ~3.6 Tb per run), MGI/Complete Genomics DNBSEQ (rolling-circle nanoballs, so no PCR-clonal amplification on the flow cell) — differ in cost per gigabase and error profile rather than in kind.

Noise structure, in order of practical importance:

- **PCR duplicates** from library amplification. Identical fragments inflate apparent coverage and allele counts; they are marked by alignment coordinates or, far more reliably, by unique molecular identifiers. Without UMIs, duplicate marking cannot distinguish a PCR duplicate from two independent fragments with the same ends, which becomes limiting at high coverage and in amplicon data.
- **GC bias** in amplification and cluster formation: coverage drops at both GC extremes, and the shape of the curve is library-prep-dependent. This is the dominant confounder for copy-number calling from coverage (Ch. 45).
- **Quality degradation along the read** and cycle-specific error, which is what base quality scores encode.
- **Substitution errors** at ~0.1-1%, with context dependence — notably the `GGT` → `GGG` and oxidative `G`→`T` (8-oxoG) artefact introduced during acoustic shearing, which masquerades as low-frequency somatic mutation and is the reason low-VAF somatic calling needs duplex or UMI designs (Ch. 43).
- **Index hopping** on patterned flow cells with free adapters, which assigns reads to the wrong sample in multiplexed runs; unique dual indices are the mitigation.
- **Short reads cannot span repeats**, which is not noise but an information limit, and the root cause of mapping ambiguity (Ch. 23) and assembly fragmentation (Ch. 24).

## Long-read sequencing

**PacBio SMRT** sequencing observes a single polymerase in a zero-mode waveguide, detecting fluorescently labelled nucleotides as they are incorporated. Circular consensus sequencing (CCS) passes a circularized template many times and derives a consensus — **HiFi reads**, typically 15-25 kb at Q30-Q40 (manufacturer specifications; Revio is specified at roughly 120 Gb per SMRT Cell). HiFi's combination of length and accuracy is what made automated telomere-to-telomere assembly feasible (Ch. 29). Polymerase kinetics (interpulse duration) also report base modifications directly, so methylation comes free with the sequence.

**Oxford Nanopore** measures the ionic current as a single DNA strand is ratcheted through a protein pore by a motor enzyme. Read length is limited by the input molecule, so ultralong reads of hundreds of kilobases to megabases are attainable with careful extraction. Current chemistry (R10.4.1, Kit14) gives simplex accuracy around 99% and duplex above 99.9%; PromethION is specified in the multi-terabase range per 72 h run. Nanopore's distinctive capabilities are ultralong reads (which resolve the repeats HiFi cannot), native detection of base modifications from the raw signal, direct RNA sequencing without reverse transcription, and **adaptive sampling** — real-time basecalling and alignment to decide whether to eject a molecule from the pore, which enables software-defined target enrichment with no library change.

Long-read noise structure differs qualitatively from short-read:

- **Indel-dominated error**, concentrated in homopolymers and low-complexity sequence, rather than substitution-dominated. This is why long-read variant calling needs its own models (Ch. 40) and why homopolymer-length accuracy depends on the basecalling model tier (Ch. 25).
- **Basecalling model dependence**: the same raw signal gives different sequences under fast, HAC and SUP models, and the choice propagates measurably into genotyping accuracy. The basecaller version is part of the data provenance and must be recorded.
- **Length-dependent sampling bias**: extraction and loading favour certain molecule lengths, so coverage is not uniform with respect to fragment size.
- **Chimeric reads** from ligation artefacts, which produce false structural variants.

## RNA-seq

Extract RNA, select the fraction of interest (poly-A selection for mRNA, or ribosomal depletion to retain non-polyadenylated transcripts including lncRNA and pre-mRNA), reverse-transcribe to cDNA, fragment, amplify and sequence. The read count for a transcript is a function of its abundance *and* its length *and* the library's composition — so counts require normalization before they mean anything (Ch. 12, Ch. 57).

What the measurement carries:

- **Compositionality.** The total read count is fixed by the instrument, not by the sample, so counts are relative abundances. If one gene's expression doubles, every other gene's measured share falls. This is why absolute statements require spike-ins (ERCC controls) or an external scaling factor, and why differential-expression methods estimate size factors rather than using raw totals.
- **Overdispersion.** Replicate variance exceeds the Poisson expectation, which is why negative-binomial models (DESeq2, edgeR) are the standard rather than Poisson (Ch. 58).
- **3′ bias** from degraded RNA (quantified by RIN) and from 3′-counting protocols; **5′ bias** in some full-length protocols.
- **Multi-mapping across isoforms**, which makes transcript-level quantification an inference problem (EM in salmon/kallisto/RSEM) rather than a counting problem, and makes isoform-level estimates far noisier than gene-level ones.
- **Reverse-transcription artefacts**: template switching produces chimeric cDNA and spurious fusion and trans-splicing calls; priming is not uniform.
- **Batch effects** that are typically larger than the biological effect of interest and are confounded with group if the experimental design permits it (Ch. 15).

Variants: long-read RNA-seq resolves full-length isoforms directly (Ch. 59); direct RNA nanopore sequencing avoids reverse transcription and reads modifications; ribosome profiling (Ribo-seq) sequences ribosome-protected fragments and reports translation rather than transcription, which is how small ORFs and translational regulation are detected; metabolic labelling (SLAM-seq, TimeLapse-seq) distinguishes newly synthesized from pre-existing RNA by chemically converting labelled nucleotides so that they are read as mismatches, giving synthesis and decay rates separately.

## Chromatin assays

**ATAC-seq.** A hyperactive Tn5 transposase loaded with adapters inserts preferentially into accessible DNA, simultaneously fragmenting and tagging it. Two PCR cycles and sequencing give a map of open chromatin from as few as 500 cells, and the fragment-length distribution carries nucleosome positioning information (sub-147 bp fragments are nucleosome-free, with periodicity above that). Artefacts: Tn5 has a sequence insertion bias that must be corrected before footprinting; mitochondrial DNA is highly accessible and can consume the majority of reads unless depleted (Omni-ATAC, or CRISPR-based depletion); over-digestion or under-digestion shifts the fragment distribution and changes peak calls.

**ChIP-seq.** Crosslink protein to DNA, fragment the chromatin, immunoprecipitate with an antibody against the protein or histone mark, reverse crosslinks and sequence. The measurement is only as good as the antibody, and antibody quality is the dominant and least-controlled variable in the literature — validation against a knockout is the standard the field does not consistently meet. Other artefacts: "hyper-ChIPable" and blacklisted regions that are enriched regardless of target (the ENCODE blacklist exists for this), crosslinking-induced phantom peaks at highly transcribed loci, and the requirement for an input or IgG control to estimate background. CUT&RUN and CUT&Tag replace immunoprecipitation with targeted enzymatic cleavage in situ (protein A-MNase or protein A-Tn5), which gives much lower background, far fewer cells, and no crosslinking — now the preferred method, though with its own biases toward accessible chromatin.

**Hi-C.** Crosslink, digest with a restriction enzyme or MNase, fill in and biotinylate the ends, ligate in dilute conditions so that ligation occurs preferentially between crosslinked fragments, pull down the junctions, and sequence as paired ends. Each read pair reports one observed proximity event. The resulting matrix is dominated by a steep distance-decay (contact frequency falls roughly as a power law in genomic separation), so the first analysis step is always normalization — matrix balancing (ICE, KR) to remove per-bin coverage bias, then observed/expected to remove distance decay. Resolution scales as the inverse square of read count: a megabase-scale compartment map needs tens of millions of pairs, kilobase-resolution loop calling needs billions. Micro-C uses MNase for nucleosome-resolution contacts. Derivatives trade genome-wide coverage for depth at selected loci (Capture-C, HiChIP, PLAC-seq) or avoid ligation entirely (SPRITE, GAM, Trac-loop). Hi-C is also, separately, the standard scaffolding signal in genome assembly (Ch. 31) and the basis of haplotype phasing at chromosome scale (Ch. 30).

## Single-cell and perturbation assays

**scRNA-seq.** Isolate single cells — droplet encapsulation with barcoded beads (10x Genomics, Drop-seq) or plate-based sorting (Smart-seq) or combinatorial indexing (sci-RNA-seq, SPLiT-seq, which needs no device) — then barcode each cell's transcripts and sequence. Droplet methods measure 10³-10⁵ cells at 1,000-5,000 genes each, 3′-biased, with UMIs; plate methods measure hundreds of cells at full-length coverage and higher sensitivity.

The noise is severe and structured. Capture efficiency is roughly 10-20%, so most transcripts in a cell are never observed, producing counts dominated by zeros — the majority of which are sampling zeros rather than biological zeros, and the distinction is not identifiable per observation. Ambient RNA from lysed cells contaminates every droplet (corrected by CellBender, SoupX). Doublets occur at a rate roughly proportional to loading concentration, around 0.8% per 1,000 cells loaded on standard droplet platforms, and produce apparent intermediate or hybrid cell types. Dissociation itself induces a stress-response signature and selectively destroys fragile cell types, so the cell-type proportions in the data are not the proportions in the tissue — which is why single-nucleus protocols are preferred for brain, muscle and frozen tissue, at the cost of losing cytoplasmic transcripts. All of these are handled in preprocessing (Ch. 60), and all of them interact with the QC thresholds chosen, which means the thresholds are part of the result.

**Perturb-seq** and CRISPR screens with single-cell readout. Deliver a pooled guide RNA library by lentivirus at low multiplicity, so each cell receives one perturbation, then read out both the guide identity and the transcriptome per cell. This converts a screen from one summary phenotype per gene into a full expression profile per perturbation, and it is the principal training data for perturbation-response models (Track E). Its specific problems: guide assignment errors and guide swapping; variable knockdown efficiency in CRISPRi, so a non-response may be a failed perturbation rather than a null effect; multiplicity-of-infection miscalibration producing multi-guide cells; and the fact that the measured effect is confounded with the proliferation effect of the perturbation, since cells that stop dividing are under-represented at the time of collection. Optical pooled screening and image-based readouts (Cell Painting, Ch. 73) provide a complementary, cheaper phenotype.

## Mass spectrometry

Bottom-up proteomics: digest proteins with trypsin, separate the peptides by liquid chromatography, ionize by electrospray, measure precursor m/z (MS1), select precursors and fragment them, measure fragment m/z (MS2). Peptide identity is inferred by matching the fragment spectrum against a database of theoretical spectra from a proteome, with false discovery controlled by a target-decoy strategy (Ch. 75).

Acquisition mode determines the noise structure. **Data-dependent acquisition** selects the most intense precursors for fragmentation, so identification is stochastic and sampling-biased toward abundant peptides — producing the characteristic block-structured missingness of DDA datasets, where a protein is quantified in some runs and not others for reasons unrelated to its abundance. **Data-independent acquisition** fragments all precursors in successive m/z windows, giving reproducible quantification across runs at the cost of highly convolved spectra, which is why DIA depends on spectral libraries or on predicted libraries (Prosit, AlphaPeptDeep) and on specialized deconvolution (DIA-NN).

Other structural limitations: mass spectrometry measures peptides, not proteins, so protein-level inference requires resolving shared peptides among paralogues and proteoforms; ionization efficiency varies by orders of magnitude between peptides, so intensity is not comparable across peptides without a standard; dynamic range in plasma spans more than ten orders of magnitude while the instrument covers four to five, so without depletion or fractionation the measurement sees only the abundant fraction; and post-translational modifications require enrichment (titanium dioxide or IMAC for phosphopeptides) and modification-tolerant search (Ch. 79). Labelling strategies (SILAC metabolic labelling, TMT/iTRAQ isobaric tags) improve relative quantification within a run, with TMT introducing ratio compression from co-isolated precursors.

## Structural methods

**X-ray crystallography** gives high-resolution static structures but requires a crystal, which selects for rigid, well-behaved proteins and imposes crystal-packing contacts that are not biological. Resolution and R-free describe the fit; the deposited coordinates are a model fit to density, and side-chain placement in weak density is substantially less certain than the backbone.

**Cryo-EM** vitrifies the sample and images single particles by transmission electron microscopy; averaging hundreds of thousands of particle images reconstructs a density map. It needs no crystal, works on large complexes and membrane proteins, and — since the detector and algorithm improvements of the mid-2010s — routinely reaches 2-4 Å, with the best cases below 1.5 Å. Its decisive advantage is that heterogeneous samples can be classified into multiple conformational states from one dataset, which makes cryo-EM a measurement of an ensemble rather than a single structure. Its artefacts: preferred orientation at the air-water interface producing anisotropic resolution, beam-induced motion, and — most consequentially for downstream users — the fact that local resolution varies greatly within a map, so parts of a deposited model are far less reliable than the reported global resolution implies. **Cryo-ET** images cellular sections and recovers in-situ structures by subtomogram averaging, at lower resolution but in native context.

**NMR** measures structures and dynamics in solution for smaller proteins, and is the primary experimental source of information about disordered and exchanging states — the regime where crystallography and cryo-EM report nothing and where structure predictors are least reliable (Ch. 5). Hydrogen-deuterium exchange MS, SAXS and crosslinking MS give lower-resolution restraints that are increasingly used to select among predicted models.

## Choosing and reading an assay

Three questions settle most interpretive disputes about a dataset. What is the physical quantity being counted — molecules, ligation junctions, ions, photons, electrons? What is the denominator, and is it fixed by the instrument rather than by the sample? And which steps of the protocol are selective, since every selective step (poly-A capture, immunoprecipitation, size selection, dissociation, ionization, crystallization) defines a subpopulation that the measurement can see and silently excludes the rest.
