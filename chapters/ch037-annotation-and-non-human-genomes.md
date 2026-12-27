# Chapter 37 - Annotation and Non-Human Genomes

- [Structural annotation pipelines](#structural-annotation-pipelines)
  - [Repeat annotation comes first](#repeat-annotation-comes-first)
  - [Evidence-combining pipelines](#evidence-combining-pipelines)
  - [Neural de novo prediction](#neural-de-novo-prediction)
  - [Where structural annotation fails](#where-structural-annotation-fails)
- [Protein-to-genome alignment: miniprot](#protein-to-genome-alignment-miniprot)
- [Gene-content graphs: pangene](#gene-content-graphs-pangene)
- [Annotation liftover](#annotation-liftover)
- [Polyploid and highly heterozygous assembly](#polyploid-and-highly-heterozygous-assembly)
- [Reference production at scale](#reference-production-at-scale)
- [Crop pangenomes](#crop-pangenomes)
- [An annotation pipeline](#an-annotation-pipeline)

An assembly is a string. An annotation asserts which substrings are genes, which parts of them are exons, which reading frame each exon is in, and what the resulting proteins are. Everything downstream of an assembly, expression quantification, variant consequence prediction, comparative genomics, depends on annotation, and annotation quality is the binding constraint for almost every genome outside the handful of model organisms. The Earth BioGenome Project is producing assemblies at a rate that annotation cannot match, and the core annotation tools in production pipelines were, until recently, over a decade old.

## Structural annotation pipelines

Structural annotation predicts gene models: exon-intron structures with coding sequence boundaries. Three evidence classes are available, each with a characteristic failure mode:

| Evidence | What it gives | Where it fails |
|---|---|---|
| Ab initio statistical models | gene models anywhere, no external data | in eukaryotes with large introns, a 2020 benchmark of ab initio predictors across diverse eukaryotes found they miss roughly 50% of annotated exonic nucleotides and predict roughly 50% extra sequence outside exons |
| RNA-seq from the same species | accurate structures, UTRs, isoforms | misses genes not expressed in the sequenced tissues or conditions; adds cost; needs the organism alive and sampled |
| Cross-species protein alignment | a complete gene set and transferred functional annotation | cannot find lineage-specific genes; resolution of exact splice sites degrades with divergence |

No single class suffices and production pipelines combine them.

### Repeat annotation comes first

Transposable elements and tandem repeats occupy the majority of most plant and many animal genomes, generate spurious protein alignments, and carry their own open reading frames that gene finders happily annotate as genes. Repeat annotation is therefore a prerequisite, not a postscript: build a de novo repeat library with RepeatModeler2 (with `-LTRStruct` for structural LTR discovery) or EarlGrey, merge it with a curated library (Dfam, RepBase), and soft-mask the assembly with RepeatMasker. Soft-masking rather than hard-masking matters because gene finders use masked intervals as a prior that downweights, rather than forbids, prediction, and some real genes are repeat-derived.

The Earth BioGenome Project's minimum annotation standard requires exactly this combination: protein-coding and conserved non-coding genes, with repeats found both from curated libraries and de novo.

### Evidence-combining pipelines

**BRAKER3** (Gabriel et al., *Genome Research* 34(5):769, 2024) is the current reference-free standard where RNA-seq is available. The pipeline aligns RNA-seq with HISAT2, assembles transcripts with StringTie2, predicts genes in those transcripts with GeneMarkS-T, converts protein alignments to hints with ProtHint, trains GeneMark-ETP on the resulting high-confidence gene set, trains AUGUSTUS on those genes and predicts with hints, then combines the AUGUSTUS and GeneMark-ETP predictions with TSEBRA.

On eleven benchmark species (*A. thaliana*, *B. terrestris*, *C. elegans*, *D. rerio*, *D. melanogaster*, *G. gallus*, *M. truncatula*, *M. musculus*, *P. tepidariorum*, *P. trichocarpa*, *S. lycopersicum*) with an order-excluded protein database, BRAKER3 had the highest sensitivity and precision per species at both gene and transcript level, with the ranking BRAKER1 < BRAKER2 < TSEBRA < GeneMark-ETP < BRAKER3. The margin is species-dependent and sometimes enormous: in *Gallus gallus*, BRAKER3's gene and transcript F1 exceeded TSEBRA's by 55 and 48 points. Against a close-relatives database on eight species, BRAKER3's mean F1 exceeded Funannotate's by 25.9 points at gene level and 21.6 at transcript level, with Funannotate ahead of MAKER2 by 3.8 and 4.4 points, and the MAKER2 figures are an upper bound because its gene finders were trained on the reference annotations being used as truth. FINDER completed on only 7 of 11 species and scored about 15 gene-level F1 on *D. melanogaster*.

**MAKER2** and **Funannotate** remain in wide use and call Exonerate and Spaln2 respectively for protein alignment. The Ensembl pipeline still relied on GeneWise and Exonerate as of the miniprot paper's writing, and NCBI's Eukaryotic Genome Annotation Pipeline is the other large-scale producer.

### Neural de novo prediction

**Helixer** (Holst et al., *Bioinformatics* 40(12):btae685, 2024; earlier version in *NAR Genomics and Bioinformatics*, 2021) predicts base-level class probabilities (intergenic, UTR, CDS, intron) with a bidirectional neural network over the raw sequence, then decodes primary gene models with a hidden Markov model over those probabilities. It needs no RNA-seq and no protein database at inference time, only a trained cross-species model, which makes it attractive for the EBP regime where thousands of genomes arrive with no species-specific evidence. It predicts one primary model per locus, not isoforms, and its accuracy on a lineage depends on whether that lineage was represented in training.

### Where structural annotation fails

- **Lineage-specific and fast-evolving genes** are invisible to protein-homology evidence and are exactly the genes that are interesting in a newly sequenced species.
- **Gene families with recent paralogs** are systematically miscounted: the aligner places the query protein on the best-scoring copy, which is not necessarily the copy that exists.
- **Processed pseudogenes** outscore their parent genes in spliced alignment, because an unspliced alignment pays no intron penalty.
- **Fragmented or collapsed assemblies** produce fragmented or collapsed gene sets, so BUSCO duplication rates diagnose assembly problems as much as annotation problems (Ch. 32).
- **Annotation is not versioned the way assemblies are.** Two annotations of the same assembly from different pipelines disagree on thousands of loci, and comparative claims across species frequently compare pipeline differences rather than biology.

## Protein-to-genome alignment: miniprot

Protein-to-genome alignment is the single most important cross-species annotation primitive, and before 2022 the only tools practical at whole-genome scale (Spaln2, GenomeThreader, GeMoMa) aligned a few hundred proteins per CPU hour. **miniprot** (Li, *Bioinformatics* 39(1):btad014, 2023) reimplemented the problem with modern techniques and is tens of times faster at comparable accuracy.

**Indexing.** The twenty amino acids are reduced to a 14-group alphabet (SE-B(14), with N and D additionally merged), so a residue fits in 4 bits and a 6-mer in 24. Each genome sequence and its reverse complement are treated as independent strings; all ORFs of at least 30 codons are enumerated and translated, and 6-mers are sampled from them by hashing and keeping those whose hash has a zero low bit, retaining about 50%. Positions are stored binned by 256 so that a 32-bit integer addresses a genome up to $2^{39}$ bp, halving index size against 64-bit positions.

**Chaining.** Because positions are binned, the gap between anchors $(x_i,y_i)$ and $(x_j,y_j)$ is only bounded, not known:

$$g(i,j) = \begin{cases} 3\Delta y - 256(\Delta x - 1) & 3\Delta y < 256(\Delta x - 1)\\ 3\Delta y - 256(\Delta x + 1) & 3\Delta y > 256(\Delta x + 1)\\ 0 & \text{otherwise}\end{cases}$$

with $\Delta x = x_j - x_i$ and $\Delta y = y_j - y_i$, so $g = 0$ means "indistinguishable from no gap at this resolution". The chaining recurrence is minimap2's with gap cost

$$\gamma(g) = \begin{cases} 0 & g = 0\\ \infty & |g| \ge G\\ g/3 + \beta \log_2(g+1) & 0 < g < G\\ \min\{|g|/3,\; \beta\log_2(|g|+1)\} & -G < g < 0\end{cases}$$

where $G$ is the maximum intron length (200 kb by default) and $\beta = 0.75$. The logarithmic term is what permits exons to be joined across introns. The top 30 chains are then re-chained locally with unbinned 5-mers to recover base resolution.

**Alignment.** The dynamic program jointly models affine gaps, frameshifts and splicing, which makes it arguably the most complex pairwise alignment recurrence in routine use. Five auxiliary states carry insertion ($I$), deletion ($D$) and phase-0, phase-1, phase-2 introns ($A$, $B$, $C$):

$$\begin{aligned}
I_{ij} &= \max\{H_{i,j-1}-q,\; I_{i,j-1}\} - e\\
D_{ij} &= \max\{H_{i-3,j}-q,\; D_{i-3,j}\} - e\\
A_{ij} &= \max\{H_{i-1,j}-r-d(i-1),\; A_{i-1,j}\}\\
B_{ij} &= \max\{H_{i-1,j-1}-r-d(i),\; B_{i-1,j}\}\\
C_{ij} &= \max\{H_{i-1,j-1}-r-d(i+1),\; C_{i-1,j}\}\\
H_{ij} &= \max\{H_{i-3,j}+s(i,j),\; I_{ij},\; D_{ij},\; H_{i-1,j-1}-f,\; H_{i-2,j-1}-f,\\
&\qquad\quad H_{i-1,j}-f,\; H_{i-2,j}-f,\; A_{ij}-a(i),\; B_{ij}-a(i-2),\; C_{ij}-a(i-1)\}
\end{aligned}$$

Here $i$ indexes genome bases and $j$ protein residues, $q$ and $e$ are gap open and extend, $f$ is the frameshift penalty, $r$ the intron open cost, and $d(\cdot)$ and $a(\cdot)$ score donor and acceptor splice signals. The four $H_{i-1,j-1}$, $H_{i-2,j-1}$, $H_{i-1,j}$, $H_{i-2,j}$ terms encode the two kinds of frameshift, from inserting one or two bases and from deleting one or two bases within a codon. The formulation is close to Viterbi decoding of the six-state HMM used by GeneWise and Exonerate, with one acknowledged weakness: split codons bridging a phase-1 or phase-2 intron are not scored.

The splice model is derived from observed frequencies rather than a position weight matrix. From human data, 99.81% of acceptor sites are AG and 0.10% are AC, so in BLOSUM scaling an AC acceptor costs $2\log_2(99.81/0.10) \approx 20$. The default model is

$$d(i) = \begin{cases}0 & \texttt{GTA|GTG}\\ 8 & \texttt{GTC|GTT}\\ 15 & \texttt{GC}\\ 21 & \texttt{AT}\\ 30 & \text{otherwise}\end{cases}
\qquad
a(i) = \begin{cases}0 & \texttt{CAG|TAG}\\ 8 & \texttt{AAG|GAG}\\ 21 & \texttt{AC}\\ 30 & \text{otherwise}\end{cases}$$

The recurrence is implemented with striped SIMD dynamic programming using 16-bit scores and 8-way parallelism on SSE2 and NEON, which is over 50 times faster than GeneWise and Exonerate in exact mode. Pseudogene suppression works by rescoring the alignment against the intron-free translated coding region and additionally penalising single-exon alignments by the intron open cost.

Measured results (Li, 2023, Table 1):

| Query proteins to genome | Tool | Time (s) | Confirmed junctions | Base sensitivity | Base specificity |
|---|---|---|---|---|---|
| zebrafish to human | miniprot | 267 | 92.16% | 63.11% | 95.43% |
| zebrafish to human | Spaln2 | 10,708 | 90.44% | 57.16% | 95.11% |
| zebrafish to human | GeMoMa | 8,718 | 75.10% | 67.02% | 88.70% |
| mouse to human | miniprot | 164 | 97.15% | 90.10% | 97.26% |
| mouse to human | Spaln2 | 3,736 | 94.93% | 88.62% | 95.27% |
| mosquito to fruit fly | miniprot | 34 | 87.44% | 56.10% | 96.69% |
| mosquito to fruit fly | Spaln2 | 2,528 | 81.96% | 50.21% | 97.35% |

Peak memory is the trade: 21.8 GB for miniprot against 9.3 GB for Spaln2 on the human target.

**Where it fails.** Spaln2 finds more correct junctions among proteins that both tools align, because it uses a richer splice model that also considers branch sites and has species-trained parameters, and it is more sensitive to short introns and short exons, which miniprot tends to absorb into adjacent alignments; Spaln2 also produces more *false* junctions around small exons, and the paper does not claim to know the right balance. GeMoMa is more sensitive than either and less precise. miniprot aligns each protein independently and cannot merge identical gene models or resolve conflicts between overlapping alignments at the same locus, so it is a component of an annotation pipeline and not a pipeline. It has no ab initio component and so finds nothing with weak protein homology.

## Gene-content graphs: pangene

A whole-genome pangenome graph (Ch. 34) encodes sequence variation but does not say which genes are present, in what order, in what orientation, and in how many copies. minigraph and Minigraph-Cactus cannot align through long segmental duplications and may miss genes there; PGGB collapses paralogs, making individual copies indistinguishable. The HPRC's own analysis of gene-level variation required manual per-haplotype annotation.

**pangene** (Li, Marin and Farhat, 2024) builds a graph whose vertices are genes rather than sequence. Protein sequences are aligned to every input assembly with miniprot, which also supplies approximate annotation as a by-product and tolerates indel errors in the assemblies because it aligns through in-frame stop codons and frameshifts. Vertices are genes, edges join genes adjacent on some input contig, and each contig becomes a walk. The graph is bidirected, so inversions are representable, which bacterial pangenome tools built on protein clustering cannot do.

The hard part is consistent gene selection across genomes. Given orthologous input proteins $v$ and $w$ that both align to the same locus, naively taking the best-scoring hit per genome makes both accessory genes when the preferred answer is to elect one as core. pangene counts $b(v)$, the number of genomes where $v$ outscores every overlapping gene, processes genes in descending $b(v)$, selects $v$ when $b(v) > 0$, and decrements $b(w)$ for each genome where $w$'s best mapping overlaps $v$ but scores higher. Orthologs overlap at their best positions and so only one survives; paralogs map to different positions and both survive.

Two graph-topology heuristics then repair annotation errors that scoring alone cannot:

- A gene whose true locus is absent from a haplotype gets mapped to a paralog. The canonical example is a chromosome-X gene with a weaker autosomal hit aligned to a male assembly's haploid X: miniprot reports only the X hit when the autosomal hit scores 3% lower, but in a phased male haplotype lacking X the autosomal hit is all there is. pangene marks $x \to y$ false when some $x \to z$ exists with $y$ and $z$ on different contigs in every genome and $S(x|y) < S(x|z) \cdot r_1$ ($r_1 = 0.95$), then filters all alignments of $x$ incident to a false edge.
- A gene deleted in evolution interferes with its paralogs: *CYP2D6* is longer than *CYP2D7* and so outscores it on a haplotype that carries only *CYP2D7*. pangene marks $x \to y$ low priority when some $x \to z$ has $y$ and $z$ on the same contig in some genome and $S(x|y) < S(x|z)\cdot r_2$ ($r_2 = 0.98$), and prefers unmarked genes.

Gene-content variation is then read off as **generalized bibubbles**, the bidirected-graph analogue of superbubbles (Ch. 36), which capture local gene order, copy number and orientation changes.

Reported results. A protein set of 19,421 sequences (GENCODE v45 Ensembl-canonical protein-coding transcripts, read-through and mitochondrial transcripts removed, plus 20 manually added HLA-DRB genes and alleles from IPD-IMGT/HLA and 15 KIR genes from IPD-KIR) aligned against GRCh38 and T2T-CHM13 gives a graph of 19,088 genes and 19,390 edges, with 91 generalized bibubbles of 100 genes or fewer, involving 691 genes affected by copy, order or orientation change between the two references, including known events at *PDPR*, *SMN2*, *HPR*, *ORM1*, *CCL4*, *NCF1* and the amylase cluster. On 100 human haplotypes (47 HPRC samples, CN1, YAO, GRCh38 and CHM13), graph construction took under a minute and bibubble finding under a second, yielding 266 bibubbles, reduced to 209 by pruning single-contig edges and to 163 by additionally dropping about 2,000 single-coding-exon genes. The annotation by-product is close to curated annotation: only 4 of 19,043 shared gene locations differ from GENCODE, and 41 of 18,676 from Ensembl's CHM13 annotation, with pangene arguably correct in several of the disputed cases including the RCCX cluster.

The presence-absence result is the one worth remembering. Of 16,315 autosomal multi-exon genes, 3.4% are absent from at least one haplotype and 0.4% ($n = 58$) are present in half or fewer; excluding genes with paralogs at 95% identity or above leaves **14**. Almost every human protein-coding gene, or a close paralog standing in for it, is present in the majority of human haplotypes.

On bacteria, pangene is competitive with purpose-built tools: 152 *M. tuberculosis* strains gave 4,216 genes with 3,774 core (present in $\ge 99\%$) against Panaroo's 4,207/3,769 and PPanGGOLiN's 4,744/3,660; 50 *E. coli* strains gave 13,902/3,118 against 14,342/3,065 and 14,291/3,038. Differences between the tools trace to thresholds on homology resolution rather than to algorithmic capability.

**Where it fails.** The construction algorithm is explicitly ad hoc, tuned against known human variants, with no global optimisation formulation; the authors state they could not find one that reliably encodes known variation. Genes are atomic units, so exon gain and loss and gene fusion are unmodelled. The default filter dropping genes with more than 10 edges or connecting more than 3 distant loci removed 6 genes in *M. tuberculosis* and 848 in the more diverse *E. coli* set, so the defaults do not transfer across diversity levels. Adding outgroups actively hurts: including ten great-ape haplotypes reduced the number of human-polymorphic bibubbles from 163 to 131, because chromosome-scale rearrangements merge small bibubbles into large ones, demonstrated at the *LRRC37A* paralogs where connecting 17q21.31 and 17q24.1 destroyed the human *MAPT* inversion bibubble. Finding generalized bibubbles efficiently is an open problem, so pangene does not scale to sequence-level pangenome graphs.

## Annotation liftover

Liftover transfers an existing annotation from one assembly to another. Two paradigms:

**Chain-based.** UCSC `liftOver` and **CrossMap** consume a precomputed alignment chain file and convert feature coordinates through it. CrossMap handles BAM, VCF, BED, GFF, wig and BigWig with a uniform interface, which makes it the right tool for moving large numbers of non-genic features. Both are purely coordinate transformations: they know nothing about exon structure, reading frame or gene integrity, so a feature that spans a chain break is dropped or truncated and the result can be a gene model with a broken frame.

**Alignment-based.** **Liftoff** (Shumate and Salzberg, *Bioinformatics* 37(12):1639-1643, 2021) aligns the reference *gene sequences*, exons and introns together, to the target with minimap2 (up to 50 secondary alignments, end bonus 5 to favour end-to-end placement). Alignments are split at indels into gapless blocks; blocks without exon sequence are dropped; the remainder become nodes of a graph with edges only between blocks on the same contig and strand, in correct 5' to 3' order, and not stretched beyond twice the reference span. Edge weights penalise exon mismatches (2), exon gap open (2) and gap extend (1) while ignoring intronic differences entirely, and Dijkstra's algorithm on the resulting graph yields the target exon coordinates. Paralogs are resolved after the fact: gene pairs landing on overlapping loci are detected, the lower-identity gene is remapped excluding blocks that overlap its homolog, and is reported unmapped if no valid alternative exists. An optional extra-copy mode searches for additional copies above a user-set identity threshold after the main annotation is placed, which added 5,799 copies in wheat at a 100% identity threshold.

Measured: GRCh37 to GRCh38 over 27,459 protein-coding and lncRNA genes from GENCODE v19, 27,422 mapped (99.87%) at mean exon identity 99.97%, with 361 genes (1.3%) changing relative order; UCSC `liftOver` failed on 125 of these genes, of which Liftoff mapped 63 end to end and 27 partially. GRCh38 to chimpanzee PTRv2 over 19,878 protein-coding genes, 19,543 mapped (98.31%) at mean exon identity 98.21%; `liftOver` failed on 597, of which Liftoff mapped 78 end to end and 417 partially.

**Beyond pairwise liftover.** The **Comparative Annotation Toolkit** (CAT) projects annotation through a whole-genome Cactus alignment and is what produced CHM13 annotation alongside Ensembl's. **TOGA** (Kirilenko et al., *Science* 380:6643, eabn3107, 28 April 2023) reframes the problem as joint annotation and orthology inference: it scores pairwise alignment chains with an XGBoost classifier on features including intronic and intergenic alignment and synteny to decide whether a chain marks an orthologous locus, projects coding exons into each such locus with CESAR 2.0, checks reading-frame intactness, flags gene-inactivating mutations (frameshifts, premature stops, splice-site disruptions), and assigns orthology type. Applied to 488 placental mammal assemblies (427 species) and 501 bird assemblies (476 species), with pilots on turtles, fish, sea urchins, hawk moths and Brassicaceae. Classifier cross-validation accuracy was 99.41% for single-exon and 99.23% for multi-exon genes; gene-loss specificity on 11,161 conserved genes was 99.80 to 99.89%; against Ensembl Compara it recovered 97.6% (rat), 98.9% (cow) and 96.5% (elephant) of orthologs with the same orthology type for over 90% of those recovered; and by BUSCO it scored higher than Ensembl for 97% of species and higher than NCBI for 91.5% using human as reference. **LiftOn** (Chao et al., *Genome Research* 35(2):311, 2025) combines DNA and protein alignments to improve on DNA-only liftover, which addresses the frame-integrity problem directly.

**Where liftover fails.** It cannot annotate what the source annotation lacks, so lineage-specific genes in the target are invisible by construction and every liftover annotation inherits the source's biases and errors. It fails at exactly the loci where assemblies differ most, which are the loci a new assembly was built to resolve: copy-number-variable gene families, segmental duplications, and structurally divergent immune loci. And liftover between assemblies of the *same* species is routinely treated as safe when it is not: 1.3% of genes changed relative order between GRCh37 and GRCh38, which is a large number of genes to silently reorder in a resource that downstream tools treat as a coordinate authority.

## Polyploid and highly heterozygous assembly

Diploid human assembly (Ch. 30) assumes two haplotypes of comparable size with roughly balanced coverage. Plants, many fish and amphibians, and most crops break both assumptions.

**Establish ploidy and heterozygosity before assembling.** GenomeScope2 fits a $k$-mer spectrum model to estimate genome size, heterozygosity and repetitiveness, and Smudgeplot infers ploidy from the coverage relationships of heterozygous $k$-mer pairs. Getting this wrong wastes the entire assembly: a tetraploid assembled as a diploid produces a collapsed mosaic, and a highly heterozygous diploid assembled as haploid produces an inflated assembly with duplicated BUSCOs.

**False duplication** is the characteristic artefact of heterozygous diploid assembly: divergent allelic regions fail to collapse and appear as separate contigs, inflating assembly size and BUSCO duplication. `purge_dups` removes them using read depth and self-alignment, and the Galaxy VGP pipeline runs it as a dedicated stage, noting that it is usually unnecessary for trio data because trio binning separates haplotypes by parental $k$-mers instead of by collapse.

**Polyploid phasing.** hifiasm (UL) (Cheng et al., *Nature Methods*, 2024; arXiv:2306.03399) is, per the authors, the only feasible solution for haplotype-resolved polyploid assembly. Its double-graph framework builds one string graph from HiFi reads and a second from ultralong ONT reads encoded as integer sequences of HiFi-graph unitigs, then merges the two. The polyploid extension generalises diploid graph binning: when emitting one haplotype's assembly, all vertices carrying other haplotypes' markers are discarded from the graph.

Reported outcomes relevant here: on an autotetraploid potato, both hifiasm (UL) and HiFi-only hifiasm assembled four haplotypes using genetic-map information from progeny, with ultralong integration improving both contiguity and BUSCO completeness; phasing switch and hamming error rates for the four potato haplotypes ranged from 0.08%/0.40% to 0.20%/2.04% with ultralong reads. On haploid *Arabidopsis thaliana* Col-0, hifiasm (UL) produced exactly five contigs of 500 kb or longer, three of them telomere to telomere (chromosomes 1, 3, 5), with chromosomes 2 and 4 complete except for the rDNA arrays on their short arms, against one T2T contig for Verkko on the same data. Across 22 human HPRC samples hifiasm (UL) was 8 to 15 times more cost-effective than Verkko on cloud compute.

**The polyploid constraint that matters.** The genetic-map-based route requires progeny, which is a breeding programme, not a bioinformatics step. The experimental single-sample Hi-C route on autotetraploid potato produced four haplotypes with worse phasing accuracy and contiguity and, critically, *imbalanced* assemblies, one haplotype 20% larger than the others, because Hi-C phasing algorithms were designed for two bins. Polyploid Hi-C phasing remains unsolved.

Autopolyploids (several copies of one ancestral genome, as in potato) and allopolyploids (combined subgenomes from different ancestors, as in bread wheat) differ in difficulty. Allopolyploid subgenomes are divergent enough to separate by sequence, so the problem reduces to assembling several diploids and correctly assigning subgenomes. Autopolyploid homologs are nearly identical, so separating them requires linkage information that short- and long-read data alone do not carry.

## Reference production at scale

**The Vertebrate Genomes Project** (Rhie et al., *Nature* 592:737-746, 2021) established the quality standard and the error taxonomy for automated vertebrate assembly. Its current Galaxy implementation (Larivière et al., *Nature Biotechnology*, 2024) organises the pipeline as ten numbered workflows: MitoHiFi for the mitogenome with BOLD and MITOS checks (0); Meryl plus GenomeScope2 for $k$-mer profiling, with and without parental reads (1, 2); hifiasm in HiFi-only, Hi-C-phased and trio-phased modes (3, 4, 5); purge_dups (6); Bionano Solve scaffolding (7); SALSA2 or YaHS Hi-C scaffolding with Arima mapping and PretextMap contact maps (8); and dustmasker, Kraken2 and blastn decontamination (9). QC at every stage uses gfastats, BUSCO and Merqury.

Across 51 genomes (14 mammals, 15 birds, 8 reptiles, 4 amphibians, 10 fish; 590 Mb to 8.5 Gb, with one royal ground snake found to be triploid), assemblies averaged about 96% gene completeness and 99% $k$-mer completeness with about 1.93% duplicated genes; contaminants were under 0.19% of assembled sequence; MitoHiFi recovered 25 of 51 mitogenomes, best in mammals (11 of 14). In zebra finch, the trio HiFi assembly reached consensus QV about 48 against 39.4 for the older CLR assembly. The VGP recommendation is at least 30x each of HiFi and Hi-C per haplotype, so 60x for a diploid genome, and Hi-C phasing is recommended when parental data are unavailable because it reduces the need for purging.

**The Earth BioGenome Project** sets the scale target. As of 14 September 2024, EBP-affiliated projects had generated 1,667 genomes meeting the minimum EBP reference metrics, with a further 1,798 EBP-quality genomes deposited in INSDC by others; by the end of 2024, EBP-affiliated projects had publicly released about 2,000 high-quality assemblies covering more than 500 eukaryotic families. Output ran at about 50 genomes per month in 2023, double the 2022 rate. Phase I targeted a reference genome per eukaryotic family (about 10,000), revised to sampling all phyla and at least 50% of families. Phase II proposes collecting 300,000 species and sequencing 150,000 to reference quality over four years, including representatives of at least 50% of genera (about 80,000 species), which requires over 3,000 genomes per month and is costed at about US$1.1 billion including a US$0.25 billion Foundational Impact Fund. Phase III targets the remaining roughly 1.5 million named species of the 1.67 million total.

The reference quality standard is a contig N50 of about 1 Mb, chromosome-scale scaffolds, over 95% of sequence placed in chromosomes, and a base error rate below 1 in 10,000, abbreviated "6.C.Q40". Annotation minimums are protein-coding plus conserved non-coding genes with curated-plus-de-novo repeat annotation, at least 50 million short-read RNA-seq read pairs from a single library per species, and quality assessment with BUSCO, compleasm and OMArk.

The arithmetic is the point. Phase II requires a sixty-fold increase in throughput over the 2023 rate, which forecloses manual curation (Ch. 31) and per-species RNA-seq optimisation and makes the annotation bottleneck structural rather than incidental.

## Crop pangenomes

Crop genomes combine every difficulty above: polyploidy, high repeat content, structural variation at agronomically relevant loci, and domestication bottlenecks that make wild relatives the interesting samples.

The **tomato super-pangenome** (Li et al., *Nature Genetics*, 2023) assembled 11 chromosome-scale genomes from 9 wild and 2 cultivated accessions spanning 10 tomato species, using PacBio long reads with Hi-C scaffolding (plus Bionano optical maps for *S. galapagense*), and combined them with two previously released genomes. Relative to the *S. galapagense* reference, the 12 accessions carry about 103,000 insertions, 120,000 deletions, 42,000 copy-number variants, 23,500 translocations and 1,320 inversions under 1 Mb; the vg graph (v1.38.0) integrates 360,189 SVs from these genomes and 100 previously published ones. The pangenome recovered 9,320 non-redundant genes absent from the earlier tomato pangenome. SV-based GWAS on 321 accessions over 32 flavour-related compounds and 362 fruit metabolites found significant signals for 17 flavour volatiles and 249 metabolites, with about 21% of QTLs detected only through SVs and a 347 bp deletion linked to geranylacetone content.

That last figure is the argument for crop pangenomes in one number: a fifth of the detectable genetic architecture of these traits is invisible to SNP-based association because the causal variants are structural.

Construction-tool choice matters more in plants than in human, because the assemblies are more divergent and more repetitive. The standardised evaluation across *Sorghum*, soybean, rapeseed and barley (Kopalli et al., *GigaScience*, 2025; figures in Ch. 34) found Minigraph-Cactus the balanced choice, minigraph too coarse, and PGGB too expensive to index for mapping at those genome sizes, while pairwise assembly-to-assembly callers outperformed all three on simulated truth.

## An annotation pipeline

The following Nextflow DSL2 workflow implements the standard evidence-combining annotation for a newly assembled non-model genome: repeat library and soft-masking, RNA-seq alignment, protein-to-genome alignment with miniprot, gene prediction with BRAKER3, optional liftover from a related annotated species, and completeness assessment.

```nextflow
#!/usr/bin/env nextflow
nextflow.enable.dsl = 2

params.assembly      = null          // target genome FASTA
params.proteins      = null          // protein FASTA (e.g. OrthoDB clade set)
params.rnaseq        = null          // glob: '/data/rna/*_{1,2}.fastq.gz'
params.ref_genome    = null          // optional: related species FASTA
params.ref_gff       = null          // optional: related species GFF3
params.busco_lineage = 'vertebrata_odb10'
params.omamer_db     = null          // optional: OMAmer database for OMArk
params.outdir        = 'results'
params.species       = 'target'

process REPEAT_LIBRARY {
    tag "${fasta.baseName}"
    cpus 32
    memory '64 GB'
    container 'dfam/tetools:1.89'
    publishDir "${params.outdir}/repeats", mode: 'copy'

    input:
    path fasta

    output:
    path 'families.fa', emit: library

    script:
    """
    BuildDatabase -name rmdb ${fasta}
    RepeatModeler -database rmdb -threads ${task.cpus} -LTRStruct
    cp rmdb-families.fa families.fa
    """
}

process SOFTMASK {
    tag "${fasta.baseName}"
    cpus 32
    memory '48 GB'
    container 'dfam/tetools:1.89'
    publishDir "${params.outdir}/repeats", mode: 'copy'

    input:
    path fasta
    path library

    output:
    path "${fasta.baseName}.softmasked.fa", emit: masked
    path '*.tbl',                            emit: table

    script:
    """
    RepeatMasker -lib ${library} -xsmall -gff -pa ${task.cpus} -dir . ${fasta}
    mv ${fasta}.masked ${fasta.baseName}.softmasked.fa
    """
}

process HISAT2_INDEX {
    cpus 16
    memory '64 GB'
    container 'quay.io/biocontainers/hisat2:2.2.1--h87f3376_5'

    input:
    path masked

    output:
    tuple path('idx*.ht2'), val('idx'), emit: index

    script:
    """
    hisat2-build -p ${task.cpus} ${masked} idx
    """
}

process HISAT2_ALIGN {
    tag "${sid}"
    cpus 16
    memory '32 GB'
    container 'quay.io/biocontainers/hisat2:2.2.1--h87f3376_5'

    input:
    tuple val(sid), path(reads)
    tuple path(index), val(prefix)

    output:
    path "${sid}.bam", emit: bam

    script:
    """
    hisat2 -p ${task.cpus} -x ${prefix} \\
           -1 ${reads[0]} -2 ${reads[1]} \\
           --dta --max-intronlen 200000 \\
           --summary-file ${sid}.hisat2.log \\
      | samtools sort -@ 4 -m 2G -o ${sid}.bam -
    samtools index ${sid}.bam
    """
}

process MERGE_BAM {
    cpus 8
    container 'quay.io/biocontainers/samtools:1.19--h50ea8bc_0'
    publishDir "${params.outdir}/rnaseq", mode: 'copy'

    input:
    path bams

    output:
    path 'rnaseq.bam', emit: bam

    script:
    """
    samtools merge -@ ${task.cpus} -o merged.bam ${bams}
    samtools sort -@ ${task.cpus} -o rnaseq.bam merged.bam
    samtools index rnaseq.bam
    """
}

process MINIPROT {
    cpus 32
    memory '64 GB'
    container 'quay.io/biocontainers/miniprot:0.13--he4a0461_0'
    publishDir "${params.outdir}/miniprot", mode: 'copy'

    input:
    path masked
    path proteins

    output:
    path 'miniprot.gff3', emit: gff

    script:
    // -I  infer maximum intron size from genome size
    // -u  output GFF3 with the gene/mRNA/CDS hierarchy
    // --outs=0.97  report secondary alignments within 3% of the best score,
    //              which is what pangene relies on for paralog resolution
    """
    miniprot -t ${task.cpus} -d genome.mpi ${masked}
    miniprot -t ${task.cpus} -Iu --gff --outs=0.97 \\
             --outn=5 genome.mpi ${proteins} > miniprot.gff3
    """
}

process BRAKER3 {
    cpus 48
    memory '128 GB'
    container 'teambraker/braker3:v3.0.8'
    publishDir "${params.outdir}/braker3", mode: 'copy'

    input:
    path masked
    path rnabam
    path proteins

    output:
    path 'braker/braker.gff3', emit: gff
    path 'braker/braker.aa',   emit: proteins

    script:
    """
    braker.pl --genome=${masked} \\
              --bam=${rnabam} \\
              --prot_seq=${proteins} \\
              --species=${params.species} \\
              --threads=${task.cpus} \\
              --gff3 \\
              --workingdir=braker
    """
}

process LIFTOFF {
    cpus 16
    memory '48 GB'
    container 'quay.io/biocontainers/liftoff:1.6.3--pyhdfd78af_0'
    publishDir "${params.outdir}/liftoff", mode: 'copy'

    input:
    path masked
    path ref_genome
    path ref_gff

    output:
    path 'liftoff.gff3',  emit: gff
    path 'unmapped.txt',  emit: unmapped

    script:
    // -copies with -sc searches for extra gene copies above an identity
    // threshold; -polish repairs frame-breaking projections
    """
    liftoff -g ${ref_gff} \\
            -o liftoff.gff3 \\
            -u unmapped.txt \\
            -copies -sc 0.95 \\
            -polish \\
            -p ${task.cpus} \\
            ${masked} ${ref_genome}
    """
}

process COMBINE {
    cpus 8
    memory '32 GB'
    container 'quay.io/biocontainers/agat:1.4.0--pl5321hdfd78af_0'
    publishDir "${params.outdir}/annotation", mode: 'copy'

    input:
    path gffs

    output:
    path 'combined.gff3', emit: gff

    script:
    def args = gffs.collect { "--gff ${it}" }.join(' ')
    """
    agat_sp_merge_annotations.pl ${args} --out merged.gff3
    agat_sp_fix_overlaping_genes.pl --gff merged.gff3 --out combined.gff3
    """
}

process EXTRACT_PROTEINS {
    cpus 4
    container 'quay.io/biocontainers/agat:1.4.0--pl5321hdfd78af_0'
    publishDir "${params.outdir}/annotation", mode: 'copy'

    input:
    path gff
    path masked

    output:
    path 'proteins.faa', emit: faa

    script:
    """
    agat_sp_extract_sequences.pl --gff ${gff} --fasta ${masked} \\
        --type cds --protein --output proteins.faa
    """
}

process BUSCO {
    cpus 16
    memory '32 GB'
    container 'quay.io/biocontainers/busco:5.7.1--pyhdfd78af_0'
    publishDir "${params.outdir}/qc", mode: 'copy'

    input:
    path faa

    output:
    path 'busco/short_summary*', emit: summary

    script:
    """
    busco -i ${faa} -m proteins -l ${params.busco_lineage} \\
          -c ${task.cpus} -o busco --offline || \\
    busco -i ${faa} -m proteins -l ${params.busco_lineage} \\
          -c ${task.cpus} -o busco
    """
}

process OMARK {
    cpus 8
    memory '32 GB'
    container 'quay.io/biocontainers/omark:0.3.0--pyh7cba7a3_0'
    publishDir "${params.outdir}/qc", mode: 'copy'

    input:
    path faa
    path omamer_db

    output:
    path 'omark/', emit: report

    script:
    """
    omamer search --db ${omamer_db} --query ${faa} --out proteins.omamer
    mkdir -p omark
    omark -f proteins.omamer -d ${omamer_db} -o omark
    """
}

workflow {
    // file() rather than Channel.fromPath(): these are singletons consumed by
    // several processes, and a queue channel would be exhausted by the first.
    assembly = file(params.assembly, checkIfExists: true)
    proteins = file(params.proteins, checkIfExists: true)

    library = REPEAT_LIBRARY(assembly)
    SOFTMASK(assembly, library.library)
    // .first() converts a single-item queue channel into a value channel so it
    // can be reused by HISAT2_INDEX, MINIPROT, BRAKER3, LIFTOFF and extraction.
    masked = SOFTMASK.out.masked.first()

    index = HISAT2_INDEX(masked)
    reads = Channel.fromFilePairs(params.rnaseq, checkIfExists: true)
    aligned = HISAT2_ALIGN(reads, index.index.first())
    rnabam = MERGE_BAM(aligned.bam.collect())

    mp = MINIPROT(masked, proteins)
    br = BRAKER3(masked, rnabam.bam, proteins)

    evidence = br.gff.mix(mp.gff)
    if (params.ref_genome && params.ref_gff) {
        lo = LIFTOFF(
            masked,
            file(params.ref_genome, checkIfExists: true),
            file(params.ref_gff, checkIfExists: true)
        )
        evidence = evidence.mix(lo.gff)
    }

    combined = COMBINE(evidence.collect())
    faa = EXTRACT_PROTEINS(combined.gff, masked)
    BUSCO(faa.faa)
    if (params.omamer_db) {
        OMARK(faa.faa, Channel.fromPath(params.omamer_db, checkIfExists: true))
    }
}
```

Three design decisions in this pipeline are worth defending. Repeat library construction runs first and feeds soft-masking, because every later stage is degraded by unmasked transposons, and this is also the longest single stage. miniprot runs with `--outs=0.97` to retain near-best secondary alignments rather than only the single best hit, because the single-best-hit behaviour is precisely what misassigns genes to paralogs when the true locus is absent from the assembly, and the downstream combination step needs to see the alternatives. And the combination step uses AGAT rather than a scoring-based consensus such as EVidenceModeler because, with BRAKER3 already performing evidence integration internally, a second scoring layer double-counts the same evidence; EVidenceModeler is the right choice when combining independent predictors that have not themselves integrated evidence.

The pipeline deliberately stops at structural annotation plus completeness assessment. BUSCO measures presence of expected single-copy orthologs and is the standard; compleasm reimplements it with a miniprot backend and is substantially faster; OMArk additionally detects contamination and over-annotation, which BUSCO cannot, and the EBP annotation standard names all three. Functional annotation (InterProScan, eggNOG-mapper) and non-coding annotation are separate stages whose inputs are this pipeline's outputs.

For a set of related assemblies, the natural continuation is a gene-content graph: run the same protein set through miniprot against every assembly and feed the resulting alignments to pangene, which yields an approximate consistent annotation of all of them plus the gene presence-absence and copy-number structure that per-assembly annotation cannot express.
