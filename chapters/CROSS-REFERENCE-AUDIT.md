# Cross-Reference Audit

Audited at commit `1184690`, covering all 512 written chapters and Appendices A through H. Chapter 106 is not written; pointers to it are reported, not repaired.

Severity A: the reader is sent to the wrong chapter, or the target states the opposite. B: the specific content promised is absent or differs. C: weak; the target touches it only in passing. "Fix" is the chapter that holds the content; a dash means none was found, so the sentence needs rewording.

This report is findings only. Fixes are a separate pass, and each target should be confirmed again there rather than applied mechanically: the previous round of fixes corrected its own audit three times.

## Findings

| Sev. | Citing chapter | Citing sentence | Target | What is wrong | Fix |
|---|---|---|---|---|---|
| A | Ch. 18, line 264 | For engineered constructs, SBOL is the interchange format and a repository with resolvable part identifiers (Ch. 7) is the practical mechanism. | Ch. 7 (Classical Genetic Engineering) | Ch. 7 has no SBOL, no registry and no part identifiers; its one near hit is "part libraries are curated rather than assembled ad hoc", about Type IIS domestication. Ch. 309 has a section headed "The iGEM Registry and its data quality" and states that "SynBioHub is the reference repository implementation, serving SBOL over HTTP with SPARQL query". | Ch. 309 |
| A | Ch. 99, line 5 | Read alignment, duplicate marking and variant calling in general are Ch. 37-41. | Ch. 37-41 | Two of the three promised topics are outside the range. Duplicate marking greps to zero across ch037-ch041 and to seven hits in ch026. Read alignment is Ch. 23 (BWA-MEM2, minimap2). Ch. 37 is annotation and holds none of the three. | Ch. 23, Ch. 26, Ch. 38-41 |
| A | Ch. 102, line 7 | Read mapping and variant calling in general are Ch. 37-41; amplicon-scheme primer dropout belongs here, because it determines what a surveillance genome contains. | Ch. 37-41 | Read mapping is absent from Ch. 37-41 and is Ch. 23. Ch. 37 is annotation, not calling. | Ch. 23, Ch. 38-41 |
| A | Ch. 320, line 136 | Serine integrases (Ch. 312, Ch. 329) give unidirectional, orthogonal operations suited to defined edits rather than random diversification. | Ch. 312 (Chassis and Host Engineering) | Ch. 312 names no integrase, no att site and no orthogonal set, and explicitly defers them: "a large serine integrase whose mechanism, orthogonal att sets and attL/attR scars are covered in Ch. 428". The Ch. 329 half is sound. | Ch. 428, keeping Ch. 329 |
| A | Ch. 329, line 72 | A serine integrase (Bxb1, phiC31, TP901-1, and the curated orthogonal sets, Ch. 312) catalyses recombination between attB and attP, producing attL and attR. | Ch. 312 (Chassis and Host Engineering) | Same deferral. Ch. 428 carries all of it: "Serine integrases (Bxb1, phiC31, TP901-1, phiBT1) catalyse unidirectional recombination between two ~40-50 bp sites, attB and attP, producing attL and attR". | Ch. 428 |
| A | Ch. 382, line 41 | Regulatory submissions increasingly ask how a molecule was selected (Ch. 417). | Ch. 417 (Regulatory Science for AI Itself) | Ch. 417 states the opposite four times, including "the FDA draft guidance states that AI used in drug discovery is outside its scope" and the table row "AI in discovery / Nothing / None / None". | reword: regulators do not currently ask (Ch. 417), leaving IP and failure analysis as the reasons |
| A | Ch. 487, line 113 | **Muscle** is reachable systemically at doses near the toxicity ceiling, which is why capsid potency rather than editing efficiency is the limiting variable (Ch. 431). | Ch. 431 (AAV Capsid Engineering with ML) | Ch. 431 never mentions muscle. Ch. 432 has it: "Skeletal muscle is a large mass with accessible vasculature... the dose required to transduce the whole musculature is what makes Duchenne programmes dose-limited." The preceding bullet already cites Ch. 432. | Ch. 432 |
| A | Appendix A, line 423 | VAMPnets replace the fixed basis with a neural network trained on the same score, learning the featurization and the discretization jointly (Ch. 214). | Ch. 214 (Dynamics as a Learned Representation) | No VAMP or Koopman content in Ch. 214. Ch. 207 has it: "VAMPnets (Mardt et al., *Nat. Commun.* 2018) learn featurization and a soft state assignment end-to-end by maximizing the VAMP-2 score". | Ch. 207 |
| A | Appendix G, line 129 | **MAGE.** Multiplex automated genome engineering... generating combinatorial genomic diversity in a population rather than one edit in one strain (Ch. 321). | Ch. 321 (Genome Writing Beyond Yeast) | MAGE does not appear in Ch. 321. It is named in Ch. 345, Ch. 358 and Ch. 404 only. | Ch. 358, or Ch. 345 for the recoding use |
| B | Ch. 6, line 13 | RTK-RAS-MAPK and PI3K-AKT alterations dominate driver catalogues (Ch. 51). | Ch. 51 (Driver Discovery) | Ch. 51 is methodology for producing catalogues, not their pathway composition: no RAS, MAPK or PI3K content at all. Ch. 49 has one RAS mention and no pathway section. | - |
| B | Ch. 19, line 17 | Illumina DRAGEN... competitive in accuracy benchmarks (Ch. 47) rather than merely in speed. | Ch. 47 (Benchmarking Variant Calls) | DRAGEN does not appear in Ch. 47; its only named caller is DeepVariant. Ch. 38's two DRAGEN mentions are architectural. No chapter reports DRAGEN accuracy results. | Ch. 38 for DRAGEN itself; the accuracy claim needs a source |
| B | Ch. 22, line 214 | Alignment-free clustering first, via Linclust or MMseqs2 `cluster` (Ch. 21), reduces N before alignment. | Ch. 21 (Database Search and Heuristic Alignment) | Ch. 21 covers MMseqs2 as a search tool but never its clustering module and never Linclust. Book-wide, Linclust appears only in Ch. 22 itself and Ch. 81. | no canonical chapter for sequence clustering; Ch. 14 has `mmseqs easy-cluster` for split design |
| B | Ch. 25, line 3 | Every error mode downstream of a nanopore run (Ch. 26, Ch. 31) traces back to properties of that current. | Ch. 31 (Scaffolding, Gap Filling, and Curation) | Ch. 31 does not trace nanopore error modes; its one relevant clause forwards them to Ch. 33. Ch. 33 develops them: "the signal distinguishing n from n+1 identical bases is duration, not identity". The Ch. 26 half is sound. | Ch. 33 |
| B | Ch. 74, line 258 | Vendor formats are converted to the open mzML standard... the format details are in Ch. 27. | Ch. 27 (File Formats and Interchange) | Ch. 27 has no mass-spectrometry format content: mzML greps to zero. Book-wide mzML appears in Ch. 13, 74, 77, 80 only. | - |
| B | Ch. 101, line 5 | Pathogen-directed environmental surveillance is Ch. 108, sedimentary DNA Ch. 99. | Ch. 99 (Ancient DNA and Admixture) | No sedimentary-DNA content in Ch. 99: sediment, sedaDNA, permafrost and lake core all grep to zero. Book-wide, sedaDNA matches Ch. 101 only. | - (reword to cite Ch. 99 for aDNA damage and authentication) |
| B | Ch. 103, line 110 | Scheme construction is a core-genome definition problem (Ch. 95). | Ch. 95 (Comparative Genomics) | Ch. 95 never defines a core genome; its ortholog-inference section is cross-species orthogroups, not within-species locus presence thresholds. | - |
| B | Ch. 104, line 367 | ...ignoring this distorts branch lengths and inflates apparent rate variation (detection and partitioning are Ch. 93). | Ch. 93 (Phylogenetic Inference) | Ch. 93's "Partitions and mixtures" is partitioned substitution models, not recombination-breakpoint detection. Recombination appears once, in passing. | - (Ch. 103 has the only substantive mention) |
| B | Ch. 108, line 7 | Metagenomic assembly, binning and classifier internals are Part X (Ch. 86-92). | Part X, cited as Ch. 86-92 | The Part is right; the range excludes both promised topics. Assembly and binning is Ch. 85, classifier internals Ch. 84. Ch. 86 begins at MAG quality. | Part X (Ch. 84-92) |
| B | Ch. 115, line 296 | The general remedy is to model the two populations as correlated traits (Ch. 109). | Ch. 109 (Quantitative Genetics Foundations) | Ch. 109's single near hit is a tooling remark about ASReml-R. Ch. 112 has the machinery, including the genetic correlation between environments. | Ch. 112 |
| B | Ch. 144, line 13 | ...the stated goal is readily deliverable DNA-binding domains for gene regulation and editing (Ch. 427, Ch. 420). | Ch. 420 (Off-Target Prediction) | Ch. 420 is guide scoring only; deliver, compact, editing and gene regulation all grep to zero. The Ch. 427 half is correct. | Ch. 429 (compaction for delivery) or Ch. 430 |
| B | Ch. 160, line 17 | MMFF94, GFN2-xTB, wB97X-D/6-31G* and DLPNO-CCSD(T) rank conformers differently... Ch. 192 covers what each level of theory encodes. | Ch. 192 (Quantum Chemistry Essentials) | Ch. 192 covers only the two ab initio levels; semi-empirical, xTB, GFN and MMFF all grep to zero. Ch. 190 has the force-field and semi-empirical levels. | Ch. 190 for those levels, keeping Ch. 192 for the ab initio ones |
| B | Ch. 192, line 126 | This is why enzyme-mechanism work (Ch. 196) uses QM/MM with a hybrid or double-hybrid functional on the active site. | Ch. 196 (Simulation in the Design Loop) | Ch. 196 mentions QM/MM only to say a foundation potential supersedes it, and says nothing about functional choice. Ch. 224 has the level-of-theory section. | Ch. 224 |
| B | Ch. 196, line 77 | UMA-M (Ch. 194) reports ligand-strain errors approaching the DFT reference. | Ch. 194 (Universal and Foundation Potentials) | "Strain" does not occur in Ch. 194, and no strain figures are reported there. The figure is nowhere in the book. | - |
| B | Ch. 198, line 97 | Natural aptamer classes sense metabolites and are most useful where the metabolite is the signal, as in a pathway-feedback circuit (Ch. 202). | Ch. 202 (Metabolite Chemistry and Pathway Feasibility) | No feedback, biosensor, riboswitch or dynamic-regulation content in Ch. 202. Ch. 331, Ch. 332 and Ch. 448 do not hold it either. | - |
| B | Ch. 206, line 47 | ...Ch. 212 shows that for transferable generators it is typically single-digit percent. | Ch. 212 (Boltzmann Generators and Equilibrium Sampling) | Ch. 212 reports the opposite for the transferable case: TBG + full gives 15.29 +/- 9.27% relative ESS on eight unseen dipeptides. Its single-digit values are the non-transferable generator and the training molecule. | Ch. 212, with the sentence reworded |
| B | Ch. 226, line 15 | This is what the Kemp eliminase reference paths in Ch. 225 used. | Ch. 225 (Machine-Learned Reactive Potentials for Enzymes) | Ch. 225 attributes a different method: umbrella sampling across five replicas. The adaptive string method and Tunon do not appear in it. | - (verify which free-energy path method the Kemp reference calculation used) |
| B | Ch. 251, line 125 | Express the pathway only after biomass has accumulated, using a quorum-sensing, nutrient-responsive or inducible switch (Ch. 356). | Ch. 356 (Evolutionary Instability) | Ch. 356's one table row redirects to Ch. 313. Nothing on quorum sensing, nutrient-responsive switches or two-phase scheduling. Ch. 313 has burden-sensor feedback but not two-phase induction. | Ch. 313, and the two-phase clause needs rewording |
| B | Ch. 308, line 48 | Insulating devices - high-gain amplification with strong negative feedback, or phosphorylation-based buffers - attenuate R at the cost of additional expression (Ch. 331). | Ch. 331 (Feedback Control in Cells) | Ch. 331 is integral feedback and antithetic control; insulat, retroactiv, amplif, phosphoryl and buffer all grep to zero. No chapter develops insulating amplifiers. | - |
| B | Ch. 377, line 30 | A target with a fragment hit rate below ~0.5% across a diverse library is probably not ligandable (Ch. 365). | Ch. 365 (Druggability and Tractability) | The threshold is not in Ch. 365, whose one fragment line points back to Ch. 377. | - (Ch. 377 holds the figure; see the loop below) |
| B | Ch. 390, line 85 | An ADC has at least three species to track... and a PBPK model with payload deconjugation is the standard framework (Ch. 408). | Ch. 408 (Pharmacokinetics and PBPK) | Ch. 408 has no ADC content: ADC, antibody-drug, payload and deconjug all grep to zero. Deconjugation appears only in Ch. 390 itself. | reword to cite Ch. 408 for general PBPK only |
| B | Ch. 425, line 68 | `CODON = {}  # standard table; populate from Appendix B` | Appendix B | Appendix B tabulates NCBI translation-table IDs by their differences from the standard code, not the code itself, so nothing there fills a 64-key dict. | reword to Biopython's `CodonTable` (NCBI table 1) |
| B | Ch. 451, line 102 | `"""CAI against a host's codon usage table (Appendix B)."""` | Appendix B | Appendix B has no codon-usage frequency table for any host. | - (name an external source such as the Kazusa database) |
| B | Ch. 485, line 68 | The only model informative about AAV and LNP biodistribution in a primate (Ch. 432). | Ch. 432 (Tissue Targeting and Barrier Crossing) | LNP and lipid nanoparticle grep to zero in Ch. 432, which is entirely AAV capsid tropism. Ch. 430 holds the LNP half. | Ch. 432 for AAV, Ch. 430 for LNP |
| B | Ch. 504, line 13 | ...the available data did not exclude mosaicism or off-target modification (Ch. 488). | Ch. 488 (Safety Assessment) | Mosaic greps to zero in Ch. 488. No chapter covers editing-induced embryonic mosaicism; every other mosaicism hit in the book is somatic or assembly mosaicism. | narrow the citation to the off-target half |
| B | Appendix D, line 28 | RefSeq ... Ch. 13, Ch. 37 | Ch. 37 (Annotation and Non-Human Genomes) | RefSeq and NCBI both grep to zero in Ch. 37, which names no annotation provider. | Ch. 35, Ch. 84 or Ch. 87; or drop Ch. 37 |
| B | Appendix D, line 55 | HGDP, Simons Genome Diversity Project ... Ch. 26, Ch. 46, Ch. 99 | Ch. 99 (Ancient DNA and Admixture) | HGDP and Simons both grep to zero in Ch. 99, whose panels are AADR, 1240K, Twist and Daicel Arbor. | Ch. 29 names the Simons panel; or drop Ch. 99 |
| B | Appendix D, line 122 | Human Protein Atlas ... Antibody-based localization depends on antibody specificity ... Ch. 8, Ch. 13 | Ch. 8 (Measurement Technologies) | Protein Atlas greps to zero in Ch. 8, which has no antibody-based-imaging section and does not carry the promised caveat. | Ch. 367, which contrasts HPA immunohistochemistry with GTEx bulk RNA |
| B | Appendix D, line 200 | FLIP / Protein fitness prediction ... Ch. 135 | Ch. 135 (Fitness Landscapes) | FLIP greps to zero in Ch. 135 and in every other chapter file. The benchmark is indexed but appears nowhere in the book. | - |
| B | Appendix D, line 215 | VCBench / Virtual cell model evaluation ... Ch. 436, Ch. 472 | Ch. 436 (The Virtual Cell Programme) | VCBench greps to zero in Ch. 436, which names the Virtual Cell Challenge instead. VCBench is named in Ch. 437, 438, 439, 440, 472 and 508. | Ch. 438 or Ch. 439 |
| B | Appendix E, line 65 | `dynamics` ... ODE right-hand-side construction and Diffrax integration, multiple shooting, ... identifiability rank and profile likelihood ... Ch. 300, Ch. 301 | Ch. 300 (Interfaces and Decoding) | Every capability in the row greps to zero in Ch. 300; its one "identifiab" hit is about de-identifying clinical data. Ch. 300 is already listed correctly in the `neuro` row. | - (remove Ch. 300 from `dynamics`) |
| B | Appendix E, line 77 | `variants` ... Pileup encoding ..., copy-number segmentation and Viterbi, mutational-signature NMF, clonal Gibbs sampling ... Ch. 120, Ch. 121 | Ch. 120 (Supervised Genomic Track Prediction) | All eleven capabilities in the row grep to zero in Ch. 120, whose imports are `alphagenome` and JAX. | - (Ch. 120 belongs to the oracle or interpret module) |
| B | Appendix E, line 77 | same row | Ch. 121 (Variant Effect Prediction) | All eleven grep to zero in Ch. 121 too; its imports are `sklearn.linear_model` and `GroupKFold`. | - |
| C | Ch. 1, line 62 | ...so codon optimization for heterologous expression (Ch. 133; see Ch. 7 for the classical practice) is a real engineering lever. | Ch. 7 (Classical Genetic Engineering) | Ch. 7's only codon line is "codon-supplemented strains for expression (BL21(DE3), Rosetta)". It covers classical heterologous expression generally, not codon optimization. The Ch. 133 half is sound. | narrow the promise, or drop the second pointer |
| C | Ch. 2, line 64 | ...they are precisely the regions where short-read calling fails and where a pangenome graph reference changes the answer (Ch. 34, Ch. 47). | Ch. 34 (Pangenome Graph Construction) | Ch. 34 treats reference bias as a construction property but reports no measurement for the named loci. Ch. 35 has it: "Complex immune loci (HLA, KIR, SMN, CYP2D6) in one population / 46.8% to 91.2% reconstruction". Ch. 47 is sound. | Ch. 35 |
| C | Ch. 13, line 111 | GTDB provides the standardized bacterial and archaeal taxonomy that makes cross-study comparison possible (Ch. 84). | Ch. 84 (Taxonomic Profiling) | GTDB appears twice in Ch. 84, both times as a benchmark source rather than as a taxonomy resource. Its own treatment of standardized units is MetaPhlAn's species-level genome bins. | Ch. 84 remains the best topical pointer; the GTDB clause has no target |
| C | Ch. 46, line 468 | ...so base quality recalibration (Ch. 26) is load-bearing rather than cosmetic. | Ch. 26 (Quality Control and Preprocessing) | Ch. 26 mentions recalibration once, and as a calibration check rather than the procedure. BQSR greps to zero in Ch. 26 and non-zero in Ch. 38. | Ch. 38 for the step, keeping Ch. 26 for verifying calibration |
| C | Ch. 51, line 65 | ...at the cost of requiring a structure and of inheriting its coverage gaps (Ch. 11). | Ch. 11 (Representing Structure) | Ch. 11 says nothing about structural coverage: coverage, PDB, AlphaFold DB all grep to zero. It supplies the representations, so the pointer is weak rather than wrong. | Ch. 13 or Ch. 81 for coverage |
| C | Ch. 74, line 260 | Tools that handle these data at scale read the native directory and index it themselves, typically with a two-level structure keyed on m/z and sorted on retention time (Ch. 17, Ch. 28). | Ch. 17, Ch. 28 | Both targets are sequence-oriented and neither discusses m/z-keyed or retention-time-sorted indexes. | reword as an analogy to zero-copy readers and tiered storage |
| C | Ch. 82, line 318 | Production hosts implement these choices at the cell-line level (Ch. 312). | Ch. 312 (Chassis and Host Engineering) | Ch. 312 mentions CHO once, as a table row; Pichia, yeast and glycosyl all grep to zero. | Ch. 349, per Ch. 312's own pointer |
| C | Ch. 100, line 365 | GTEx and the eQTL Catalogue as resources are Ch. 13. | Ch. 13 (Public Data Resources) | GTEx is there in full; the eQTL Catalogue greps to zero, in Ch. 13 and book-wide. | Ch. 13 for GTEx; drop the eQTL Catalogue |
| C | Ch. 103, line 7 | Pangenome graphs are Ch. 34, locus homology Ch. 95, assembly Ch. 29-33, variant calling Ch. 37-41. | Ch. 37-41 | Off-by-one: Ch. 37 is annotation and calling begins at Ch. 38. The other three pointers check out. | Ch. 38-41 |
| C | Ch. 107, line 407 | ...k-mer and unitig features identify lineage near-perfectly (Ch. 103). | Ch. 103 (Lineage Definition and Nomenclature) | Unitig and k-mer both grep to zero in Ch. 103, which defines lineages by nomenclature, cgMLST and SNP distance. | Ch. 103 supports the lineage half only |
| C | Ch. 107, line 457 | Organism-specific pipelines bind a curated catalogue to a variant caller (Ch. 37-41): | Ch. 37-41 | Same off-by-one. | Ch. 38-41 |
| C | Ch. 107, line 489 | Resolving them needs long reads and assembly graphs (Ch. 34-36). | Ch. 34-36 | These are pangenome chapters, not assembly-graph chapters, and plasmid resolution is absent; Ch. 34's one hit disclaims the equation of the two. The same chapter cites Ch. 29-33 correctly 42 lines earlier. | Ch. 29-33, or Ch. 24 |
| C | Ch. 115, line 149 | So do language models of protein and DNA sequence (Ch. 116, Ch. 121). | Ch. 116, Ch. 121 | The DNA half is right. Protein language model and ESM grep to zero in Ch. 116; Ch. 121's three mentions are variant scorers. | add Ch. 127 for the protein half |
| C | Ch. 133, line 19 | About 9% of sites are conserved while contributing nothing to stability... a useful discriminator for annotating function without any functional assay (Ch. 134). | Ch. 134 (Function Prediction and Annotation) | Stabil, conserved but and functional site all grep to zero across Ch. 134, whose methods use no stability data. | - (the discriminator is Ch. 133's own) |
| C | Ch. 144, line 33 | ...which is the same conclusion zinc fingers and TALEs reached (Ch. 220). | Ch. 220 (Protein-Nucleic Acid Recognition) | Ch. 220 mentions zinc fingers in one clause and in the opposite direction ("come closest to modularity and still show context dependence"); TALE greps to zero. | - (Ch. 144's own material) |
| C | Ch. 155, line 5 | Graph representations in the abstract - node and edge tensors, adjacency, pooling - are Ch. 11. | Ch. 11 (Representing Structure) | Graphs and adjacency are there in different words, but pooling greps to zero. It is in Ch. 158, which Ch. 155 cites separately elsewhere. | Ch. 158 for pooling |
| C | Ch. 163, line 162 | Reported cost reductions from ML-boosted docking campaigns - three orders of magnitude relative to exhaustive enumeration (Ch. 169) - are the strongest active-learning results in the field. | Ch. 169 (Ultra-Large Virtual Screening) | Ch. 169 gives 10-100x as the consistent result and 10^3x only "with aggressive settings and large libraries". The citing sentence states the outlier as typical. | Ch. 169, with the qualification restored |
| C | Ch. 183, line 13 | Performance improves with corpus size, which is the opposite of the retrosynthesis situation (Ch. 184). | Ch. 184 (Single-Step Retrosynthesis) | Ch. 184 makes no training-corpus-size claim; its nearest content is degradation on a larger evaluation corpus, a different proposition. | reword to the off-USPTO-50K collapse |
| C | Ch. 205, line 59 | Assay interferers - aggregators, redox cyclers, covalent promiscuous electrophiles, PAINS substructures (Ch. 156). | Ch. 156 (Chemical Space and Library Design) | Ch. 156 holds PAINS only as a library-design filter and defers the substance to Ch. 378. Aggregat and redox cycl grep to zero there and to 20 and 2 hits in Ch. 378. | Ch. 378 |
| C | Ch. 216, line 121 | Screening dominates for ions and highly charged systems - nucleic acids (Ch. 232), ion channels (Ch. 221), polyelectrolyte condensates (Ch. 238). | Ch. 238 (Condensates and Phase Separation) | Ch. 238's only charge content is one clause on charge patterning; there is no polyelectrolyte treatment or electrostatic screening. The other two pointers are sound. | Ch. 238 stands topically; the clause overstates it |
| C | Ch. 219, line 19 | ...and requiring a structure excludes fuzzy complexes entirely (Ch. 237). | Ch. 237 (Disordered Proteins) | Fuzzy greps to zero in Ch. 237, which treats single-chain disordered ensembles and not disordered complexes. | reword to "complexes held together by disordered regions" |
| C | Ch. 245, line 77 | The SAXS-FRET dispute of Ch. 237 turned on the forward model converting an ensemble to a curve. | Ch. 237 (Disordered Proteins) | Ch. 237 gives the dispute one sentence and defers to Ch. 246, which has the full account. | Ch. 246 |
| C | Ch. 245, line 114 | ...which is one source of the SAXS/FRET discrepancy in Ch. 237. | Ch. 237 (Disordered Proteins) | Same, in a code docstring. | Ch. 246 |
| C | Ch. 247, line 79 | For circuit design (Ch. 266), what matters is the achievable effective Hill coefficient and the dynamic range. | Ch. 266 (Control Theory for Biological Networks) | Hill coefficient, dynamic range, ultrasensit and cooperat all grep to zero in Ch. 266. Ch. 252 defines the effective logarithmic gain; Ch. 328 tabulates dynamic range. | Ch. 252 and Ch. 328 |
| C | Ch. 251, line 20 | ...why maximum titre occurs at intermediate expression and why promoter-strength libraries have interior optima (Ch. 311). | Ch. 311 (Promoter, RBS, and Terminator Engineering) | Ch. 311 has the libraries but says nothing about titre, burden or an optimum; interior optim appears book-wide only here and in Ch. 460 on an unrelated quantity. | Ch. 311 for the libraries; the interior-optimum claim needs a source |
| C | Ch. 259, line 122 | ...which is why deconvolution or single-cell resolution should precede pathway interpretation of bulk data (Ch. 12). | Ch. 12 (Representing Expression and Multi-omics) | The single-cell half is supported; deconvol greps to zero. Deconvolution of bulk is Ch. 56, and Ch. 69 for spatial. | Ch. 56, keeping Ch. 12 for the single-cell half |
| C | Ch. 267, line 39 | ...an agent-based tissue model (Ch. 287) - reduction means learning an input-output map. | Ch. 287 (Performance for Tissue Simulation) | Ch. 287 is performance engineering; its only surrogate is of the load balancer. Ch. 285 defines the agent-based model. The Ch. 283 half is sound. | Ch. 285 |
| C | Ch. 290, line 125 | Engineering such consortia for production is the subject of Part LVI. | Part LVI (Ch. 445-452) | Part number and title are right, but no chapter in 445-452 engineers consortia; Ch. 447's only hit is community-scale modelling, which is what Ch. 290 says it supplies. Ch. 353 has division of labour across strains. | Ch. 353 |
| C | Ch. 314, line 102 | ...vary initial condition; check hysteresis (Ch. 329) | Ch. 329 (Memory and State) | Ch. 329 develops bistability, so the initial-condition test is supported, but hystere greps to zero. Ch. 252 states the hysteresis signature. | Ch. 252 for hysteresis, keeping Ch. 329 |
| C | Ch. 349, line 22 | Safe-harbour integration (AAVS1, CLYBL, H11, ROSA26) / locus selected for permissiveness (Ch. 312) | Ch. 312 (Chassis and Host Engineering) | Ch. 312 supports the general criterion but names none of the four loci and defers them to Ch. 428, which names all of them and the silencing caveat. | Ch. 428 |
| C | Ch. 349, line 123 | ...and the destabilizing-domain and degron systems of Ch. 333 | Ch. 333 (Protein-Level Circuits) | Degrons are well covered; destabiliz, Shield and DD grep to zero. | Ch. 333 for degrons only |
| C | Ch. 350, line 117 | Transcriptional outputs are hours; post-translational outputs are minutes (Ch. 333). | Ch. 333 (Protein-Level Circuits) | Ch. 333 gives transcriptional layer delay as "minutes to tens of minutes", an order of magnitude below "hours". The "hours" figure is Ch. 350's own. | attribute only the minutes half to Ch. 333 |
| C | Ch. 358, line 14 | Combinatorial assembly libraries / 10^3-10^6 constructs (Ch. 317) | Ch. 317 (Assembly Methods) | Ch. 317 gives only "hundreds of variants per plate"; the 10^3-10^6 range is not in it. | - |
| C | Ch. 361, line 48 | Published bacterial circuits reach 3-5 layers and roughly a dozen gates (Ch. 328). | Ch. 328 (Logic and Combinatorial Circuits) | The depth figure is exact in Ch. 328; the gate count is not, Ch. 328 giving only "Width. Bounded by orthogonal part supply". Ch. 310 has twelve gates from twelve orthogonal repressors. | Ch. 328 for depth, Ch. 310 for the count |
| C | Ch. 361, line 52 | ...runs a full cycle for five generations with four external additions and ~30% of daughters inheriting the complete genome (Ch. 339). | Ch. 339 (Growth, Division, and Replication) | Three of four claims are exact in Ch. 339; "four external additions" is not, and looks like a conflation with Ch. 341's four enumerated absences. | drop or restate the count |
| C | Ch. 478, line 13 | Target selection from association alone (Ch. 485) has a known failure rate for exactly this reason. | Ch. 485 (Therapeutic Programme Design) | Ch. 485 states no failure rate; its strongest statement is qualitative, and its own expression bullet points back to Ch. 478. | reword, or cite Ch. 368, which quantifies the adjacent case |
| C | Ch. 491, line 75 | Hybrid models - mechanistic ODEs for the mass balances with a neural network for the unknown kinetics - are the standard surrogate for process control and soft sensing (Ch. 452). | Ch. 452 (Bioprocess Optimization) | Hybrid greps to zero in Ch. 452, which has soft sensors and RL process control but no mechanistic-plus-neural architecture. | the target is right for process control; the hybrid claim is Ch. 491's own |
| C | Appendix A, line 101 | Facility-location and entropy objectives are submodular, which licenses greedy construction of diverse screening libraries and batch experimental designs (Ch. 455, Ch. 156). | Ch. 156 (Chemical Space and Library Design) | Ch. 156's algorithm is MaxMin over max-min dispersion, a 1/2-approximation, which is not submodular, so the 1-1/e guarantee cited is not the guarantee the target states. Ch. 455 is sound. | keep Ch. 455; note the different bound for Ch. 156 |
| C | Appendix A, line 149 | This is the perturbation kernel for diffusion on rotations (Ch. 137, Ch. 139). | Ch. 139 (Flow Matching and Alternative Formulations) | IGSO greps to zero in Ch. 139, which builds geodesic interpolation rather than a diffusion kernel. Ch. 137 is sound, and Appendix A cites Ch. 139 correctly elsewhere for rectified flow. | drop Ch. 139 here |
| C | Appendix C, line 194 | Of the PK tools, Simcyp and Monolix are licensed products and PK-Sim is not, which constrains which of them can appear in a reproducible published workflow (Ch. 408, Ch. 409). | Ch. 408, Ch. 409 | Neither chapter names Simcyp, PK-Sim, Monolix or GastroPlus, and neither discusses licensing or reproducibility. | - |
| C | Appendix D, line 37 | SRA / ENA read archive ... BioProject is the grouping variable, not the run ... Ch. 13, Ch. 16 | Ch. 16 (Compute Infrastructure for Genomic ML) | The one SRA match is "SRAM" in the FlashAttention paragraph; ENA greps to zero. The row's caveat is Ch. 14 territory. | Ch. 14 for the caveat, otherwise Ch. 13 alone |
| C | Appendix D, line 84 | Pfam, InterPro ... Family and clan are the grouping variables for remote-homology tasks ... Ch. 21, Ch. 125, Ch. 134 | Ch. 125 | Ch. 125's only Pfam mention is a generation-quality metric, not accessions or a family/clan split. Ch. 21 and Ch. 134 are sound. | drop Ch. 125 |
| C | Appendix D, line 101 | DepMap ... Ch. 13, Ch. 366, Ch. 368 | Ch. 368 (What Validation Can and Cannot Establish) | Ch. 368's only DepMap mention is one table cell in the weak-evidence column. Ch. 366 carries the substance. | keep Ch. 13 and Ch. 366 |
| C | Appendix D, line 110 | SpatialData ... Supplies the common representation that makes cross-platform splits expressible ... Ch. 13, Ch. 27 | Ch. 27 (File Formats and Interchange) | SpatialData greps to zero in Ch. 27, and so does "spatial" for the whole chapter. Ch. 13 is the only chapter naming it. | Ch. 13 alone |
| C | Appendix D, line 116 | ProteomeXchange ... Ch. 13, Ch. 75 | Ch. 75 (Database Search and Rescoring) | ProteomeXchange and PXD grep to zero in Ch. 75, which has no repository content. It does develop the row's caveat. | keep for the caveat, or restrict the resource to Ch. 13 |
| C | Appendix D, line 155 | eQuilibrator ... Group-contribution thermodynamic estimates, not measurements ... Ch. 202, Ch. 249 | Ch. 202 (Metabolite Chemistry and Pathway Feasibility) | eQuilibrator greps to zero in Ch. 202. Ch. 249 is sound and is the only chapter naming it. Note Ch. 249 states component contribution, not group contribution, so the row's caveat is also wrong. | Ch. 249 |
| C | Appendix D, line 208 | PertEval-scFM ... Ch. 439, Ch. 472 | Ch. 439 (The Benchmarking Reckoning) | PertEval greps to zero in Ch. 439, which is otherwise exactly the right subject. Ch. 472 is the only chapter naming it. | Ch. 472 |
| C | Appendix G, line 53 | **Copy number.** ...set mainly by the origin of replication. It multiplies expression and burden together (Ch. 309). | Ch. 309 (Part Characterization and Registries) | Ch. 309's one copy-number occurrence lists it among report fields; neither the origin mechanism nor the expression-times-burden point is there. | Ch. 312 for the figure, Ch. 313 for burden |
| C | Appendix G, line 139 | **MOI.** ...a result reported without it is not reproducible (Ch. 396). | Ch. 396 (Cell and Gene Therapies as Drugs) | MOI and multiplicity grep to zero in Ch. 396, which frames the same problem in different units. | - |
| C | Appendix G, line 155 | **Passage number.** ...Phenotype, karyotype and drug response drift with passage (Ch. 14). | Ch. 14 (Data Quality, Leakage, and Splits) | Passage greps to zero in Ch. 14, whose cell-line material is about splitting rather than drift. | - |

## Resolution

No citation points outside 1-513, every cited chapter number resolves to a file, and there are no self-citations anywhere in the book. No chapter or appendix points to Ch. 106; the four pointers that did (Ch. 96, Ch. 102, Ch. 104, Ch. 108) were reworded before this audit, and `chapters/README.md` marks the row.

Ch. 504's forward pointer to Ch. 100, written before Ch. 100 existed, now resolves: Ch. 100 has a polygenic-scores section defining the score and surveying C+T, lassosum, LDpred2, PRS-CS and SBayesR, plus a portability section. Note that the next sentence of the same paragraph sends portability to Ch. 505 instead, which also holds it, in quantified form; the two halves of one paragraph point at different chapters for related content.

## Citation loops

Pairs where both chapters cite each other **for the same proposition**, so a reader following either direction is sent to the other. Reciprocal pairs that divide a subject between them are not listed; there are several hundred and they are correct.

- **Ch. 93 and Ch. 96**, codon models. Ch. 93 defers to Ch. 96, and Ch. 96 says Ch. 93 "is where the codon model is introduced as a model class". Each statement is true, so this is a wording problem: Ch. 96 holds the development.
- **Ch. 107 and Ch. 108**, a metagenomic resistance gene predicting no phenotype. Ch. 107 develops the genotype-to-phenotype limits, so Ch. 107's own pointer is the redundant one.
- **Ch. 120 and Ch. 154**, oracle non-independence from shared splits. Both state that AlphaGenome was trained on Borzoi's splits, in nearly the same words.
- **Ch. 122 and Ch. 154**, screening generated sequence by alignment rather than likelihood, both citing arXiv:2610.15396.
- **Ch. 133 and Ch. 135**, pairwise thermodynamic coupling of 0.5-1.0 kcal/mol.
- **Ch. 127 and Ch. 135**, the ORBIT-FMIB order-resolved interaction-information result.
- **Ch. 157 and Ch. 163**, Gaussian-process calibration with the MinMax kernel.
- **Ch. 182 and Ch. 186**, Syntheseus stripping atom maps.
- **Ch. 198 and Ch. 199**, AID2 as the bump-and-hole degron. Both state the OsTIR1(F74G) and 5-Ph-IAA pairing in full.
- **Ch. 209 and Ch. 213**, the Gibbs cryptic-pocket figures, including 1,292 apo-holo pairs and the LIGSITE ROC-AUC.
- **Ch. 220 and Ch. 234**, the dsRBD A-form groove, stated as the same sentence twice.
- **Ch. 225 and Ch. 231**, the PETase acylation-barrier comparison. See the substantive note below: the two copies draw different conclusions from the same numbers.
- **Ch. 227 and Ch. 228**, the 1.4 kcal/mol noise floor.
- **Ch. 232 and Ch. 237**, OPC and TIP4P-D destabilizing structured RNAs, same DOI both ways.
- **Ch. 234 and Ch. 236**, "bind permissively, commit selectively".
- **Ch. 237 and Ch. 238**, coarse-grained time rescaling, same DOI both ways.
- **Ch. 265 and Ch. 266**, bifurcation distance as design margin.
- **Ch. 285 and Ch. 286**, robustness of a conclusion to the modelling paradigm. Both are substantiated, but neither answers the question, so the reader circles.
- **Ch. 296 and Ch. 299**, the taxonomy-versus-cluster resolution limit.
- **Ch. 308 and Ch. 313**, retroactivity. Ch. 308 designates Ch. 313 as canonical while Ch. 313 points back twice, and the derivation is in Ch. 308, so the assignment is the wrong way round. Combined with the Ch. 331 finding above, Ch. 313's remedy citation chains to Ch. 308 and then dead-ends.
- **Ch. 365 and Ch. 377**, fragment screening as a druggability assay. Each defers to the other and the quantitative content exists only in Ch. 377.
- **Ch. 375 and Ch. 414**, signature-based repurposing. Soft: each holds what the other cites, but the division reads as circular.
- **Ch. 423 and Ch. 475**, the uncertainty-audit figures. Duplication rather than a gap: both write out 0.024 coverage at nominal 0.90 and the three calibration figures.
- **Ch. 486 and Ch. 488**, translocation frequency scaling with simultaneous cuts. Ch. 488 is the safety chapter and should be canonical.
- **Ch. 504 and Ch. 505**, the Third International Summit's finding on cost and access.
- **Ch. 511 and Ch. 513**, the validation-capacity bottleneck.

## Canonical-chapter violations

Concepts developed at length in more than one chapter. The 28 found in the previous audit were resolved before this one; these are the remainder and the newly written material.

| Concept | Chapters | Existing citations between them |
|---|---|---|
| Reference bias and what a graph removes | Ch. 23, Ch. 47 | none for this concept; Ch. 46 cites Ch. 47 for it |
| Minimizers: hashing, the 2/(w+1) density, universal hitting sets | Ch. 17, Ch. 23 | none |
| Foldseek and the 3Di structural alphabet | Ch. 81, Ch. 89 | Ch. 89 cites Ch. 81 for the corpora only |
| Force-matched coarse-grained protein models | Ch. 214, Ch. 237 | none; both resolve the rescaling finding to Ch. 238 |
| The circularity of the design and evaluate loop | Ch. 136, Ch. 154 | none, though Ch. 131 and Ch. 137 cite the pair together |
| DNA-Diffusion's evaluation figures, stated in full twice | Ch. 150, Ch. 154 | mutual |
| Chemma's yield-prediction figures, stated in full twice | Ch. 183, Ch. 187 | none; both cite Ch. 159 |
| PBPK as a modelling layer | Ch. 291, Ch. 301 (also Ch. 302, Ch. 303) | none in any direction |
| Max-min driving force with its own solver implementation | Ch. 249, Ch. 450 | Ch. 450 now cites Ch. 249 (fixed before this audit) |
| Immunogenicity of therapeutic proteins: coverage, class II, deimmunization, anti-capsid immunity | Ch. 403, Ch. 435 | none |
| Multi-objective biological design | Ch. 421, Ch. 459 | none; Ch. 459's guide-RNA example omits Ch. 421 |
| Modality selection for delivery | Ch. 430, Ch. 434 | none |
| Trivial baselines beating published models | Ch. 471, Ch. 473 | none; Ch. 471 cites Ch. 439 and Ch. 423 instead |
| The Swidah and Monti neo-chromosome III result | Ch. 312, Ch. 319 | Ch. 319 cites Ch. 312; not reciprocal |
| Metabolic state controlling expression | Ch. 338, Ch. 341 | none at those points |
| Noise reduction in communicating synthetic-cell populations | Ch. 336, Ch. 341 | none for it |
| Ligand efficiency and LLE | Ch. 156, Ch. 379 | Ch. 156 now cites Ch. 379 (fixed before this audit) |

Ch. 506 and Ch. 509 both describe the genetic firewall and both cite Ch. 359, which is canonical, so that one needs no repair.

## Appendix references

Four chapters cite an appendix: Ch. 94 (Appendix A), Ch. 425 and Ch. 451 (Appendix B), Ch. 490 (Appendix C). No chapter cites Appendix D, E, F, G or H, which is not itself a defect, since those are reference material rather than argument, but it means the appendices are reachable only from the index.

One appendix cites another, correctly: Appendix E points to Appendix D for typing schemes.

Appendix H's "Part VI / VII / VIII" strings are the Chemical Weapons Convention's Verification Annex parts, not this book's Parts, and its section references are to statutes and ICH guidelines. A future audit should not flag either.

### The characteristic index failure

Sixteen index entries point at a chapter that never names the thing indexed. All are in the table above; collected for the fixer: Appendix D's RefSeq to Ch. 37, SRA/ENA to Ch. 16, HGDP and Simons to Ch. 99, SpatialData to Ch. 27, ProteomeXchange to Ch. 75, Human Protein Atlas to Ch. 8, eQuilibrator to Ch. 202, FLIP to Ch. 135, PertEval-scFM to Ch. 439, VCBench to Ch. 436; Appendix C's Simcyp, PK-Sim and Monolix to Ch. 408 and Ch. 409; Appendix E's `variants` row to Ch. 120 and Ch. 121 and its `dynamics` row to Ch. 300; Appendix G's MAGE to Ch. 321.

FLIP is the only one absent from the whole book rather than merely from the cited chapter. Appendix D also indexes SGD, FlyBase, WormBase and MGI against Ch. 37 and Ch. 95, and none of the four registries is named in any chapter; the two chapters are the right homes for the resource class, so this is a gap in the chapters rather than a wrong pointer.

## Substantive errors found while checking citations

Not citation problems. Reported, not fixed. The previous pass found that a bad cross-reference is often a symptom of a wrong chapter around it, and these came out of chasing pointers.

**Arithmetic and unit errors**

- **Ch. 365, line 83.** "roughly 2.7 kcal/mol at p_open = 1%, which is about 2.5 log units of potency" - at RT ln 10 = 1.364 kcal/mol the figure is exactly 2 log units. The kcal value is right. Ch. 394 cites this figure onward.
- **Ch. 364, lines 29 and 31.** Line 29 puts Open Targets at 9.8% by implication (14.1% less 4.3 points); line 31 states 10.6% and a "roughly 40% relative" improvement. 14.1/10.6 is 33%, 14.1/9.8 is 44%. The two sentences cannot both hold.
- **Ch. 287, line 3.** "A 120,000 um cube at 10 um resolution is 1.7x10^9 voxels" - a 120,000 um cube gives 1.7x10^12. The stated voxel count matches a 12,000 um cube, which is also what the chapter's own frontier statement says.
- **Ch. 284, line 32.** The 30-fold lattice scaling compares a padded 64^3 lattice against a bare cell diameter; like for like gives roughly 190-240x. The downstream 1,600x figure has the same mixed baseline.
- **Ch. 147, line 87.** 1 kb of a ~4.7 kb AAV payload is about a fifth, not a tenth.
- **Ch. 448, line 7.** 7^5 x 4^5 x 3^5 is 4.2x10^9, not "~10^9".
- **Ch. 175, line 145.** 1240 against 50 kcal/mol is about 1.4 orders of magnitude, not two. Ch. 178 states the same comparison without the claim.
- **Ch. 166, line 52.** The chapter's own numbers give one to four orders of magnitude, not "three to five".
- **Ch. 072, line 138.** The two percentage pairs cannot both hold against the absolute scores on the same line: from 0.135, a 7.3% loss beats 0.110 by 13.7%, not the stated 16.4%.
- **Ch. 089, line 443.** "four to five orders of magnitude" against its own 4,000x and 21,000x, which span 3.6 to 4.3. The phrase matches the source's abstract, but the chapter puts both in one sentence.
- **Ch. 074, line 152.** Adding c and z ions to b and y doubles the theoretical ion list; the chapter says quadruples.
- **Ch. 241, lines 42-48.** The Keedy classification's four percentages sum to 92%, leaving 8% unaccounted for.
- **Ch. 461, line 125.** 189/91 is 2.1 and 30/24 is 1.25, so "several times more rows than distinct verified designs" holds for neither. None of the five figures appears in Ch. 448, which is canonical for that campaign.

**Internal contradictions and misstatements**

- **Ch. 225, line 95 against Ch. 231, line 21.** The same two barrier numbers yield "10-30 kJ/mol" of method disagreement in one chapter and "7-10" in the other. The 30 end differences a FAST-PETase QM/MM barrier against a wild-type machine-learned one, so most of that gap is five mutations, not method. Ch. 231's range is the defensible one.
- **Ch. 467, lines 13 and 110.** "No system solves half of a long-horizon benchmark; the best mean scores sit between roughly 0.5 and 0.67" - the second clause refutes the first, and line 13 gives 0.54 to 0.67 with feedback.
- **Ch. 153, lines 34, 52 and 66.** 302 candidates cannot be curated from "~300 screened designs"; and line 52's "17 of 285" contradicts lines 34 and 66, where the 17 failures are out of 302.
- **Ch. 076.** "Spectral angle" runs higher-is-better in most of the chapter and lower-is-better in the peptide-level-leakage paragraph, where more training data appears to make the model worse. The two sets of figures are not comparable as labelled.
- **Ch. 412, line 14** cited its own Section 4 for the acceptance of covariate adjustment, which is in its regulatory-expectations section. Reworded before this audit, with the other dangling section pointers.
- **Ch. 398, line 110** cited its own Section 4 (repertoire analysis) for the claim that not every predicted binder is presented, which its data-biases section carries. Reworded before this audit.
- **Ch. 310, line 180.** CellMincer is a denoiser for voltage-imaging movies, not a genetic-design-automation or RBS/promoter design tool, and does not belong in that list.
- **Ch. 502, line 17** names "the Paraphrase Project" and cites Ch. 501, which describes the tiered release through IBBIS without naming the project. One of the two should adopt the other's naming.
- **Ch. 315 and Ch. 317** disagree on assembly tier sizes (30-100 kb against 10-50 kb, and 750 bp-3 kb against 1-3 kb).
- **Ch. 339, lines 33-42.** Dead code: `p_miss_one` is raised to the power 0 and never read, and `comb` is imported unused. The probability arithmetic is correct.
- **Appendix A, line 101** attaches the 1-1/e submodular guarantee to a library-selection algorithm that is max-min dispersion with a 1/2 bound.
- **"Origin of replication"** appears nowhere in the book, though Appendix G's copy-number entry rests on it.
- **Appendix E, line 357 and Appendix F, line 692** describe Part XII as "Ch. 102 to Ch. 108", a range that includes the unwritten Ch. 106. Neither is a pointer, so nothing breaks.

**Figures with no identifier**

- **Ch. 290's three unconfirmed figures are now verified** against the body of Cumbo, arXiv:2610.14566. All three are the paper's own: "All 282,828 LPs generated during this envelope simulation were computationally certified as optimal and unique"; exact solvers "return divergent, equally valid exchange fluxes that differ by up to 2.7 mmol gDW-1 h-1 for the exact same LP"; and the 682,000 LP/s figure is indeed an A100, the Methods naming an NVIDIA A100-PCIE-40GB. The passage carries the identifier; before this pass it had none. No edit needed.
- **Ch. 290** also carries "Wang et al. resolve the contradiction" with the 93.8% and 36.5% coexistence figures and no venue or identifier.
- **Ch. 435** retains "HLA-A*02:01 at roughly 25-30% in European-ancestry populations" with no source.
- **Ch. 395 and Ch. 200** give PROTAC molecular weight as 700-1,100 Da and 800-1,100 Da respectively, both unsourced, in chapters that now cite each other.
- **Ch. 019** attributes SeGraM and MARS figures to preprints that were not fetched.

## Findings by range

Grouped by citing chapter, which is where the edit is made. Full sentences are in the findings table.

- **Ch. 1-19:** 6 findings. Ch. 1 (Ch. 7), Ch. 2 (Ch. 34 -> Ch. 35), Ch. 6 (Ch. 51), Ch. 13 (Ch. 84), Ch. 18 (Ch. 7 -> Ch. 309), Ch. 19 (Ch. 47 -> Ch. 38).
- **Ch. 20-73:** 4 findings. Ch. 22 (Ch. 21), Ch. 25 (Ch. 31 -> Ch. 33), Ch. 46 (Ch. 26 -> Ch. 38), Ch. 51 (Ch. 11).
- **Ch. 74-115:** 16 findings, the largest group. Two A-grade range errors send readers to Ch. 37-41 for read mapping and duplicate marking; three more chapters repeat the Ch. 37 off-by-one.
- **Ch. 116-154:** 3 findings, down from the previous audit's 28. The old track-local numbering is gone: of 26 citations to chapters above 154, only the Ch. 420 pointer in Ch. 144 is still wrong.
- **Ch. 155-205:** 8 findings.
- **Ch. 206-246:** 6 findings, four of them pointers into Ch. 237 or Ch. 238 for material that is in Ch. 246 or nowhere.
- **Ch. 247-307:** 6 findings.
- **Ch. 308-361:** 10 findings, including two A-grade pointers at Ch. 312 for serine-integrase mechanism, which Ch. 312 explicitly defers to Ch. 428.
- **Ch. 362-460:** 5 findings. A sixth, Ch. 401's pointer to a numbered section of Ch. 399, was repaired with the renumbering pass rather than left for the fixer.
- **Ch. 461-513:** 5 findings.
- **Appendices:** 22 findings over 24 flagged citations, 12 of them in Appendix D and 3 in Appendix E, almost all of the index kind.

## Counts

| Citing range | Citations checked | Sound | Findings |
|---|---|---|---|
| Ch. 1-19 and Ch. 206-246 | 397 | 385 | 12 |
| Ch. 20-73 | 399 | 395 | 4 |
| Ch. 74-115 | 405 | 389 | 16 |
| Ch. 116-154 | 407 | 404 | 3 |
| Ch. 155-205 | 444 | 436 | 8 |
| Ch. 247-307 | 344 | 338 | 6 |
| Ch. 308-361 | 466 | 456 | 10 |
| Ch. 362-460 | 453 | 448 | 5 |
| Ch. 461-513 | 360 | 355 | 5 |
| Appendices A-H | 607 | 583 | 23 rows, 24 citations |
| **Total** | **4,282** | **4,187** | **92 rows, 94 citations** |

92 rows in the findings table cover 94 flagged citations: two rows (Ch. 74 line 260, and Appendix C line 194) carry two targets each from one citing sentence. A 95th, Ch. 401's section pointer, was repaired rather than reported. By severity: 9 A, 33 B, 50 C.

Appendix D accounts for 281 of the citations checked and Appendix E for 166, so the two index appendices alone carry more cross-references than any chapter range.
