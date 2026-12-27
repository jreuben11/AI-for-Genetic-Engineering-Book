# Appendix C - Software Stack

- [Bioinformatics](#bioinformatics)
- [ML for biology](#ml-for-biology)
- [Cheminformatics](#cheminformatics)
- [Computational biochemistry](#computational-biochemistry)
- [Systems biology](#systems-biology)
- [Synthetic biology](#synthetic-biology)
- [Drug discovery](#drug-discovery)
- [Cancer, pathogen, breeding, connectomics, nanotechnology, aging, privacy, literature and quantum](#cancer-pathogen-breeding-connectomics-nanotechnology-aging-privacy-literature-and-quantum)
  - [Secure multiparty GWAS](#secure-multiparty-gwas)
- [Workflows and Rust crates](#workflows-and-rust-crates)

Each entry gives what the tool does, the language or interface through which it is used, and a citation or project URL. Project URLs were resolved rather than recalled; where a project states no citation, the entry says so rather than supplying one. Version numbers are deliberately absent — they go stale faster than this book will — except where a name distinguishes two incompatible tools.

## Bioinformatics

| Tool | What it does | Interface | Reference |
|---|---|---|---|
| samtools | Reference implementation of SAM/BAM/CRAM manipulation: sort, index, pileup, depth, consensus, markdup | C, CLI | Danecek et al., *GigaScience* 2021, 10.1093/gigascience/giab008; `github.com/samtools/samtools` |
| htslib | C library for SAM/BAM/CRAM and VCF/BCF, with bgzf compression and tabix indexing | C library | Bonfield et al., *GigaScience* 2021, 10.1093/gigascience/giab007; `github.com/samtools/htslib` |
| bcftools | Variant calling and VCF/BCF manipulation: filtering, normalization, annotation, merging, consensus | C, CLI | Danecek et al., *GigaScience* 2021; `github.com/samtools/bcftools` |
| minimap2 | Pairwise alignment of long or noisy reads and spliced transcripts against large references | C, CLI | Li, *Bioinformatics* 2018, 10.1093/bioinformatics/bty191; `github.com/lh3/minimap2` |
| BWA-MEM2 | Architecture-aware rewrite of BWA-MEM for short-read alignment; a separate project from BWA | C/C++, CLI | Vasimuddin, Misra, Li & Aluru, *IEEE IPDPS* 2019; `github.com/bwa-mem2/bwa-mem2` |
| hifiasm | Haplotype-resolved assembly from phased assembly graphs, designed for PacBio HiFi | C/C++, CLI | Cheng et al., *Nat. Methods* 2021; Cheng et al., *Nat. Biotechnol.* 2022; `github.com/chhylp123/hifiasm` |
| Verkko | Telomere-to-telomere diploid assembly combining HiFi accuracy with ONT ultra-long resolution | CLI pipeline (C++, Rust, Python) | Rautiainen et al., *Nat. Biotechnol.* 2023, 10.1038/s41587-023-01662-6; `github.com/marbl/verkko` |
| Merqury | Reference-free assembly QV, completeness and phasing from k-mer spectra of the raw reads | CLI | Rhie et al., *Genome Biol.* 21:245 (2020); `github.com/marbl/merqury` |
| vg | Variation graph toolkit: graph construction, read mapping (giraffe), genotyping, surjection | C++, CLI | Garrison et al., *Nat. Biotechnol.* 2018, 10.1038/nbt.4227; Sirén et al., *Science* 2021, 10.1126/science.abg8871; `github.com/vgteam/vg` |
| PGGB | Pangenome graph builder: all-to-all alignment, graph induction, normalization | Bash pipeline, CLI | Garrison, Guarracino et al., *Nat. Methods* 2024, 10.1038/s41592-024-02430-3; `github.com/pangenome/pggb` |
| ODGI | Pangenome graph sorting, layout, statistics, path extraction and visualization | C++, CLI | Guarracino, Heumos et al., *Bioinformatics* 2022, 10.1093/bioinformatics/btac308; `github.com/pangenome/odgi` |
| GATK | Variant discovery toolkit: HaplotypeCaller, Mutect2, BQSR, VQSR, joint genotyping | Java, CLI | McKenna et al., *Genome Res.* 20(9):1297-1303 (2010); `github.com/broadinstitute/gatk` |
| DeepVariant | Germline small-variant calling by converting read pileups to images and classifying them | Python/C++, CLI and containers | Poplin et al., *Nat. Biotechnol.* 36:983-987 (2018); `github.com/google/deepvariant` |
| DeepSomatic | Somatic small-variant caller derived from DeepVariant, tumour-normal and tumour-only | Python, CLI and containers | bioRxiv 10.1101/2024.08.16.608331; `github.com/google/deepsomatic` |
| Dorado | Oxford Nanopore basecaller: simplex and duplex calling, modified bases, demultiplexing | C++ on libtorch, CLI | No citation given by the project; `github.com/nanoporetech/dorado` |
| STAR | Spliced RNA-seq alignment over uncompressed suffix arrays; also gene counts and chimeric alignment | C/C++, CLI | Dobin et al., *Bioinformatics* 29(1):15-21 (2013); `github.com/alexdobin/STAR` |
| salmon | Transcript quantification by selective alignment with GC and positional bias models | Rust (current), CLI | Patro, Duggal, Love, Irizarry & Kingsford, *Nat. Methods* 2017, 10.1038/nmeth.4197; `github.com/COMBINE-lab/salmon` |
| scanpy | Single-cell analysis over AnnData: preprocessing, neighbour graphs, clustering, trajectories | Python | Wolf, Angerer & Theis, *Genome Biol.* 2018, 10.1186/s13059-017-1382-0; `github.com/scverse/scanpy` |
| anndata | Annotated data-matrix container underlying the scverse stack, in memory and on disk | Python | Virshup et al., *JOSS* 2024, 10.21105/joss.04371; `github.com/scverse/anndata` |
| muon | Multimodal container and framework for paired RNA with ATAC or protein | Python | Bredikhin, Kats & Stegle, *Genome Biol.* 2022, 10.1186/s13059-021-02577-8; `github.com/scverse/muon` |
| squidpy | Spatial single-cell analysis: neighbourhood graphs, spatial statistics, image features | Python | Palla et al., *Nat. Methods* 19(2):171-178 (2022); `github.com/scverse/squidpy` |
| Seurat | R toolkit for single-cell genomics: QC, integration, clustering, DE, multimodal and spatial | R | Hao et al., *Nat. Biotechnol.* 2023; Satija, Farrell et al., *Nat. Biotechnol.* 2015, 10.1038/nbt.3192; `satijalab.org/seurat/` |
| Cellpose | Generalist cell and nucleus segmentation by flow-field prediction, with human-in-the-loop retraining | Python, GUI and CLI | Stringer, Wang, Michaelos & Pachitariu, *Nat. Methods* 18(1):100-106 (2021); `github.com/MouseLand/cellpose` |
| DIA-NN | DIA proteomics: library-based or library-free search with neural-network scoring and quantification | Binary with GUI over a CLI | Demichev et al., *Nat. Methods* 17(1):41-44 (2020); `github.com/vdemichev/DiaNN` |
| MSFragger | Fragment-ion-index database search for closed and open (mass-tolerant) peptide identification | Java | Kong, Leprevost, Avtonomov, Mellacheruvu & Nesvizhskii, *Nat. Methods* 14(5):513-520 (2017); `github.com/Nesvilab/MSFragger` |
| Casanovo | De novo peptide sequencing from MS/MS spectra with a transformer encoder-decoder | Python, CLI | Yilmaz et al., *Nat. Commun.* 15:6427 (2024), 10.1038/s41467-024-49731-x; `github.com/Noble-Lab/casanovo` |
| Kraken2 | Exact k-mer taxonomic classification of reads against a compact hashed database | CLI | Wood, Lu & Langmead, *Genome Biol.* 20:257 (2019); `github.com/DerrickWood/kraken2` |
| VAMB | Metagenomic binning by variational autoencoder over contig composition and abundance | Python, CLI | *Nat. Biotechnol.* 10.1038/s41587-020-00777-4; `github.com/RasmussenLab/vamb` |
| TaxVAMB | Semi-supervised binner adding taxonomic annotation; same repository as VAMB | Python, CLI | *Nat. Biotechnol.* 10.1038/s41587-026-03098-0; `github.com/RasmussenLab/vamb` |
| CheckM2 | Completeness and contamination estimates for genome bins from learned models over annotations | Python, CLI | Chklovski, Parks, Woodcroft et al., *Nat. Methods* 20:1203-1212 (2023); `github.com/chklovski/CheckM2` |
| IQ-TREE | Maximum-likelihood phylogenetics: model selection, ultrafast bootstrap, partitions, mixtures | CLI | Minh et al., *Mol. Biol. Evol.* 37:1530-1534 (2020); `github.com/iqtree/iqtree2` |
| msprime | Coalescent simulation of ancestral recombination graphs, output as tree sequences | Python with C core | Baumdicker et al., *Genetics* 220(3):iyab229 (2022); Kelleher, Etheridge & McVean, *PLoS Comput. Biol.* 12(5):e1004842 (2016); `github.com/tskit-dev/msprime` |
| SLiM | Genetically explicit forward-time simulation, scripted in Eidos | C++, CLI and SLiMgui | Haller, Ralph & Messer, *Mol. Biol. Evol.* 2026, 10.1093/molbev/msaf313; `messerlab.org/slim/` |
| stdpopsim | Curated demographic models, genetic maps and annotations for standardized popgen simulation | Python | Adrion et al., *eLife* 2020, 10.7554/eLife.54967; Lauterbur et al., *eLife* 2023, 10.7554/eLife.84874; `github.com/popsim-consortium/stdpopsim` |
| tskit | Succinct tree-sequence library for population-scale ARGs and genotypes | C and Python APIs; Rust in tskit-rust | *Nat. Methods* 10.1038/s41592-026-03325-1; Wong et al., *Genetics* 2024, 10.1093/genetics/iyae100; `github.com/tskit-dev/tskit` |
| REGENIE | Whole-genome regression for biobank-scale GWAS of quantitative and binary traits | C++, CLI | Mbatchou et al., *Nat. Genet.* 53:1097-1103 (2021); `github.com/rgcgithub/regenie` |

The scverse packages (scanpy, anndata, muon, squidpy) share one data model, which is what makes them composable; Seurat does not, and moving between the two ecosystems means a format conversion that loses some slots. Of the assemblers, hifiasm takes HiFi reads and Verkko combines HiFi with ultra-long ONT — the choice follows the data, not a quality ranking (Ch. 29, Ch. 30).

## ML for biology

| Tool | What it does | Interface | Reference |
|---|---|---|---|
| ESM | Protein language models; the current project is `evolutionaryscale/esm` (ESM3, ESM C), while `facebookresearch/esm` (ESM-1b, ESM-2, ESMFold) is archived and read-only | Python | Hayes et al., *Science* 2025, 10.1126/science.ads0018; legacy: Lin et al., *Science* 379(6637):1123-1130 (2023); `github.com/evolutionaryscale/esm` |
| OpenFold | Trainable, memory-efficient PyTorch reproduction of AlphaFold2, with released training data | Python/PyTorch | Ahdritz et al., bioRxiv 10.1101/2022.11.20.517210; `github.com/aqlaboratory/openfold` |
| Boltz | Open biomolecular complex structure prediction; the later model adds binding-affinity prediction | Python/PyTorch | Wohlwend et al., bioRxiv 10.1101/2024.11.19.624167; Passaro et al., bioRxiv 10.1101/2025.06.14.659707; `github.com/jwohlwend/boltz` |
| Chai-1 | All-atom complex prediction for proteins, nucleic acids and ligands, optionally without MSAs | Python | Chai Discovery, bioRxiv 10.1101/2024.10.10.615955; `github.com/chaidiscovery/chai-lab` |
| RFdiffusion | Diffusion over protein backbones: unconditional generation, motif scaffolding, binder and symmetric design | Python/PyTorch, CLI | Watson et al., *Nature* 2023; bioRxiv 10.1101/2022.12.09.519842; `github.com/RosettaCommons/RFdiffusion` |
| RFdiffusion2 | Atom-level active-site scaffolding for enzyme design | Python | Ahern, Yim, Tischer et al., bioRxiv 2025; `github.com/RosettaCommons/RFdiffusion2` |
| RFdiffusionAA | All-atom RFdiffusion, generating backbones directly around a ligand, metal or cofactor | Python, container | Krishna et al., *Science* 2024, 10.1126/science.adl2528; `github.com/baker-laboratory/rf_diffusion_all_atom` |
| ProteinMPNN | Message-passing graph network for fixed-backbone sequence design | Python/PyTorch, CLI | Dauparas et al., *Science* 378(6615):49-56 (2022); `github.com/dauparas/ProteinMPNN` |
| LigandMPNN | Sequence design conditioned on atomic context: ligands, nucleotides, metals | Python/PyTorch, CLI | Dauparas et al., bioRxiv 10.1101/2023.12.22.573103; `github.com/dauparas/LigandMPNN` |
| CREsted | Trains and interprets models of cell-type-specific enhancers from scATAC-seq, and designs synthetic CREs | Python (Keras 3) | Kempynck, De Winter et al., *Nat. Methods* 2026, 10.1038/s41592-026-03057-2; `github.com/aertslab/CREsted` |
| Foldseek | Structure search and all-against-all structural alignment at sequence-search speed, via a 3Di alphabet | CLI | van Kempen et al., *Nat. Biotechnol.* 2023, 10.1038/s41587-023-01773-0; `github.com/steineggerlab/foldseek` |
| COBRApy | Constraint-based reconstruction and analysis: FBA, FVA, gene deletions, flux sampling | Python | Ebrahim, Lerman, Palsson & Hyduke, *BMC Syst. Biol.* 7:74 (2013); `github.com/opencobra/cobrapy` |

The three RFdiffusion repositories are separate projects with different capabilities, not versions of one tool, and a paper citing "RFdiffusion" without saying which has not specified its method (Ch. 137, Ch. 138, Ch. 141). The two ESM repositories carry different models and different licences; the archived one still holds ESM-2 and ESMFold, which much published work depends on.

## Cheminformatics

| Tool | What it does | Interface | Reference |
|---|---|---|---|
| RDKit | Cheminformatics toolkit: molecule I/O, substructure search, descriptors, conformers, fingerprints | C++ core with Python, Java, C# and JavaScript bindings | No canonical paper; the project cites a Zenodo DOI. `rdkit.org`, `github.com/rdkit/rdkit` |
| OpenBabel | Interconverts chemical file formats; also search, descriptors and force-field geometry | C++ library, `obabel` CLI, Python | O'Boyle et al., *J. Cheminform.* 2011, 10.1186/1758-2946-3-33; `github.com/openbabel/openbabel` |
| DeepChem | Models, featurizers and dataset splitters for molecules, materials and quantum chemistry | Python (TensorFlow, PyTorch, JAX) | Ramsundar et al., *Deep Learning for the Life Sciences*, O'Reilly 2019; `github.com/deepchem/deepchem` |
| Chemprop | Directed message-passing networks over molecular graphs for property prediction | Python/PyTorch, CLI | *J. Chem. Inf. Model.* 10.1021/acs.jcim.3c01250; `github.com/chemprop/chemprop` |
| AutoDock Vina | Empirical-scoring protein-ligand docking and virtual screening, with batch and multi-ligand modes | C++, CLI and Python | Eberhardt, Santos-Martins, Tillack & Forli, *J. Chem. Inf. Model.* 2021, 10.1021/acs.jcim.1c00203; Trott & Olson, *J. Comput. Chem.* 2010; `github.com/ccsb-scripps/AutoDock-Vina` |
| DiffDock | Diffusion generative model predicting ligand pose with a confidence score; no affinity prediction | Python/PyTorch | Corso et al., *ICLR* 2023, arXiv:2210.01776; `github.com/gcorso/DiffDock` |
| PoseBusters | Physical and chemical validity checks on docked or generated poses | Python, `bust` CLI | Buttenschoen, Morris & Deane, *Chem. Sci.* 2023, 10.1039/D3SC04185A; `github.com/maabuu/posebusters` |
| AiZynthFinder | Retrosynthetic planning by Monte Carlo tree search guided by a template-prediction network | Python, CLI | Genheden, Thakkar et al., *J. Cheminform.* 2020; `github.com/MolecularAI/aizynthfinder` |
| Syntheseus | Benchmarking harness pairing retrosynthesis search algorithms with wrapped single-step models | Python, CLI | Maziarz et al., *Faraday Discuss.* 2024; `github.com/microsoft/syntheseus` |
| Open Force Field | Applies and develops SMIRNOFF force fields by direct chemical-environment perception from the graph | Python, exports to OpenMM, GROMACS, Amber, LAMMPS | Mobley et al., *J. Chem. Theory Comput.* 2018, 10.1021/acs.jctc.8b00640; `github.com/openforcefield/openff-toolkit` |

Syntheseus is published under `microsoft/`, not alongside AiZynthFinder under `MolecularAI/`, which is the obvious wrong guess. PoseBusters exists because docking and generative-chemistry benchmarks had been scoring physically impossible poses as successes (Ch. 165, Ch. 178).

## Computational biochemistry

| Tool | What it does | Interface | Reference |
|---|---|---|---|
| OpenMM | GPU molecular dynamics with custom-force expressions and pluggable compute platforms | C++ core, Python API | Eastman et al., *PLoS Comput. Biol.* 2017, 10.1371/journal.pcbi.1005659; `github.com/openmm/openmm` |
| GROMACS | High-performance classical MD with multi-level CPU/GPU parallelism and analysis tools | `gmx` CLI suite | Abraham et al., *SoftwareX* 2015; `gromacs.org` |
| AMBER | Biomolecular simulation suite and the Amber force-field family; GPU MD | CLI programs; AmberTools adds Python tooling | Case et al., Amber, University of California, San Francisco; AmberTools: Case et al., *J. Chem. Inf. Model.* 2023; `ambermd.org` |
| ASE | Objects and a calculator interface for building, running and analysing atomistic simulations | Python, `ase` CLI | Larsen et al., *J. Phys.: Condens. Matter* 2017, 10.1088/1361-648X/aa680e; `ase-lib.org`, `gitlab.com/ase/ase` |
| PySCF | Quantum chemistry as composable Python objects: HF, DFT, MP2, CC, CASSCF, periodic methods | Python with C kernels | Sun et al., *J. Chem. Phys.*; `github.com/pyscf/pyscf` |
| MACE | Higher-order equivariant message passing for machine-learned interatomic potentials | Python/PyTorch | Batatia, Kovács, Simm, Ortner & Csányi, *NeurIPS* 2022; `github.com/ACEsuit/mace` |
| mace-foundations | Pre-trained MACE foundation potentials spanning the periodic table (MACE-MP) and organic chemistry (MACE-OFF) | Model weights, used from MACE | Batatia et al., arXiv:2401.00096; MACE-OFF arXiv:2312.15211; `github.com/ACEsuit/mace-foundations` |
| PLUMED | Computes collective variables and applies free-energy biases inside host MD codes | C++ library and CLI, patched into engines | PLUMED consortium, *Nat. Methods* 2019, 10.1038/s41592-019-0506-8; Tribello et al., *Comput. Phys. Commun.* 2014; `github.com/plumed/plumed2` |
| sire | Framework for manipulating and interconverting biomolecular system representations | Python/C++ | Woods et al., *J. Chem. Phys.* 2024, 10.1063/5.0200458; `github.com/OpenBioSim/sire` |
| EMLE | Electrostatic embedding of ML potentials in ML/MM dynamics, from ML-region positions and MM charges | Python; drives sander and OpenMM | Zinovjev et al., *J. Chem. Theory Comput.* 2024, 10.1021/acs.jctc.4c00248; `github.com/chemle/emle-engine` |
| PyEMMA | MSM and HMM estimation from MD: featurization, TICA, clustering, transition path theory. Archived and unmaintained; the project directs users to deeptime | Python | Scherer et al., *J. Chem. Theory Comput.* 2015; `github.com/markovmodel/PyEMMA` |
| deeptime | Dynamical models from time series: MSMs, HMMs, Koopman operators, VAMPnets | Python, scikit-learn-style estimators | Hoffmann et al., *Mach. Learn.: Sci. Technol.* 2021, 10.1088/2632-2153/ac3de0; `github.com/deeptime-ml/deeptime` |
| MDAnalysis | Reads and analyses trajectories from many engines through a Universe/AtomGroup selection model | Python | Michaud-Agrawal et al., *J. Comput. Chem.* 2011; Gowers et al., *SciPy* 2016; `github.com/MDAnalysis/mdanalysis` |
| MDTraj | Fast trajectory I/O across formats, with geometric and structural analysis | Python with C extensions | McGibbon et al., *Biophys. J.* 2015, 10.1016/j.bpj.2015.08.015; `github.com/mdtraj/mdtraj` |
| BioEmu | Diffusion model sampling an approximate equilibrium ensemble for a protein monomer | Python | Lewis, Hempel, Jiménez-Luna et al., *Science* 2025, 10.1126/science.adv9817; `github.com/microsoft/bioemu` |
| AlphaFlow | AlphaFold fine-tuned with a flow-matching objective to generate conformational ensembles | Python/PyTorch | Jing, Berger & Jaakkola, arXiv:2402.04845; `github.com/bjing2016/alphaflow` |
| cryoDRGN | Neural-field reconstruction of continuous conformational heterogeneity from cryo-EM particles | Python, CLI | Zhong, Bepler, Berger & Davis, *Nat. Methods* 2021, 10.1038/s41592-020-01049-4; `github.com/ml-struct-bio/cryodrgn` |
| RELION | Empirical-Bayes 2D/3D classification and refinement for cryo-EM and cryo-ET | GUI and CLI | Scheres, *J. Struct. Biol.* 2012, 10.1016/j.jsb.2012.09.006; `github.com/3dem/relion` |
| cryoSPARC | End-to-end single-particle cryo-EM processing; proprietary, free for non-profit academic use | Web platform | Punjani, Rubinstein, Fleet & Brubaker, *Nat. Methods* 2017, 10.1038/nmeth.4169; `cryosparc.com` |
| IMP | Scores and samples macromolecular assembly models against heterogeneous experimental restraints | C++ with Python interface | Russel et al., *PLoS Biol.* 2012, 10.1371/journal.pbio.1001244; `github.com/salilab/imp` |
| PocketMiner | Graph network predicting where cryptic pockets will open, from a single input structure | Python/TensorFlow; web server. No standalone repository: the code is on the `pocket_pred` branch of `Mickdub/gvp` | Meller et al., *Nat. Commun.* 2023, 10.1038/s41467-023-36699-3 |
| CALVADOS | Coarse-grained implicit-solvent simulation of disordered and multi-domain proteins | Python on OpenMM | Tesei, Schulze, Crehuet & Lindorff-Larsen, *PNAS* 2021; `github.com/KULL-Centre/CALVADOS` |
| Mpipi | Residue-level coarse-grained model for biomolecular phase separation. A parameter set, not a package: distributed as LAMMPS inputs | LAMMPS inputs and parameters | Joseph et al., *Nat. Comput. Sci.* 2021, 10.1038/s43588-021-00155-3 |

PyEMMA and deeptime are not alternatives: the first is archived and points at the second. cryoSPARC is the only closed-source entry in this group, which matters for reproducibility claims about a published reconstruction (Ch. 242).

## Systems biology

| Tool | What it does | Interface | Reference |
|---|---|---|---|
| COPASI | Simulates and analyses biochemical networks: ODE, stochastic, steady state, optimization, fitting | C++; GUI, CLI and bindings | Hoops et al., *Bioinformatics* 2006, 10.1093/bioinformatics/btl485; `copasi.org` |
| Tellurium | Python modelling environment bundling a simulator with the model-definition and reproducibility standards | Python | Choi et al., *Biosystems* 2018; Medley et al., *PLoS Comput. Biol.* 2018; `github.com/sys-bio/tellurium` |
| libRoadRunner | SBML simulation engine using LLVM JIT code generation for ODE and stochastic integration | C/C++ core with Python and Julia bindings | Welsh et al., *Bioinformatics* 2023, 10.1093/bioinformatics/btac770; `github.com/sys-bio/roadrunner` |
| AMICI | Compiles ODE models to C++ and computes forward and adjoint sensitivities via SUNDIALS | Python and C++; imports SBML and PySB | Fröhlich et al., *Bioinformatics* 2021, 10.1093/bioinformatics/btab227; `github.com/AMICI-dev/AMICI` |
| PEtab | File format specifying a parameter-estimation problem for a dynamic model | TSV plus YAML specification, with Python and R libraries | Schmiester et al., *PLoS Comput. Biol.* 2021, 10.1371/journal.pcbi.1008646; `petab.readthedocs.io` |
| pyPESTO | Parameter estimation: multi-start optimization, profile likelihoods, sampling, model selection | Python | Schälte et al., *Bioinformatics* 2023, 10.1093/bioinformatics/btad711; `github.com/ICB-DCM/pyPESTO` |
| DifferentialEquations.jl | Unified solvers for ODE, SDE, DAE, DDE and jump problems with event handling | Julia | Rackauckas & Nie, *J. Open Res. Softw.* 2017, 10.5334/jors.151; `github.com/SciML/DifferentialEquations.jl` |
| DiffEqFlux | Implicit-layer architectures: neural ODE/SDE/DDE, Hamiltonian networks, continuous normalizing flows | Julia | Rackauckas et al., arXiv:1902.02376; `github.com/SciML/DiffEqFlux.jl` |
| Diffrax | Differentiable, GPU-capable ODE/SDE/CDE solvers with several adjoint methods | Python/JAX | Kidger, *On Neural Differential Equations*, DPhil thesis, Oxford 2021; `github.com/patrick-kidger/diffrax` |
| MaBoSS | Continuous-time Markov simulation over Boolean networks by kinetic Monte Carlo | C++ engine; CLI, Python, web | Stoll et al., *Bioinformatics* 2017, 10.1093/bioinformatics/btx123; `maboss.curie.fr` |
| PhysiBoSS | Couples per-agent Boolean signalling to agent-based cell mechanics | C++ with OpenMP; also a PhysiCell add-on | Letort et al., *Bioinformatics* 2018, 10.1093/bioinformatics/bty766 |
| BioNetGen | Rule-based specification of reaction networks, with network generation and simulation | Perl, C++ and Python; CLI | Harris et al., *Bioinformatics* 2016, 10.1093/bioinformatics/btw469; `github.com/RuleWorld/bionetgen` |
| Kappa | Rule-based language and stochastic simulator for site-graph agents with binding and internal states | OCaml (KaSim), Python, browser UI | Boutillier, Feret, Krivine & Fontana, *The Kappa Language and Tools*; `kappalanguage.org` |
| PySB | Rule-based biochemical models written as Python programs from reusable macros | Python | Lopez, Muhlich, Bachman & Sorger, *Mol. Syst. Biol.* 2013, 10.1038/msb.2013.1; `pysb.org` |
| Vivarium | Interface and discrete-event engine wiring independent models into one multiscale composite | Python | Agmon et al., *Bioinformatics* 2022, 10.1093/bioinformatics/btac049; `github.com/vivarium-collective/vivarium-core` |
| Lattice Microbes | GPU sampling of the chemical and reaction-diffusion master equations | CUDA/C++ with `lm` CLI and pyLM | Hallock et al., *Parallel Comput.* 2014; Roberts, Stone & Luthey-Schulten, *J. Comput. Chem.* 2013 |
| PhysiCell | Off-lattice agent-based simulation of 3-D cell populations with cycle, death and mechanics models | C++ | Ghaffarizadeh et al., *PLoS Comput. Biol.* 2018, 10.1371/journal.pcbi.1005991; `PhysiCell.MathCancer.org` |
| Morpheus | GUI environment combining cell-based methods with ODEs and reaction-diffusion | GUI driven by MorpheusML | Starruß, de Back, Brusch & Deutsch, *Bioinformatics* 2014, 10.1093/bioinformatics/btt772; `morpheus.gitlab.io` |
| CompuCell3D | Cellular-Potts virtual-tissue modelling with coupled PDE solvers | C++ core with Python bindings and GUI | Swat et al., *Methods Cell Biol.* 2012; `compucell3d.org` |
| COMETS | Spatially structured microbial-community simulation by dynamic FBA with discretized diffusion | Java core; Python and MATLAB toolboxes | Dukovski et al., *Nat. Protoc.* 2021, 10.1038/s41596-021-00593-3; `github.com/segrelab/comets` |
| NetworkX | Graph data structures and algorithms: traversal, centrality, community detection, generators | Python | Hagberg, Schult & Swart, *SciPy* 2008; `networkx.org` |
| PyTorch Geometric | GNN layers, benchmark datasets, transforms and mini-batch loaders | Python/PyTorch | Fey & Lenssen, *ICLR workshop* 2019, arXiv:1903.02428; `github.com/pyg-team/pytorch_geometric` |
| eQuilibrator | Database and estimator of Gibbs free energies and equilibrium constants for biochemical reactions | Web interface and `equilibrator-api` | Beber et al., *Nucleic Acids Res.* 2021, 10.1093/nar/gkab1106 |
| BioSimulators | Registry of containerized simulation tools with uniform interfaces and validation | Web registry; per-tool Python, CLI and Docker | Shaikh et al., *Nucleic Acids Res.* 2022, 10.1093/nar/gkac331; `biosimulators.org` |

PEtab and BioSimulators are specifications rather than simulators, and are the pieces that make a published model re-runnable (Ch. 268).

## Synthetic biology

| Tool | What it does | Interface | Reference |
|---|---|---|---|
| Cello | Compiles a Verilog logic specification into circuit DNA using characterized gates | Java | Nielsen et al., *Science* 2016, 10.1126/science.aac7341; Jones et al., *Nat. Protoc.* 17:1097-1113 (2022); `github.com/CIDARLAB/Cello-v2` |
| SBOL | Community data standard and visual language for exchanging genetic designs | Data standard | McLaughlin et al., *Front. Bioeng. Biotechnol.* 8 (2020), 10.3389/fbioe.2020.01009; `sbolstandard.org` |
| pySBOL3 | Python API for reading, writing and manipulating SBOL 3 documents | Python | Mitchell, Beal & Bartley, *ACS Synth. Biol.* 2022, 10.1021/acssynbio.2c00249; `github.com/SynBioDex/pySBOL3` |
| SBOL-utilities | Converters, graphing and expansion utilities over SBOL 3 data | Python, CLI | No citation given by the project; `github.com/SynBioDex/SBOL-utilities` |
| SynBioHub | Web repository for depositing, searching and sharing SBOL designs | Web portal | McLaughlin et al., *ACS Synth. Biol.* 2018, 10.1021/acssynbio.7b00403; `synbiohub.org` |
| Benchling | Commercial cloud ELN and LIMS with sequence tools, primer and CRISPR design | SaaS with REST API | Commercial product; `benchling.com` |
| j5 | Automates scar-less and combinatorial multi-part assembly design (Golden Gate, SLIC, Gibson) | Web service | Hillson, Rosengarten & Keasling, *ACS Synth. Biol.* 1(1):14-21, 10.1021/sb2000116; `j5.jbei.org` |
| DIVA | JBEI platform fronting j5 assembly design | Web portal | No citation given by the project; `public-diva.jbei.org` |
| RBS Calculator | Predicts and designs ribosome binding sites for a target translation initiation rate | Web interface | Salis, Mirsky & Voigt, *Nat. Biotechnol.* 27:946-950 (2009), 10.1038/nbt.1568; `salislab.net` |
| DNA Chisel | Optimizes sequences against composable constraints and objectives: codon use, GC, site removal | Python, CLI and web | Zulkower & Rosser, *Bioinformatics* 36(16):4508-4509 (2020); `github.com/Edinburgh-Genome-Foundry/DnaChisel` |
| DNA Cauldron | Simulates assembly batches to predict constructs and flag design flaws | Python, web app | No citation given by the project; `github.com/Edinburgh-Genome-Foundry/DnaCauldron` |
| DNA Features Viewer | Plots annotated features from GenBank, GFF or Biopython records | Python | No citation given by the project; `github.com/Edinburgh-Genome-Foundry/DnaFeaturesViewer` |
| Primer3 | Selects PCR primers and internal oligos under mispriming and quality constraints | C with CLI | Untergasser et al., *Nucleic Acids Res.* 40(15):e115 (2012); `github.com/primer3-org/primer3` |
| NUPACK | Analyses and designs nucleic acid structures and devices from secondary-structure energy models | Python module and web app; non-commercial licence requiring a paid subscription | Zadeh et al., *J. Comput. Chem.* 32:170-173 (2011); `docs.nupack.org` |
| ViennaRNA | RNA secondary structure prediction and comparison: MFE, partition function, folding kinetics | C library, CLI, Python and Perl bindings | Lorenz et al., *Algorithms Mol. Biol.* 6:26 (2011); `github.com/ViennaRNA/ViennaRNA` |
| Geneious Prime | Commercial desktop sequence-analysis and molecular-biology suite | Desktop application with plugins | Commercial product; `geneious.com` |
| iBioSim | CAD for modelling, analysis and design of genetic circuits; imports and exports SBML and SBOL | Java desktop | Watanabe et al., *ACS Synth. Biol.* 8(7):1560-1563, 10.1021/acssynbio.8b00078; `github.com/MyersResearchGroup/iBioSim` |
| Flapjack | Data management and analysis for time-series expression from plate readers and flow cytometry | Web app with REST API and a Python client | Yáñez Feliú et al., *ACS Synth. Biol.* 10(1):183-191 (2021); `github.com/RudgeLab/flapjack` |
| FlowCal | Reads FCS files, gates and transforms flow cytometry data, and calibrates to MEF units | Python with an Excel interface | Castillo-Hair, Sexton et al., *ACS Synth. Biol.* 2016, 10.1021/acssynbio.5b00284; `github.com/taborlab/FlowCal` |

NUPACK's licence restricts it to non-commercial academic use *and* requires a paid subscription, which is worth checking before building a pipeline around it. FlowCal matters out of proportion to its size: calibration to molecules of equivalent fluorophore is what makes a measurement comparable between laboratories (Ch. 314).

## Drug discovery

| Resource | What it does | Interface | Reference |
|---|---|---|---|
| Open Targets Platform | Integrates genetics, omics, chemistry and literature evidence to score and prioritize targets | Web portal, API, bulk downloads | Buniello et al., *Nucleic Acids Res.* 2025; `platform.opentargets.org` |
| Open Targets Genetics | No longer a separate portal: merged into the Platform, the web interface deprecated in 2025, with `genetics.opentargets.org` redirecting. Legacy data remains on the EMBL-EBI FTP, last updated 2022 | — | Open Targets community announcement, 31 July 2025 |
| DepMap | Cancer dependency data from genome-wide CRISPR screens across cancer models, with analysis tools | Web portal, bulk downloads | Per-dataset citations given in the portal's download panel; `depmap.org/portal/` |
| ChEMBL | Curated bioactive molecules and their measured bioactivities from the medicinal chemistry literature | Web, API, FTP | Zdrazil et al., *Nucleic Acids Res.* 52(D1):D1180-D1192, 10.1093/nar/gkad1004; `ebi.ac.uk/chembl/` |
| BindingDB | Measured binding affinities between drug targets and small drug-like molecules | Web portal | Gilson et al., *Nucleic Acids Res.* 44:D1045-D1063 (2016); `bindingdb.org` |
| Therapeutics Data Commons | AI-ready datasets, task definitions and leaderboards across modalities and discovery stages | Python library and website | Huang et al., *NeurIPS Datasets and Benchmarks* 2021; Huang et al., *Nat. Chem. Biol.* 2022; `tdcommons.ai` |
| NetMHCpan | Neural-network prediction of peptide binding and presentation by any MHC class I of known sequence | Web server and local install | Reynisson et al., *Nucleic Acids Res.* 48:W449-W454 (2020); `services.healthtech.dtu.dk` |
| MHCflurry | Open pan-allele predictor of MHC class I presentation, including antigen processing | Python | O'Donnell, Rubinsteyn & Laserson, *Cell Systems* 2020, 10.1016/j.cels.2020.06.010; `github.com/openvax/mhcflurry` |
| IEDB analysis tools | Epitope prediction suite: MHC I and II binding, processing, immunogenicity, B-cell epitopes, population coverage | Web portal and downloadable tools | Vita et al., *Nucleic Acids Res.* 47(D1):D339-D343, 10.1093/nar/gky1006; `iedb.org` |
| ANARCI | Numbers antibody and TCR variable domains (Chothia, Kabat, IMGT) and assigns germline and species | Python, CLI, web server | Dunbar & Deane, *Bioinformatics* 32(2):298-300 (2016); `github.com/oxpig/ANARCI` |
| Observed Antibody Space | Cleaned and numbered immune repertoire sequences from many studies, filterable by chain, species and disease | Web search and bulk download | Olsen, Boyles & Deane, *Protein Sci.* 2021; `opig.stats.ox.ac.uk/webapps/oas/` |
| ImmuneBuilder | Fast deep-learning structure prediction for antibody Fv, nanobody and TCR models | Python | Abanades et al., *Commun. Biol.* 2023, 10.1038/s42003-023-04927-7; `github.com/oxpig/ImmuneBuilder` |
| Simcyp | Commercial PBPK simulator for predicting human drug disposition | Licensed desktop software | Commercial product (Certara); `certara.com` |
| PK-Sim and Open Systems Pharmacology | Whole-body PBPK model building from a physiology database, with MoBi for custom PBPK/PD and QSP | Open-source Windows applications with an R toolchain | Lippert et al., *CPT Pharmacometrics Syst. Pharmacol.* 8(12):878-882 (2019); `github.com/Open-Systems-Pharmacology/PK-Sim` |
| nlmixr2 | Fits and compares nonlinear mixed-effects PK/PD models, solving with rxode2 | R | Fidler, CRAN package `nlmixr2`; `nlmixr2.org` |
| Monolix | Commercial population PK/PD modelling by nonlinear mixed-effects SAEM estimation | Licensed application | Commercial product (Simulations Plus, formerly Lixoft) |
| ADMET-AI | Chemprop-based ADMET prediction over TDC endpoints, for large libraries | Python and web server | Swanson et al., *Bioinformatics* 40(7):btae416 (2024); `github.com/swansonk14/admet_ai` |
| Deep-PK | Deep-learning prediction of small-molecule PK and toxicity across many endpoints | Web server with API | Myung, de Sá & Ascher, *Nucleic Acids Res.* 52(W1):W469-W475 (2024); `biosig.lab.uq.edu.au/deeppk/` |

Of the PK tools, Simcyp and Monolix are licensed products and PK-Sim is not, which constrains which of them can appear in a reproducible published workflow. The modelling they implement is Ch. 408 and Ch. 409.

## Cancer, pathogen, breeding, connectomics, nanotechnology, aging, privacy, literature and quantum

| Tool | What it does | Interface | Reference |
|---|---|---|---|
| SigProfilerMatrixGenerator | Builds SBS, DBS, indel, SV and CNV mutational matrices from variant calls and plots them | Python, R wrapper | Bergstrom et al., *BMC Genomics* 20:685 (2019); Khandekar et al., *BMC Genomics* 24:469 (2023); `github.com/AlexandrovLab/SigProfilerMatrixGenerator` |
| SigProfilerExtractor | De novo signature extraction by NMF with stability-based rank selection | Python | Islam et al., *Cell Genomics* 2022, 10.1016/j.xgen.2022.100179; `github.com/AlexandrovLab/SigProfilerExtractor` |
| SigProfilerAssignment | Assigns known COSMIC signatures to samples and to individual mutations | Python | Díaz-Gay et al., *Bioinformatics* 39(12):btad756 (2023); `github.com/AlexandrovLab/SigProfilerAssignment` |
| PyClone | Dirichlet-process inference of clonal structure and mutation cellular prevalence | Python, CLI | Roth et al., *Nat. Methods* 11:396-398 (2014); `github.com/Roth-Lab/pyclone` |
| PyClone-VI | Variational-inference rewrite for whole-genome-scale clonal inference | Python, CLI | *BMC Bioinformatics* 10.1186/s12859-020-03919-2; `github.com/Roth-Lab/pyclone-vi` |
| Nextstrain | Continuously updated phylodynamic analyses and visualizations of pathogen genomes | Web platform with Augur and Auspice | Hadfield et al., *Bioinformatics* 2018; `nextstrain.org` |
| Augur | The phylogenetic steps behind Nextstrain builds: align, tree, refine, traits, export | Python, CLI | Huddleston et al., *JOSS* 6(57):2906 (2021); `github.com/nextstrain/augur` |
| BEAST2 | Bayesian MCMC inference of rooted, time-measured phylogenies under strict or relaxed clocks | Java with BEAUti GUI and a package system | Bouckaert et al., *PLoS Comput. Biol.* 15(4):e1006650 (2019); `beast2.org` |
| pangolin | Assigns SARS-CoV-2 genomes to named Pango lineages | Python, CLI and web | O'Toole, Scher et al., *Virus Evol.* 7(2):veab064 (2021); `github.com/cov-lineages/pangolin` |
| ASReml | Commercial REML engine for linear mixed models with complex random-effect and residual structures | Licensed; R, standalone and Python interfaces | Commercial product (VSN International) |
| BGLR | Bayesian shrinkage and variable-selection regression for genomic prediction | R | Pérez & de los Campos, *Genetics* 2014, 10.1534/genetics.114.164442; `github.com/gdlc/BGLR-R` |
| AlphaSimR | Stochastic simulation of plant and animal breeding programmes with genomic selection | R | Gaynor, Gorjanc & Hickey, *G3* 11(2):jkaa017 (2021); `github.com/gaynorr/AlphaSimR` |
| CAVE | Stores and versions connectomics segmentations and large dynamic annotation sets | Server microservices with a Python client | Dorkenwald, Schneider-Mizell et al., *Nat. Methods* 2025, 10.1038/s41592-024-02426-z; `github.com/CAVEconnectome/CAVEclient` |
| neuroglancer | WebGL viewer for volumetric EM and segmentation data, meshes and skeletons | TypeScript/WebGL with Python integration | No citation given by the project; `github.com/google/neuroglancer` |
| SpikeInterface | Unified API for spike sorting: extractors, sorter wrappers, postprocessing, curation, quality metrics | Python | Buccino et al., *eLife* 9:e61834 (2020); `github.com/SpikeInterface/spikeinterface` |
| cadnano | Design tool for 3-D DNA origami: helix layout and staple routing | Desktop application with plugins | No citation given by the project; `cadnano.org` |
| scadnano | Browser-based, scriptable designer for DNA nanostructures | Web app with a Python scripting library | Doty, Lee & Stérin, *DNA 2020*, 10.4230/LIPIcs.DNA.2020.9; `github.com/UC-Davis-molecular-computing/scadnano` |
| oxDNA | Coarse-grained MD and MC for DNA, RNA, hybrid and patchy-particle systems, on CPU and CUDA | C++ engine with Python analysis | Poppleton et al., *JOSS* 8:4693 (2023); Rovigatti et al., *J. Comput. Chem.* 36:1 (2015); `github.com/lorenzo-rovigatti/oxDNA` |
| methylclock | Estimates DNA methylation age with published epigenetic clocks from array data | R/Bioconductor | Pelegrí-Sisó et al., *Bioinformatics* 37(12):1759-1760 (2021); `github.com/isglobal-brge/methylclock` |
| biolearn | Loads public aging-biomarker cohorts and runs reference clock implementations | Python | bioRxiv 10.1101/2023.12.02.569722; `github.com/bio-learn/biolearn` |
| PySyft | Private and remote data science: federated learning, differential privacy, encrypted computation | Python | No citation given by the project; `github.com/OpenMined/PySyft` |
| Flower | Framework for federated learning across ML frameworks and real devices | Python | Beutel et al., arXiv:2007.14390; `github.com/adap/flower` |
| OpenDP | Statistical algorithms with differential-privacy proofs | Rust core with Python bindings | Project `CITATION.cff`; `github.com/opendp/opendp` |
| scispaCy | spaCy pipelines and models for biomedical text: NER, abbreviation resolution, entity linking | Python | Neumann, King, Beltagy & Ammar, *BioNLP* 2019; `github.com/allenai/scispacy` |
| PubTator | Biomedical entity annotations and relation extraction over PubMed and PMC, with semantic search | Web portal, REST API, bulk download | Wei et al., *Nucleic Acids Res.* 52(W1):W540-W546 (2024); `ncbi.nlm.nih.gov/research/pubtator3/` |
| BioC | Minimal XML and JSON format for exchanging biomedical text and annotations between tools | Format specification with libraries in several languages | Comeau et al., *Database* 2013:bat064; `bioc.sourceforge.net` |
| Qiskit | SDK for building, transpiling and running quantum circuits, operators and primitives | Python with a C API | Javadi-Abhari et al., arXiv:2405.08810; `github.com/Qiskit/qiskit` |
| PennyLane | Automatic differentiation of hybrid quantum-classical computations | Python | Bergholm et al., arXiv:1811.04968; `github.com/PennyLaneAI/pennylane` |

### Secure multiparty GWAS

The outline names "SMC-GWAS" under private computation. No tool, package or paper of that name exists; the row is kept here rather than dropped, because a reader who goes looking should be told so and pointed at the real work.

| Tool | What it does | Interface | Reference |
|---|---|---|---|
| secure-gwas | Three-party MPC protocol for GWAS — QC, population-stratification correction and association testing without revealing genotypes or phenotypes | C++ | Cho, Wu & Berger, *Nat. Biotechnol.* 2018; `github.com/hhcho/secure-gwas` |
| SF-GWAS | Secure *and* federated GWAS at biobank scale | Go | Cho, Froelicher, Chen et al., *Nat. Genet.* 2025; `github.com/hhcho/sfgwas` |

## Workflows and Rust crates

| Tool | What it does | Interface | Reference |
|---|---|---|---|
| Nextflow | Dataflow workflow engine running containerized pipelines across HPC schedulers and clouds | Groovy DSL and CLI on the JVM | Di Tommaso et al., *Nat. Biotechnol.* 2017, 10.1038/nbt.3820; `github.com/nextflow-io/nextflow` |
| nf-core | Community-curated Nextflow pipelines with tooling for templating, linting and releasing them | Python CLI and a pipeline registry | Ewels et al., *Nat. Biotechnol.* 2020, 10.1038/s41587-020-0439-x; `github.com/nf-core/tools` |
| `bio` (rust-bio) | Bioinformatics algorithms and data structures in Rust: alignment, pattern matching, FM-index, statistics | Rust crate | Köster, *Bioinformatics* 32(3):444-446 (2016); `crates.io/crates/bio` |
| `noodles` | Specification-compliant Rust I/O for BAM, BCF, BED, BGZF, CRAM, FASTA/FASTQ, GFF, GTF, SAM, tabix, VCF | Rust crates | No paper; `crates.io/crates/noodles` |
| `needletail` | Minimal-copy FASTA/FASTQ parsing and k-mer processing | Rust crate | No paper; `crates.io/crates/needletail` |
| `rust-htslib` | HTSlib bindings with a higher-level Rust API for BAM/CRAM and related formats | Rust crate linking HTSlib | No paper; `crates.io/crates/rust-htslib` |

The four Rust crates divide by intent: `noodles` is pure Rust and specification-first, `rust-htslib` wraps the C implementation and inherits both its performance and its behaviour, `needletail` optimizes the single hot path of reading sequences, and `bio` supplies algorithms rather than I/O. Which one a pipeline should use is Ch. 17.
