# Appendix G - Wet-Lab, Medicinal-Chemistry, and Synthetic-Biology Glossary for Computational Readers

- [A](#a)
- [B](#b)
- [C](#c)
- [D](#d)
- [E](#e)
- [F](#f)
- [G](#g)
- [H](#h)
- [I](#i)
- [K](#k)
- [L](#l)
- [M](#m)
- [N](#n)
- [O](#o)
- [P](#p)
- [Q](#q)
- [R](#r)
- [S](#s)
- [T](#t)
- [V](#v)
- [W](#w)
- [Z](#z)

Terms that appear unexplained in experimental papers and cannot be reconstructed from first principles. One alphabetical list, because a reader meeting a term rarely knows which field it came from. Where a concept has a canonical chapter, it is cited.

## A

**Activity cliff.** A pair of molecules that are structurally very similar and differ sharply in potency. Cliffs break the smoothness assumption behind most QSAR models and are where a model's error concentrates (Ch. 157, Ch. 162).

**ADME, ADMET.** Absorption, distribution, metabolism, excretion, and with the T, toxicity. The properties that decide whether a potent molecule can be a drug (Ch. 161).

**Affinity.** The strength of binding of a ligand to its target at equilibrium, reported as *K*<sub>d</sub> or *K*<sub>i</sub>. Distinct from potency, which is the concentration producing an effect in an assay and includes everything between binding and readout.

**Agonist, antagonist, inverse agonist, partial agonist.** An agonist activates a receptor; an antagonist blocks activation without producing it; an inverse agonist suppresses the receptor's basal activity; a partial agonist produces a submaximal response however much is added.

**Aliquot.** A portion of a stock divided off for single use, to avoid freeze-thaw cycles and contamination of the stock.

**Allosteric modulator.** A ligand binding away from the orthosteric (natural ligand) site that changes the receptor's response, positively (PAM) or negatively (NAM). Allosteric sites are often less conserved across a target family than the orthosteric site, which is why they are pursued for selectivity (Ch. 213).

**Assay window.** The separation between positive and negative controls in an assay, relative to their noise. A small window makes every downstream number unreliable regardless of sample size.

**Autoinduction.** A medium formulation in which the inducer is released by the cells' own metabolism as a preferred carbon source runs out, so expression starts without the experimenter adding anything.

## B

**Backbone.** In cloning, the vector into which an insert is placed — origin, marker and regulatory parts, everything but the cargo. In structural biology, the main chain of a protein. The same word, unrelated senses.

**Benchling.** A commercial electronic lab notebook widely used for sequence design and record-keeping; often the system of record a computational pipeline has to read from or write to.

**Bioavailability.** The fraction of an administered dose reaching systemic circulation unchanged, conventionally written *F*. Oral bioavailability folds absorption and first-pass metabolism into one number.

**Biofoundry.** An automated facility executing design-build-test-learn cycles at scale, with liquid handling, cultivation and analytics under one scheduler (Ch. 461).

**Bioisostere.** A substituent or group exchanged for another with similar physical or chemical properties, to change metabolism, solubility or permeability while keeping potency.

**Biological replicate, technical replicate.** Biological replicates are independent biological samples; technical replicates are repeated measurements of one sample. Technical replicates estimate measurement noise and do not license inference about the biology, and treating them as biological replicates inflates significance (Ch. 78).

**Blunt end, sticky end.** A double-stranded DNA end cut straight across, or one with a single-stranded overhang. Overhangs anneal to their complement, which is what makes directional and multi-part assembly possible (Ch. 317).

**Burden.** The cost an engineered construct imposes on its host by consuming ribosomes, polymerase, precursors and energy. Burden selects for mutants that have lost the construct, and is the usual reason a circuit stops working after a few days of growth (Ch. 313, Ch. 356).

## C

**Caco-2.** A human colorectal line that forms polarized monolayers, used as an in vitro model of intestinal permeability and efflux.

**Cassette.** A functional unit of DNA assembled as a block — typically promoter, ribosome binding site or 5′ UTR, coding sequence and terminator — intended to be moved as one piece.

**Chassis.** The host organism into which a design is built, considered as an engineering substrate: its growth, genetics, tooling and tolerances (Ch. 312, Ch. 451).

**Chemotype.** A class of molecules sharing a core structural motif. Hits from a screen are grouped into chemotypes before triage, because members of one chemotype usually share both their virtues and their liabilities.

**Clearance.** The volume of plasma cleared of a drug per unit time. Intrinsic clearance is the same quantity measured in vitro, typically in liver microsomes or hepatocytes, before blood flow and protein binding are applied (Ch. 408).

**Colony PCR.** PCR run directly on cells picked from a colony, to check whether a construct assembled correctly before investing in culture and sequencing.

**Competent cells.** Bacterial cells prepared to take up DNA, either chemically (heat shock) or by electroporation. Competence is a prepared state, not a natural one, for the strains used in cloning.

**Confluence.** The fraction of a culture vessel's growth surface covered by adherent cells. Many cell behaviours depend on it, so it is a condition to report, not an incidental detail.

**Copy number.** The number of plasmid molecules per cell, set mainly by the origin of replication. It multiplies expression and burden together, so a high-copy origin is not a free gain in output (Ch. 312 for the range, Ch. 313 for the burden).

**Covalent inhibitor.** An inhibitor forming a chemical bond with its target, reversibly or irreversibly. Irreversible inhibitors are governed by *k*<sub>inact</sub>/*K*<sub>I</sub> rather than by affinity alone, since potency accumulates with exposure time (Ch. 171).

**Cryptic promoter.** A sequence not intended as a promoter that nonetheless initiates transcription in the host. Cryptic promoters and terminators are the commonest cause of a part behaving differently in a new construct (Ch. 314).

**CYP inhibition.** Inhibition of cytochrome P450 enzymes by a candidate drug, which causes drug-drug interactions by slowing the clearance of co-administered drugs. Screened early because it ends programmes late (Ch. 406).

## D

**DBTL.** Design-build-test-learn, the iteration cycle organizing engineering biology. Which of the four stages is rate-limiting determines what a computational method can usefully accelerate (Ch. 9).

**Degron.** A sequence or chemical handle that targets a protein for degradation, used to make protein levels controllable rather than fixed.

**DMPK.** Drug metabolism and pharmacokinetics, the discipline and the data package covering what the body does to the molecule.

**DMSO tolerance.** The concentration of dimethyl sulfoxide — the standard solvent for compound libraries — that an assay withstands without artefact. It caps the top compound concentration testable, and is a frequent hidden constraint on screening design.

**Dose-response.** A series of measurements across compound concentrations, fitted to give EC<sub>50</sub> or IC<sub>50</sub> with a slope and asymptotes. A single-concentration measurement is not a dose-response and cannot yield either value.

## E

**Efflux.** Active transport of a compound out of a cell or tissue, typically by P-glycoprotein and related transporters. High efflux defeats passive permeability, and is the usual reason a permeable molecule fails to reach the brain.

**Electrocompetent, chemically competent.** Cells prepared for electroporation or for heat-shock transformation respectively. Electroporation gives higher transformation efficiency, which matters when building large libraries.

**ELISA.** An antibody-based plate assay quantifying a specific protein in a sample. Readout is colorimetric or luminescent against a standard curve.

**Epitope tag.** A short peptide (FLAG, HA, Myc, V5) fused to a protein so that a commercial antibody can detect or purify it, used where no antibody against the protein itself exists.

**Expression test.** A small-scale trial of whether a construct produces soluble protein in a given host and condition, before committing to a preparative culture. Expression and solubility fail far more often than cloning does (Ch. 133, Ch. 145).

## F

**FACS, MACS.** Fluorescence-activated and magnetic-activated cell sorting. FACS sorts single cells by fluorescence into populations and underlies most high-throughput selection schemes in mammalian cells; MACS is cheaper, faster and bulk.

**Fold-change, fold-induction.** The ratio of a measurement between two conditions, and specifically between induced and uninduced states of an inducible system. A high fold-induction with a leaky uninduced state and a low absolute output can be worse than a lower ratio with a tight off state.

**Fragment.** A small, low-complexity molecule, screened at high concentration to find weak but efficient starting points for growing into a lead (Ch. 171).

**Free fraction (*f*<sub>u</sub>).** The proportion of a drug in plasma or tissue not bound to protein, and so available to act. Potency measured in buffer and exposure measured as total concentration are not comparable without it.

## G

**Gating.** In flow cytometry, the selection of a cell subpopulation by drawing boundaries in the measured parameter space. Gates are analyst choices that determine the result, which is why the gating strategy is part of the method (Ch. 314).

**Gibson assembly, Golden Gate, Gateway.** Three cloning chemistries. Gibson joins fragments with overlapping ends by exonuclease chew-back and repair, is sequence-independent, and leaves no scar. Golden Gate uses a type IIS enzyme that cuts outside its recognition site, which lets many fragments assemble in one pot in a defined order. Gateway uses phage integrase recombination between fixed att sites and leaves those sites behind (Ch. 317).

**Glycerol stock.** A culture mixed with glycerol and frozen, the standard way to archive a strain. A result obtained from a working culture many passages from the stock has not necessarily been obtained on the archived strain.

**Growth curve, OD<sub>600</sub>.** Culture density against time, measured as optical density at 600 nm. OD is turbidity, not cell count: it saturates, it differs between strains and morphologies, and its relation to cell number has to be calibrated.

## H

**hERG.** A cardiac potassium channel whose inhibition prolongs the QT interval and can cause fatal arrhythmia. Screened universally; its avoidance constrains medicinal chemistry across whole target classes (Ch. 406).

**Hinge binder.** The part of a kinase inhibitor that hydrogen-bonds to the backbone of the kinase hinge region. Most ATP-competitive inhibitors share a hinge-binding motif, which is why selectivity has to come from elsewhere in the molecule.

**Hit, lead, candidate.** Successive stages of a small-molecule programme: a hit is active in a screen, a lead is a validated chemotype worth optimizing, a candidate has met the criteria for development. The words denote a stage gate, not a potency range (Ch. 376).

**Homology arm.** A stretch of sequence matching the target locus, flanking a construct so that homologous recombination inserts it at that site.

## I

**Inclusion bodies.** Dense aggregates of misfolded recombinant protein in bacterial cytoplasm. High expression yielding only inclusion bodies is a common outcome, and refolding from them is a separate problem.

**Induction.** Switching on expression by adding an inducer, shifting temperature or depleting a repressor. The time of induction, the cell density at induction and the post-induction temperature all change the result.

**Insulator.** A part placed between transcriptional units to prevent one from affecting another — a terminator against read-through, or a ribozyme or defined spacer against context effects on the ribosome binding site (Ch. 311).

**Integrase.** A recombinase inserting DNA at a specific site, usually derived from a phage. Integrases are the basis of landing-pad systems and of recombinase-based memory and logic (Ch. 329).

## K

**Kill curve.** A titration of a selection agent against untransfected cells, to find the concentration killing all of them in a set time. Selection without a kill curve is selection at an unknown stringency.

**Knockout, knockdown, knock-in.** Removing a gene's function entirely at the DNA level, reducing its expression (typically by RNAi or CRISPRi), or inserting a defined sequence at a locus. Knockouts and knockdowns differ in completeness, timing and compensation, and the three are not interchangeable readouts of a gene's role (Ch. 366).

## L

**Landing pad.** An engineered site in a genome with recombination sequences, so that later constructs integrate at one known locus with reproducible expression rather than at random.

**Leaky expression.** Expression from an inducible system in its uninduced state. Leakiness sets the floor of a circuit's dynamic range and makes toxic products hard to express at all (Ch. 328).

**Ligand efficiency.** Potency normalized by size, usually ΔG per heavy atom, with lipophilic ligand efficiency subtracting logP from pIC<sub>50</sub>. Both exist because optimizing potency alone reliably produces molecules that are too large and too greasy to be drugs.

**Lipinski's rule of five.** An observation that orally available drugs tend to have no more than five hydrogen-bond donors, ten acceptors, molecular mass under 500 Da and logP under 5 (Lipinski et al., *Adv. Drug Deliv. Rev.* 1997). A description of a historical distribution, not a law; whole modern modalities sit outside it (Ch. 392).

**LogP, logD.** The octanol-water partition coefficient of the neutral species, and the distribution coefficient at a stated pH including ionized forms. For an ionizable compound at physiological pH, logD is the relevant quantity and logP is not.

**Lysate.** The contents of broken cells. A cell-free reaction run on lysate inherits whatever else the lysate contains, which is why lysate-based results and purified-component results can differ (Ch. 335).

## M

**MAGE.** Multiplex automated genome engineering: repeated cycles of introducing single-stranded oligonucleotides at many loci at once, generating combinatorial genomic diversity in a population rather than one edit in one strain (Ch. 358; Ch. 345 for the recoding use).

**Michael acceptor.** An electrophilic group that reacts with nucleophiles such as cysteine thiols. Deliberate as a covalent warhead; a liability and a frequent source of screening artefacts when unintended.

**Microsomal stability.** The rate at which a compound disappears when incubated with liver microsomes, the standard first measurement of metabolic liability.

**Miniprep, midiprep, maxiprep.** Plasmid purification at increasing scale. Scale, not chemistry, is usually what distinguishes them, along with the endotoxin removal needed for transfection-grade DNA.

**Mock.** A control treated identically but without the active agent — transfected without DNA, infected without virus, treated with vehicle alone. Distinct from an untreated control, which does not receive the procedure.

**MOI.** Multiplicity of infection: infectious particles per target cell. Phenotypes in viral transduction depend on MOI, so a result reported without it is not reproducible. Ch. 396 states the same requirement for clinical products, in vector genomes per kilogram.

**Mycoplasma.** A bacterial contaminant of cell culture that is invisible by light microscopy, changes cell physiology substantially, and is widespread. Cell-line data without a mycoplasma test is of unknown provenance.

## N

**NCE, NME.** New chemical entity, new molecular entity — regulatory categories for an active substance not previously approved, used as the denominator in approval statistics.

## O

**Operon.** A set of genes transcribed from one promoter as a single mRNA. Polycistronic expression couples the genes' stoichiometry to translation rather than transcription.

**Origin of replication.** The sequence at which plasmid replication initiates, which sets copy number and compatibility: two plasmids with origins in the same incompatibility group cannot be maintained together.

**Orthogonality.** The property of a part or system that it interacts with its intended partners and not with the host's native machinery, in either direction. Orthogonality is what makes composition predictable and is never perfect (Ch. 342).

**Orthosteric.** The binding site of a receptor's natural ligand, as opposed to an allosteric site.

## P

**PAINS.** Pan-assay interference compounds: substructures that appear as hits across unrelated assays through aggregation, redox cycling, reactivity or fluorescence rather than specific binding. A PAINS filter flags chemotypes for scrutiny and does not by itself prove an artefact (Ch. 378).

**Passage number.** The number of times a cell line has been subcultured since thawing. Phenotype, karyotype and drug response drift with passage, so it belongs in the methods alongside the line's identity (Ch. 18).

**Pharmacophore.** The arrangement in space of the features required for activity — donors, acceptors, hydrophobes, charges — abstracted away from any one scaffold.

**Plasmid.** A circular extrachromosomal DNA molecule that replicates independently of the chromosome; the standard vehicle for carrying engineered constructs.

**Polypharmacology.** Deliberate activity at several targets. The opposite of selectivity, and in several therapeutic areas the intended design (Ch. 172, Ch. 397).

**Primer dimer.** A PCR artefact where primers amplify each other. It competes with the intended product and dominates when template is scarce, which is why it shows up most in the reactions that matter.

**Prodrug.** An inactive derivative converted to the active molecule in vivo, used to fix absorption, distribution or stability problems that cannot be solved in the active structure itself.

**Promoter strength.** The rate at which a promoter initiates transcription, conventionally reported relative to a reference part in one host and condition. Relative strengths do not transfer between hosts, growth phases or constructs (Ch. 311).

**PROTAC, molecular glue.** Bifunctional degraders recruiting an E3 ligase to a target protein, and small molecules that stabilize a new protein-protein interface to the same end. Both act catalytically and depend on ternary-complex formation rather than occupancy (Ch. 200, Ch. 395).

**Pull-down.** An affinity capture of a protein and whatever is bound to it, used to identify interaction partners. What it shows is co-purification, which is weaker evidence than a direct interaction.

## Q

**qPCR, Ct.** Quantitative PCR and its cycle threshold: the cycle at which signal crosses a threshold, decreasing with starting template. Ct is a logarithmic quantity, and differences in Ct are ratios, not differences, in abundance.

## R

**Rational design, directed evolution.** Designing a change from a mechanistic hypothesis, against selecting it from a diversified library. The distinction matters for what a successful outcome demonstrates: directed evolution needs no correct hypothesis (Ch. 358).

**RBS.** Ribosome binding site, the sequence upstream of a bacterial coding sequence governing translation initiation. Its strength depends on the sequence around it, including the start of the coding sequence, which is what makes it context-dependent (Ch. 311).

**Reporter.** A gene whose product is easy to measure — a fluorescent protein, luciferase, β-galactosidase — used as a proxy for the activity of whatever controls it. Every reporter adds its own maturation time, stability and burden to the measurement (Ch. 314).

**Residence time.** How long a ligand stays bound, as the reciprocal of the dissociation rate. Two compounds with equal affinity and different residence times behave differently in vivo, where concentrations are not constant (Ch. 217).

**Restriction digest.** Cutting DNA with sequence-specific endonucleases, for cloning or for diagnostic verification of a construct's identity.

**Riboswitch.** A structured RNA element that changes conformation on binding a small molecule and thereby regulates expression of its own transcript, without any protein intermediary (Ch. 332).

## S

**Scaffold hop.** Replacing a molecule's core while keeping its pharmacophore, to escape a liability, a patent, or a dead end in optimization.

**Scar.** Sequence left behind by an assembly method at a junction. Scarless methods matter where the junction falls inside a translated or structured region.

**Screen, selection.** In a screen, every variant is assayed individually; in a selection, survival or growth is coupled to the phenotype so that only the fit are recovered. Selections scale to library sizes screens cannot reach, at the cost of only measuring what can be coupled to fitness (Ch. 453).

**SDS-PAGE, Western blot.** Separation of denatured proteins by mass in a gel, and the subsequent transfer and antibody-based detection of a specific protein. A Western is semi-quantitative, and quantitative claims from one need a standard curve and a loading control.

**Seeding density.** The number of cells plated per unit area at the start of an experiment. It changes growth rate, confluence at readout and drug response, and is a frequent uncontrolled variable between laboratories.

**Selectivity index.** The ratio of potency at an off-target to potency at the target, or of toxic to effective concentration. A single number summarizing a selectivity profile, and dependent on which off-targets were measured.

**Serial dilution.** Stepwise dilution by a constant factor, generating the concentration series a dose-response needs. Errors compound along the series, so a systematic pipetting error appears as a shifted curve rather than as noise.

**Spike-in.** A known quantity of a known analyte added to a sample to calibrate or normalize the measurement, such as ERCC RNA controls in RNA-seq (Ch. 12).

**Stable, transient transfection.** Integration of introduced DNA into the genome with selection for cells that retain it, against expression from unintegrated DNA that is lost as cells divide. Transient expression is higher, shorter and more variable between cells.

**Structure-activity relationship (SAR).** The pattern relating structural change to activity change across a series. "Flat SAR" means potency is insensitive to change, which usually indicates the series is binding non-specifically.

## T

**Target engagement.** Direct evidence that a compound binds its intended target in cells or in vivo, by thermal shift, occupancy or a pathway marker. Phenotype without engagement does not establish mechanism (Ch. 368).

**Terminator.** A sequence ending transcription. Weak terminators cause read-through into the next transcriptional unit, which couples parts that were designed to be independent.

**Therapeutic index.** The ratio of a toxic dose to an effective dose. It is the quantity that decides whether potency is useful, and it is measured late.

**Titre.** The concentration of infectious or active units in a preparation — viral particles, phage, antibody. Reported in units specific to the assay used, which do not convert between assays.

**Tool compound.** A molecule used to probe a target's biology rather than to become a drug, requiring potency, selectivity and cell activity but not developability. Using a drug candidate as a tool compound, or the reverse, is a common source of overinterpretation (Ch. 205).

**TPSA.** Topological polar surface area, a sum of contributions from polar atoms. Correlates with passive permeability and, above a threshold, with exclusion from the brain.

**Transfer function.** The steady-state relationship between a circuit's input and output, measured across the input range. It is the characterization a part needs if it is to be composed predictably, and it is not a single number (Ch. 334).

**Transformation, transfection, transduction.** Introducing DNA into bacteria or yeast, into eukaryotic cells by chemical or physical means, and by viral delivery. The words are not interchangeable and signal which system is in use.

## V

**Vector.** A DNA molecule carrying an insert into a host — plasmid, phage, virus or artificial chromosome. In machine learning the same word means something else entirely, which is worth noticing when reading across the two literatures.

**Vehicle.** The formulation a compound is dissolved in for dosing, and the control that receives it without the compound. Vehicle effects are real, which is why the vehicle control and not an untreated animal is the comparator.

**Viability assay.** A measurement of how many cells in a well are alive, usually by metabolic activity or membrane integrity. Metabolic readouts respond to metabolic inhibition as well as to death, so a cytostatic compound and a toxic one can look alike.

**Volume of distribution (*V*<sub>d</sub>).** The apparent volume relating total drug in the body to plasma concentration. A value far above body volume means extensive tissue distribution, not a physical space.

## W

**Warhead.** The reactive group of a covalent inhibitor. Warhead reactivity is tuned so that selectivity comes from the reversible binding that positions it, not from the chemistry itself.

## Z

**Z-factor.** A measure of assay quality combining signal separation and variability, $Z' = 1 - 3(\sigma_p + \sigma_n)/|\mu_p - \mu_n|$ for positive and negative controls (Zhang, Chung & Oldenburg, *J. Biomol. Screen.* 1999). Values above 0.5 are conventionally taken as suitable for screening; a negative value means the controls overlap.
